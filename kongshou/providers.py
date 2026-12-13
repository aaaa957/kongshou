from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from .config import Config


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class Usage:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    estimated: bool = False    # 流里没带 usage，按字符数估的（界面上要标出来）


@dataclass
class Response:
    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    assistant_message: dict | None = None


class ProviderError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def build_tool_schema(name: str, default_timeout: int, max_timeout: int) -> dict:
    return {
        "name": name,
        "description": (
            "Run a shell command in the task working directory. "
            "Returns combined stdout/stderr and the exit code."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The command to run."},
                "timeout_s": {
                    "type": "integer",
                    "description": (
                        f"Optional. Seconds to wait before killing the command "
                        f"(1-{max_timeout}). Omit for {default_timeout}."
                    ),
                },
            },
            "required": ["command"],
        },
    }


RESERVED_KEYS = ("model", "messages", "input", "tools", "tool_choice", "stream")


def user_content(provider: str, text: str, images: list[dict] | None = None):
    """拼一条 user 消息的 content：纯文字就返回字符串，带图才返回各家认的 parts。

    images: [{"media_type": "image/png", "b64": "..."}]，顺序与用户贴图一致。
    """
    if not images:
        return text
    parts: list[dict] = [{"type": "text", "text": text}]
    if provider == "anthropic":
        for im in images:
            parts.append({
                "type": "image",
                "source": {"type": "base64", "media_type": im["media_type"], "data": im["b64"]},
            })
    else:
        # OpenAI 兼容 / Azure / Responses / Gemini 的兼容层都认 image_url
        for im in images:
            parts.append({
                "type": "image_url",
                "image_url": {"url": f"data:{im['media_type']};base64,{im['b64']}"},
            })
    return parts


def merge_extra(body: dict, extra: Any) -> list[str]:
    """把用户填的额外参数并进请求体，返回真正加进去的键。

    保留字段不给覆盖：改坏 messages / tools 只会得到一堆 400。
    """
    added: list[str] = []
    if not isinstance(extra, dict):
        return added
    for k, v in extra.items():
        if k in RESERVED_KEYS:
            continue
        body[k] = v
        added.append(k)
    return added


def resolve_api_key(value: str) -> str:
    """把「密钥变量」这一格读成真正的 key。

    允许两种填法：环境变量名（OPENAI_API_KEY），或者直接把 sk-... 粘进来。
    界面上一格两用，比逼着人去 setx 再重启 exe 现实得多。
    """
    value = (value or "").strip()
    if not value:
        return ""
    from_env = os.environ.get(value)
    if from_env:
        return from_env.strip()
    # 不像变量名（够长、没有空格、不会有 $ 之类），就当它本身就是 key
    if len(value) >= 20 and " " not in value:
        return value
    return ""


class BaseProvider:
    native_image_part = "image"
    # 服务端拒收、已被自动丢掉的可选参数（loop 会提示一次）
    dropped: list[str] = []
    needs_key = True
    # DeepSeek V3.2+ / V4：带 tools 且开着思考时，assistant 的 reasoning_content
    # 必须在后续每次请求里原样回传，否则 400。别的家不要这个字段。
    echo_reasoning = False
    requires_reasoning_echo = False

    def __init__(self, cfg: Config):
        self.cfg = cfg
        # 一旦某家接口拒收过可选参数，后面就别每轮再撞一次 400（和 max_tokens 改名同一思路）。
        self._no_extras = False
        # 有的"OpenAI 兼容"服务不认 stream / stream_options，撞过一次就永久退回整段返回。
        self._no_stream = False
        # 某家明确拒收 reasoning_content：之后拼请求体时一律剥掉。
        self.strip_reasoning = False

    @property
    def key(self) -> str:
        return resolve_api_key(self.cfg.api_key_env)

    @property
    def key_missing(self) -> bool:
        return self.needs_key and not self.key

    def complete(self, payload: dict, tools: list[dict], on_delta=None) -> Response:
        """on_delta(kind, text)：kind 是 "text" 或 "reasoning"，流式时边生成边回调。"""
        raise NotImplementedError

    def tool_result(self, call: ToolCall, output: str) -> dict:
        raise NotImplementedError


def _estimate_usage(payload: dict, text: str) -> Usage:
    """流没给 usage 时的兜底：按字符数估。界面会标「≈」，不假装是精确值。"""
    raw = json.dumps(payload, ensure_ascii=False)
    return Usage(
        input_tokens=max(1, int(len(raw) / 3.4)),
        output_tokens=max(1, int(len(text) / 3.0)) if text else 0,
        estimated=True,
    )


def _stream_sse(url: str, body: dict, headers: dict, timeout_s: int):
    """POST 之后逐行读 SSE，产出每个 data: 里的 JSON。"""
    data = json.dumps(body).encode("utf-8")
    hdrs = dict(headers)
    hdrs["Accept"] = "text/event-stream"
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST")
    try:
        resp = urllib.request.urlopen(req, timeout=timeout_s)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1200]
        raise ProviderError(f"HTTP {exc.code}: {detail}", status=exc.code) from exc
    except Exception as exc:  # network
        raise ProviderError(str(exc)) from exc

    with resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "event-stream" not in ctype:
            # 服务器压根没按流式回（有的"兼容"服务直接忽略 stream），
            # 这时整段 JSON 就是答案，不能当成"模型什么都没说"。
            raw = resp.read()
            try:
                yield {"__whole__": json.loads(raw.decode("utf-8", errors="replace"))}
            except json.JSONDecodeError:
                raise ProviderError("stream unsupported: response was not JSON")
            return
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue          # event: / id: / retry: 都不需要
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                return
            try:
                obj = json.loads(chunk)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("error"):
                err = obj["error"]
                msg = err.get("message") if isinstance(err, dict) else str(err)
                raise ProviderError(f"stream error: {msg}")
            yield obj


# --------------------------------------------------------------------------- #
# OpenAI-compatible chat completions (OpenAI, DeepSeek, Qwen, vLLM, Ollama...)
# --------------------------------------------------------------------------- #
class OpenAIProvider(BaseProvider):
    native_image_part = '{"type":"image_url","image_url":{"url":"data:image/png;base64,<...>"}}'

    def __init__(self, cfg: Config):
        super().__init__(cfg)
        # 记住这家接口认哪个字段名，后面每一轮都用它，不再每轮先撞一次 400。
        self._tokens_field = (
            "max_completion_tokens" if cfg.max_tokens_field == "max_completion_tokens" else "max_tokens"
        )

    @property
    def requires_reasoning_echo(self) -> bool:
        """DeepSeek 的思考模式要回传 reasoning_content；同一套 OpenAI 协议别家不要。"""
        host = (self.cfg.base_url or "").lower()
        model = str(self.cfg.model or "").lower()
        return "deepseek" in host or model.startswith("deepseek")

    def _wire_messages(self, messages: list[dict]) -> list[dict]:
        keep = (self.requires_reasoning_echo or self.cfg.keep_reasoning) and not self.strip_reasoning
        if keep:
            return messages
        return [{k: v for k, v in m.items() if k != "reasoning_content"} for m in messages]

    def _endpoint(self) -> str:
        base = (self.cfg.base_url or "https://api.openai.com/v1").rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return base + "/chat/completions"

    def _body(self, payload: dict, tools: list[dict], tokens_field: str, extras: bool = True) -> dict:
        body: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": self._wire_messages(payload["messages"]),
            "tools": [{"type": "function", "function": t} for t in tools],
            "tool_choice": "auto",
            tokens_field: self.cfg.max_output_tokens,
        }
        if self.cfg.temperature is not None:
            body["temperature"] = self.cfg.temperature
        if extras:
            ds = self.requires_reasoning_echo
            # 思考强度先写，然后 off 覆盖掉它：想关就别留档位。
            if self.cfg.reasoning_effort and not (ds and self.cfg.thinking == "off"):
                body["reasoning_effort"] = self.cfg.reasoning_effort
            if self.cfg.thinking == "off" and not ds:
                body["reasoning_effort"] = "none"
            if ds and self.cfg.thinking in ("on", "off"):
                # DeepSeek 的开关是 thinking.type；它不认 reasoning_effort: none
                body["thinking"] = {"type": "enabled" if self.cfg.thinking == "on" else "disabled"}
            merge_extra(body, self.cfg.extra_body)
        return body

    def _optional_keys(self) -> list[str]:
        keys: list[str] = []
        if self.cfg.reasoning_effort or self.cfg.thinking == "off":
            keys.append("reasoning_effort")
        if self.requires_reasoning_echo and self.cfg.thinking in ("on", "off"):
            keys.append("thinking")
        if isinstance(self.cfg.extra_body, dict):
            keys += [k for k in self.cfg.extra_body if k not in RESERVED_KEYS and k not in keys]
        return keys

    def complete(self, payload: dict, tools: list[dict], on_delta=None) -> Response:
        optional = [] if self._no_extras else self._optional_keys()
        # 依次尝试：全量 → 只去掉可选参数 → 再换 max_tokens 字段名（o 系列 / GPT-5）。
        plans: list[tuple[bool, str]] = [(bool(optional), self._tokens_field)]
        if optional:
            plans.append((False, self._tokens_field))
        if self.cfg.max_tokens_field == "auto":
            plans.append((bool(optional), "max_completion_tokens"))
        seen: set[tuple[bool, str]] = set()
        uniq: list[tuple[bool, str]] = []
        for plan in plans:
            if plan not in seen:
                seen.add(plan)
                uniq.append(plan)
        plans = uniq

        want_stream = bool(on_delta) and not self._no_stream
        last: ProviderError | None = None
        data: dict | None = None
        for extras, tokens_field in plans:
            body = self._body(payload, tools, tokens_field, extras=extras)
            if want_stream:
                try:
                    resp = self._complete_stream(body, on_delta)
                    # 流式成功也要记住这个字段名，否则下一轮又先撞一次 400
                    self._tokens_field = tokens_field
                    if optional and not extras:
                        self.dropped = optional
                        self._no_extras = True
                    return resp
                except ProviderError as exc:
                    # 这个服务不认流式（或流式参数），退回整段返回，别让整轮失败
                    if exc.status in (400, 404, 405, 415, 422, 501) and "stream" in str(exc).lower():
                        self._no_stream = True
                        want_stream = False
                    elif exc.status != 400:
                        raise
                    else:
                        last = exc
                        continue
            try:
                data = _post_json(self._endpoint(), body, self._headers(), self.cfg.timeout_s)
            except ProviderError as exc:
                last = exc
                if exc.status != 400:   # 网络 / 鉴权 / 限流：换参数也没用
                    raise
                continue
            self._tokens_field = tokens_field
            if optional and not extras:
                self.dropped = optional
                self._no_extras = True
            break
        if data is None:
            raise last or ProviderError("request failed")

        msg = data["choices"][0]["message"]
        calls = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = {}
            calls.append(ToolCall(id=tc.get("id") or f"call_{len(calls)}", name=fn.get("name", ""), arguments=args))

        clean = {"role": "assistant", "content": msg.get("content")}
        if msg.get("tool_calls"):
            clean["tool_calls"] = msg["tool_calls"]
        # 思维链原样存进记忆：DeepSeek 思考模式要求后续请求回传它，
        # 到底发不发由 _wire_messages 决定（别家会剥掉）。
        if "reasoning_content" in msg and msg["reasoning_content"] is not None:
            clean["reasoning_content"] = msg["reasoning_content"]

        u = data.get("usage") or {}
        usage = Usage(
            input_tokens=u.get("prompt_tokens", 0) or 0,
            cached_input_tokens=(u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
            output_tokens=u.get("completion_tokens", 0) or 0,
        )
        return Response(text=msg.get("content") or "", tool_calls=calls, usage=usage, assistant_message=clean)

    # ---------------- streaming ----------------

    def _complete_stream(self, body: dict, on_delta) -> Response:
        payload = dict(body)
        payload["stream"] = True
        try:
            return self._consume_stream(payload, on_delta)
        except ProviderError as exc:
            # 有的服务认 stream 但不认 stream_options（拿不到 usage），去掉再试一次
            if exc.status == 400 and "stream_options" in str(exc):
                payload.pop("stream_options", None)
                return self._consume_stream(payload, on_delta)
            raise

    def _consume_stream(self, body: dict, on_delta) -> Response:
        body.setdefault("stream_options", {"include_usage": True})
        texts: list[str] = []
        reasoning_parts: list[str] = []
        calls: dict[int, dict] = {}
        usage_raw: dict | None = None
        for chunk in _stream_sse(self._endpoint(), body, self._headers(), self.cfg.timeout_s):
            if "__whole__" in chunk:
                # 服务端不认流式，回了一整段——按普通响应处理，以后也别再试流式
                self._no_stream = True
                data = chunk["__whole__"]
                msg = data["choices"][0]["message"]
                calls = []
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function", {})
                    try:
                        args = json.loads(fn.get("arguments") or "{}")
                    except json.JSONDecodeError:
                        args = {}
                    calls.append(ToolCall(id=tc.get("id") or f"call_{len(calls)}",
                                          name=fn.get("name", ""), arguments=args))
                clean = {"role": "assistant", "content": msg.get("content")}
                if msg.get("tool_calls"):
                    clean["tool_calls"] = msg["tool_calls"]
                if "reasoning_content" in msg and msg["reasoning_content"] is not None:
                    clean["reasoning_content"] = msg["reasoning_content"]
                u = data.get("usage") or {}
                usage = Usage(
                    input_tokens=u.get("prompt_tokens", 0) or 0,
                    cached_input_tokens=(u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
                    output_tokens=u.get("completion_tokens", 0) or 0,
                )
                text = msg.get("content") or ""
                if text:
                    on_delta("text", text)
                return Response(text=text, tool_calls=calls, usage=usage, assistant_message=clean)
            if chunk.get("usage"):
                usage_raw = chunk["usage"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                if reasoning:
                    reasoning_parts.append(reasoning)
                    on_delta("reasoning", reasoning)
                piece = delta.get("content")
                if piece:
                    texts.append(piece)
                    on_delta("text", piece)
                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index") or 0)
                    slot = calls.setdefault(idx, {"id": "", "name": "", "args": ""})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] = fn["name"]
                    if fn.get("arguments"):
                        slot["args"] += fn["arguments"]

        text = "".join(texts)
        out_calls: list[ToolCall] = []
        wire_calls: list[dict] = []
        for idx in sorted(calls):
            slot = calls[idx]
            try:
                args = json.loads(slot["args"] or "{}")
            except json.JSONDecodeError:
                args = {}
            cid = slot["id"] or f"call_{idx}"
            out_calls.append(ToolCall(id=cid, name=slot["name"], arguments=args))
            wire_calls.append({
                "id": cid, "type": "function",
                "function": {"name": slot["name"], "arguments": slot["args"] or "{}"},
            })

        clean: dict[str, Any] = {"role": "assistant", "content": text or None}
        if wire_calls:
            clean["tool_calls"] = wire_calls
        if reasoning_parts:
            clean["reasoning_content"] = "".join(reasoning_parts)

        if usage_raw:
            usage = Usage(
                input_tokens=usage_raw.get("prompt_tokens", 0) or 0,
                cached_input_tokens=(usage_raw.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
                output_tokens=usage_raw.get("completion_tokens", 0) or 0,
            )
        else:
            usage = _estimate_usage(body.get("messages") or body, text)
        return Response(text=text, tool_calls=out_calls, usage=usage, assistant_message=clean)

    def tool_result(self, call: ToolCall, output: str) -> dict:
        return {"role": "tool", "tool_call_id": call.id, "content": output}

    def _headers(self) -> dict:
        return {"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"}


# --------------------------------------------------------------------------- #
# Azure OpenAI: same chat-completions body, different auth header and URL shape
# --------------------------------------------------------------------------- #
class AzureProvider(OpenAIProvider):
    """https://<resource>.openai.azure.com/openai/deployments/<dep>/chat/completions?api-version=...

    两处不同：用 `api-key` 头而不是 `Authorization: Bearer`；模型名在 URL 里（deployment），
    不在路径上指定就得靠 body 里的 model 碰运气。地址已经带 /chat/completions 就原样用。
    """

    def _endpoint(self) -> str:
        base = (self.cfg.base_url or "").rstrip("/")
        if not base:
            raise ProviderError("Azure 需要填接口地址，例如 https://<资源名>.openai.azure.com")
        if "/chat/completions" in base:
            return base
        if base.endswith("/openai"):
            base = base[: -len("/openai")]
        dep = self.cfg.deployment or self.cfg.model
        ver = self.cfg.api_version or "2024-10-21"
        return f"{base}/openai/deployments/{dep}/chat/completions?api-version={ver}"

    def _headers(self) -> dict:
        return {"Content-Type": "application/json", "api-key": self.key}


# --------------------------------------------------------------------------- #
# OpenAI Responses API (/v1/responses): different item schema, same semantics
# --------------------------------------------------------------------------- #
class ResponsesProvider(OpenAIProvider):
    """transcript 仍存 chat-completions 形状（好读、好改），发请求时翻译成 Responses 的 items。"""

    def _endpoint(self) -> str:
        base = (self.cfg.base_url or "https://api.openai.com/v1").rstrip("/")
        if base.endswith("/responses"):
            return base
        return base + "/responses"

    @staticmethod
    def _to_items(messages: list[dict]) -> tuple[list[dict], str]:
        items: list[dict] = []
        instructions: list[str] = []
        for m in messages:
            role = m.get("role")
            content = m.get("content")
            if role == "system":
                instructions.append(content if isinstance(content, str) else json.dumps(content, ensure_ascii=False))
                continue
            if role == "tool":
                items.append({
                    "type": "function_call_output",
                    "call_id": m.get("tool_call_id") or "",
                    "output": content if isinstance(content, str) else json.dumps(content, ensure_ascii=False),
                })
                continue
            if role == "assistant":
                if isinstance(content, str) and content:
                    items.append({"role": "assistant", "content": content})
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    items.append({
                        "type": "function_call",
                        "call_id": tc.get("id") or "",
                        "name": fn.get("name", ""),
                        "arguments": fn.get("arguments") or "{}",
                    })
                continue
            if isinstance(content, list):
                # 带图的 user 消息：Responses 用 input_text / input_image，不能整段 JSON 塞进去
                parts = []
                for p in content:
                    if not isinstance(p, dict):
                        continue
                    if p.get("type") == "text":
                        parts.append({"type": "input_text", "text": p.get("text") or ""})
                    elif p.get("type") == "image_url":
                        url = p.get("image_url")
                        url = url.get("url") if isinstance(url, dict) else url
                        parts.append({"type": "input_image", "image_url": url or ""})
                items.append({"role": role or "user", "content": parts})
                continue
            items.append({
                "role": role or "user",
                "content": content if isinstance(content, str) else json.dumps(content, ensure_ascii=False),
            })
        return items, "\n\n".join(x for x in instructions if x)

    def complete(self, payload: dict, tools: list[dict], on_delta=None) -> Response:
        # Responses API 的流式事件是另一套（response.output_text.delta），这里仍走整段返回；
        # 界面会显示"等模型整段返回"，不影响正确性。
        items, instructions = self._to_items(payload["messages"])

        def body(extras: bool) -> dict:
            out: dict[str, Any] = {
                "model": self.cfg.model,
                "input": items,
                "tools": [dict(t, type="function") for t in tools],
                "tool_choice": "auto",
                "max_output_tokens": self.cfg.max_output_tokens,
                "store": False,
            }
            if instructions:
                out["instructions"] = instructions
            if self.cfg.temperature is not None:
                out["temperature"] = self.cfg.temperature
            if extras:
                if self.cfg.thinking == "off":
                    out["reasoning"] = {"effort": "none"}
                elif self.cfg.reasoning_effort:
                    out["reasoning"] = {"effort": self.cfg.reasoning_effort}
                merge_extra(out, self.cfg.extra_body)
            return out

        optional = (not self._no_extras) and bool(
            self.cfg.reasoning_effort or self.cfg.thinking == "off" or self.cfg.extra_body
        )
        data: dict | None = None
        last: ProviderError | None = None
        for extras in ([True, False] if optional else [False]):
            try:
                data = _post_json(self._endpoint(), body(extras), self._headers(), self.cfg.timeout_s)
            except ProviderError as exc:
                last = exc
                if exc.status != 400:
                    raise
                continue
            if optional and not extras:
                self.dropped = ["reasoning", "extra_body"]
                self._no_extras = True
            break
        if data is None:
            raise last or ProviderError("request failed")

        texts, calls = [], []
        for item in data.get("output") or []:
            kind = item.get("type")
            if kind == "message":
                for c in item.get("content") or []:
                    if c.get("type") in ("output_text", "text"):
                        texts.append(c.get("text", ""))
            elif kind == "function_call":
                try:
                    args = json.loads(item.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                calls.append(ToolCall(
                    id=item.get("call_id") or item.get("id") or f"call_{len(calls)}",
                    name=item.get("name", ""),
                    arguments=args,
                ))

        text = "".join(texts)
        clean: dict[str, Any] = {"role": "assistant", "content": text or None}
        if calls:
            clean["tool_calls"] = [
                {"id": c.id, "type": "function",
                 "function": {"name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)}}
                for c in calls
            ]

        u = data.get("usage") or {}
        usage = Usage(
            input_tokens=u.get("input_tokens", 0) or 0,
            cached_input_tokens=(u.get("input_tokens_details") or {}).get("cached_tokens", 0) or 0,
            output_tokens=u.get("output_tokens", 0) or 0,
        )
        return Response(text=text, tool_calls=calls, usage=usage, assistant_message=clean)


# --------------------------------------------------------------------------- #
# Anthropic Messages API
# --------------------------------------------------------------------------- #
class AnthropicProvider(BaseProvider):
    native_image_part = '{"type":"image","source":{"type":"base64","media_type":"image/png","data":"<...>"}}'

    def _endpoint(self) -> str:
        base = (self.cfg.base_url or "https://api.anthropic.com").rstrip("/")
        return base + "/v1/messages"

    def _thinking_object(self) -> dict | None:
        """Anthropic 的思考是显式对象，且 budget_tokens 必须 < max_tokens。"""
        if self.cfg.thinking != "on":
            return None
        ceiling = max(1024, int(self.cfg.max_output_tokens) - 1)
        budget = int(self.cfg.thinking_budget or 0)
        if budget <= 0:
            budget = min(8192, ceiling)
        budget = max(1024, min(budget, ceiling))
        return {"type": "enabled", "budget_tokens": budget}

    def _body(self, payload: dict, tools: list[dict], extras: bool = True) -> dict:
        body: dict[str, Any] = {
            "model": self.cfg.model,
            "max_tokens": self.cfg.max_output_tokens,
            "messages": payload["messages"],
            "tools": [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools],
        }
        if payload.get("system"):
            body["system"] = payload["system"]
        if self.cfg.temperature is not None:
            body["temperature"] = self.cfg.temperature
        if extras:
            thinking = self._thinking_object()
            if thinking:
                body["thinking"] = thinking
            merge_extra(body, self.cfg.extra_body)
        return body

    def _optional_keys(self) -> list[str]:
        keys: list[str] = []
        if self.cfg.thinking == "on":
            keys.append("thinking")
        if isinstance(self.cfg.extra_body, dict):
            keys += [k for k in self.cfg.extra_body if k not in RESERVED_KEYS and k not in keys]
        return keys

    def complete(self, payload: dict, tools: list[dict], on_delta=None) -> Response:
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.key,
            "anthropic-version": "2023-06-01",
        }
        optional = [] if self._no_extras else self._optional_keys()
        want_stream = bool(on_delta) and not self._no_stream
        data: dict | None = None
        last: ProviderError | None = None
        for extras in ([True, False] if optional else [False]):
            body = self._body(payload, tools, extras=extras)
            if want_stream:
                try:
                    resp = self._complete_stream(body, headers, on_delta)
                    if optional and not extras:
                        self.dropped = optional
                        self._no_extras = True
                    return resp
                except ProviderError as exc:
                    if exc.status in (400, 404, 405, 415, 501) and "stream" in str(exc).lower():
                        self._no_stream = True
                        want_stream = False
                    elif exc.status != 400:
                        raise
                    else:
                        last = exc
                        continue
            try:
                data = _post_json(self._endpoint(), body, headers, self.cfg.timeout_s)
            except ProviderError as exc:
                last = exc
                if exc.status != 400:
                    raise
                continue
            if optional and not extras:
                self.dropped = optional
                self._no_extras = True
            break
        if data is None:
            raise last or ProviderError("request failed")

        text_parts, calls, blocks = [], [], []
        for block in data.get("content", []):
            blocks.append(block)
            if block.get("type") == "text":
                text_parts.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                calls.append(ToolCall(id=block["id"], name=block["name"], arguments=block.get("input") or {}))

        u = data.get("usage") or {}
        usage = Usage(
            input_tokens=u.get("input_tokens", 0) or 0,
            cached_input_tokens=u.get("cache_read_input_tokens", 0) or 0,
            cache_write_tokens=u.get("cache_creation_input_tokens", 0) or 0,
            output_tokens=u.get("output_tokens", 0) or 0,
        )
        return Response(
            text="".join(text_parts),
            tool_calls=calls,
            usage=usage,
            assistant_message={"role": "assistant", "content": blocks},
        )

    # ---------------- streaming ----------------

    def _complete_stream(self, body: dict, headers: dict, on_delta) -> Response:
        payload = dict(body)
        payload["stream"] = True
        usage = Usage()
        slots: dict[int, dict] = {}
        for ev in _stream_sse(self._endpoint(), payload, headers, self.cfg.timeout_s):
            if "__whole__" in ev:
                # 服务端不认流式，整段回了；按普通响应收下
                self._no_stream = True
                data = ev["__whole__"]
                texts, calls, blocks = [], [], []
                for block in data.get("content") or []:
                    blocks.append(block)
                    if block.get("type") == "text":
                        texts.append(block.get("text", ""))
                    elif block.get("type") == "tool_use":
                        calls.append(ToolCall(id=block["id"], name=block["name"],
                                              arguments=block.get("input") or {}))
                u = data.get("usage") or {}
                usage = Usage(
                    input_tokens=u.get("input_tokens", 0) or 0,
                    cached_input_tokens=u.get("cache_read_input_tokens", 0) or 0,
                    cache_write_tokens=u.get("cache_creation_input_tokens", 0) or 0,
                    output_tokens=u.get("output_tokens", 0) or 0,
                )
                if texts:
                    on_delta("text", "".join(texts))
                return Response(text="".join(texts), tool_calls=calls, usage=usage,
                                assistant_message={"role": "assistant", "content": blocks})
            kind = ev.get("type")
            if kind == "message_start":
                u = (ev.get("message") or {}).get("usage") or {}
                usage.input_tokens = u.get("input_tokens", 0) or 0
                usage.cached_input_tokens = u.get("cache_read_input_tokens", 0) or 0
                usage.cache_write_tokens = u.get("cache_creation_input_tokens", 0) or 0
                usage.output_tokens = u.get("output_tokens", 0) or 0
            elif kind == "content_block_start":
                idx = int(ev.get("index", 0))
                block = dict(ev.get("content_block") or {})
                block["_text"] = block.get("text") or ""
                block["_json"] = ""
                slots[idx] = block
                if block.get("type") == "text" and block["_text"]:
                    on_delta("text", block["_text"])
            elif kind == "content_block_delta":
                idx = int(ev.get("index", 0))
                delta = ev.get("delta") or {}
                slot = slots.setdefault(idx, {"type": "text", "_text": "", "_json": ""})
                if delta.get("type") == "text_delta":
                    piece = delta.get("text") or ""
                    slot["_text"] = slot.get("_text", "") + piece
                    if piece:
                        on_delta("text", piece)
                elif delta.get("type") == "thinking_delta":
                    if delta.get("thinking"):
                        on_delta("reasoning", delta["thinking"])
                elif delta.get("type") == "input_json_delta":
                    slot["_json"] = slot.get("_json", "") + (delta.get("partial_json") or "")
            elif kind == "message_delta":
                u = ev.get("usage") or {}
                if u.get("output_tokens"):
                    usage.output_tokens = u["output_tokens"]

        texts, calls, blocks = [], [], []
        for idx in sorted(slots):
            slot = slots[idx]
            kind = slot.get("type")
            if kind == "text":
                text = slot.get("_text") or ""
                texts.append(text)
                blocks.append({"type": "text", "text": text})
            elif kind == "tool_use":
                try:
                    args = json.loads(slot.get("_json") or "{}")
                except json.JSONDecodeError:
                    args = {}
                calls.append(ToolCall(id=slot.get("id") or f"call_{idx}", name=slot.get("name", ""), arguments=args))
                blocks.append({"type": "tool_use", "id": slot.get("id"), "name": slot.get("name"), "input": args})
        if usage.input_tokens == 0:
            usage = _estimate_usage(body, "".join(texts))
        return Response(
            text="".join(texts),
            tool_calls=calls,
            usage=usage,
            assistant_message={"role": "assistant", "content": blocks},
        )

    def tool_result(self, call: ToolCall, output: str) -> dict:
        return {"type": "tool_result", "tool_use_id": call.id, "content": output}


# --------------------------------------------------------------------------- #
# Mock: a scripted policy that exercises every mechanism, no API key needed.
# --------------------------------------------------------------------------- #
class MockProvider(BaseProvider):
    needs_key = False

    def __init__(self, cfg: Config, shell: str, transcript_path: str):
        super().__init__(cfg)
        self.shell = shell
        self.name = "bash" if shell == "bash" else "pwsh"
        self.transcript_path = transcript_path
        self._i = 0

    def complete(self, payload: dict, tools: list[dict], on_delta=None) -> Response:
        n = len(payload["messages"])
        usage = Usage(input_tokens=900 + n * 260, output_tokens=140)
        step = self._i
        self._i += 1

        if step == 0:
            cmd = (
                '1..200 | ForEach-Object { "log line $_ " + ("#" * 60) }'
                if self.shell == "pwsh"
                else 'for i in $(seq 1 200); do echo "log line $i ############################################################"; done'
            )
            return Response("", [ToolCall("call_0", self.name, {"command": cmd})], usage,
                            _assistant([_tc("call_0", self.name, {"command": cmd})]))
        if step == 1:
            cmd = "Start-Sleep -Seconds 3; 'waited 3s without polling'" if self.shell == "pwsh" else "sleep 3; echo 'waited 3s without polling'"
            return Response("", [ToolCall("call_1", self.name, {"command": cmd, "timeout_s": 30})], usage,
                            _assistant([_tc("call_1", self.name, {"command": cmd, "timeout_s": 30})]))
        if step == 2:
            cmd = self._prune_command()
            return Response("", [ToolCall("call_2", self.name, {"command": cmd})], usage,
                            _assistant([_tc("call_2", self.name, {"command": cmd})]))
        text = (
            "模拟运行结束：执行了一条命令、按自设超时等待了慢步骤、并采纳了自己改写的 transcript。"
            "产物都在会话目录里。"
        )
        if on_delta:
            # 让前端能看见"边生成边显示"，和真模型的表现一致。
            # 截图/录屏时可以用 KONGSHOU_MOCK_DELAY 放慢，方便看清流式效果。
            delay = float(os.environ.get("KONGSHOU_MOCK_DELAY") or 0.01)
            for i in range(0, len(text), 10):
                on_delta("text", text[i:i + 10])
                time.sleep(delay)
        return Response(text, [], usage, {"role": "assistant", "content": text})

    def _prune_command(self) -> str:
        if self.shell != "pwsh":
            script = (
                "import json;"
                f"p=r'{self.transcript_path}';"
                "d=json.load(open(p,encoding='utf-8'));"
                "n=0\n"
                "for m in d['messages']:\n"
                " c=m.get('content')\n"
                " if m.get('role')=='tool' and isinstance(c,str) and len(c)>400:\n"
                "  m['content']='[pruned by model: %d chars -> 1 line]'%len(c); n+=1\n"
                "json.dump(d,open(p,'w',encoding='utf-8'),ensure_ascii=False,indent=1)\n"
                "print('context edited: %d tool output(s) pruned'%n)"
            )
            return f'python -c "{script}"'

        # Windows：不依赖这台机器上有没有 python，直接用 PowerShell 改自己的记忆文件。
        # 写文件绕开 Set-Content（PowerShell 5.1 会加 BOM，JSON 解析就会失败）。
        p = self.transcript_path.replace("'", "''")
        script = (
            f"$p='{p}'; $j=[IO.File]::ReadAllText($p) | ConvertFrom-Json; $n=0;\n"
            "foreach($m in $j.messages){ $c=$m.content; "
            "if($m.role -eq 'tool' -and $c -and $c.Length -gt 400){ "
            "$m.content='[pruned by model: '+$c.Length+' chars -> 1 line]'; $n++ } };\n"
            "$out=$j | ConvertTo-Json -Depth 20;\n"
            "[IO.File]::WriteAllText($p, $out, (New-Object Text.UTF8Encoding($false)));\n"
            "'context edited: '+$n+' tool output(s) pruned'"
        )
        return script

    def tool_result(self, call: ToolCall, output: str) -> dict:
        return {"role": "tool", "tool_call_id": call.id, "content": output}


def _tc(call_id: str, name: str, args: dict) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _assistant(tool_calls: list[dict]) -> dict:
    return {"role": "assistant", "content": None, "tool_calls": tool_calls}


def _post_json(url: str, body: dict, headers: dict, timeout_s: int, retries: int = 2) -> dict:
    data = json.dumps(body).encode("utf-8")
    last: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:1200]
            # 4xx other than rate limiting is the model's or our fault: do not retry.
            if exc.code < 500 and exc.code != 429:
                raise ProviderError(f"HTTP {exc.code}: {detail}", status=exc.code) from exc
            last = ProviderError(f"HTTP {exc.code}: {detail}", status=exc.code)
        except Exception as exc:  # network
            last = exc
        if attempt < retries:
            time.sleep(2 ** attempt)
    raise ProviderError(str(last)) from last


def make_provider(cfg: Config, shell: str, transcript_path: str) -> BaseProvider:
    if cfg.provider == "mock":
        return MockProvider(cfg, shell, transcript_path)
    if cfg.provider == "anthropic":
        return AnthropicProvider(cfg)
    if cfg.provider == "deepseek":
        # DeepSeek 就是 OpenAI 兼容；只是地址和默认密钥变量不一样，
        # 单列一个选项，省得用户自己去猜 base_url 要不要带 /v1。
        if not cfg.base_url:
            cfg.base_url = "https://api.deepseek.com/v1"
        return OpenAIProvider(cfg)
    if cfg.provider == "openai":
        return OpenAIProvider(cfg)
    if cfg.provider == "azure":
        return AzureProvider(cfg)
    if cfg.provider == "responses":
        return ResponsesProvider(cfg)
    raise ValueError(f"unknown provider: {cfg.provider}")
