"""对某一家接口做一次真调用体检：连得上吗、会不会调工具、流式能不能用。

空手的每一条命令都依赖模型返回 tool_calls，所以"能聊天"不等于"能干活"。
这个脚本只测三件真正决定可用性的事：

  1. 非流式 + 带工具：HTTP 通不通，模型愿不愿意调工具
  2. 流式 + 带工具：SSE 里的 tool_calls 能不能拼完整
  3. 不带工具：普通回复能不能拿到文本和用量

用法（OpenAI 兼容：GPT / Grok / Kimi / Gemini 兼容层 / OpenRouter / SiliconFlow / Ollama）：
  python tests/live_check.py --base-url https://api.x.ai/v1 --model grok-4 --key sk-xxx
  python tests/live_check.py --config workspace/.kongshou/agent.json

Claude 原生协议：
  python tests/live_check.py --provider anthropic --model claude-sonnet-4 --key sk-ant-xxx

Azure OpenAI：
  python tests/live_check.py --provider azure --base-url https://<资源>.openai.azure.com \
      --deployment <部署名> --api-version 2024-10-21 --key xxx

不打印密钥；只打印判定结果和失败原因。
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CMD_SCHEMA = {
    "name": "pwsh",
    "description": "在这台机器的当前工作目录里执行一条 PowerShell 命令，返回合并的 stdout/stderr 和退出码。",
    "parameters": {
        "type": "object",
        "properties": {"command": {"type": "string", "description": "要执行的命令"}},
        "required": ["command"],
    },
}


def post(url: str, headers: dict, body: dict, timeout: int = 60):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read()


def sse_tool_calls(raw: bytes) -> tuple[list[str], str, dict]:
    """从 SSE 里把 tool_calls 的碎片拼回来：名字、参数分片、用量。"""
    names, arg_buf, usage, text = {}, {}, {}, []
    for line in raw.decode("utf-8", "replace").splitlines():
        if not line.startswith("data:"):
            continue
        chunk = line[5:].strip()
        if chunk in ("", "[DONE]"):
            continue
        try:
            obj = json.loads(chunk)
        except json.JSONDecodeError:
            continue
        if obj.get("usage"):
            usage = obj["usage"]
        for ch in obj.get("choices") or []:
            d = ch.get("delta") or {}
            if d.get("content"):
                text.append(d["content"])
            for tc in d.get("tool_calls") or []:
                i = tc.get("index", 0)
                fn = tc.get("function") or {}
                if fn.get("name"):
                    names[i] = fn["name"]
                if fn.get("arguments"):
                    arg_buf[i] = arg_buf.get(i, "") + fn["arguments"]
    return [f"{names.get(i, '')}({arg_buf.get(i, '')})" for i in sorted(names)], "".join(text), usage


def check_openai(base: str, key: str, model: str, timeout: int) -> list[tuple[bool, str, str]]:
    base = base.rstrip("/")
    url = base if base.endswith("/chat/completions") else base + "/chat/completions"
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    msgs = [{"role": "user", "content": "用 pwsh 工具执行 `echo hi`，然后把结果告诉我。必须真的调用工具。"}]
    out = []

    # 1) 非流式 + 工具
    body = {"model": model, "messages": msgs, "tools": [{"type": "function", "function": CMD_SCHEMA}],
            "tool_choice": "auto", "max_tokens": 512}
    try:
        status, raw = post(url, headers, body, timeout)
        data = json.loads(raw)
        msg = data["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        out.append((bool(calls), "非流式 + 工具",
                    f"HTTP {status}，tool_calls={len(calls)}" + (f"，第一个={calls[0]['function']['name']}" if calls else
                                                                "，它只回了话、没调工具")))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:200]
        out.append((False, "非流式 + 工具", f"HTTP {exc.code}：{detail}"))
    except Exception as exc:  # noqa: BLE001
        out.append((False, "非流式 + 工具", f"{type(exc).__name__}: {exc}"))
        return out

    # 2) 流式 + 工具
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    try:
        status, raw = post(url, headers, body, timeout)
        calls, text, usage = sse_tool_calls(raw)
        out.append((bool(calls), "流式 + 工具",
                    f"HTTP {status}，拼回来的调用={calls[:1] or '无'}" +
                    ("" if usage else "，且没收到用量（价目表会用估算）")))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:200]
        out.append((False, "流式 + 工具", f"HTTP {exc.code}：{detail}（空手会自动退回非流式）"))
    except Exception as exc:  # noqa: BLE001
        out.append((False, "流式 + 工具", f"{type(exc).__name__}: {exc}"))

    # 3) 不带工具
    body = {"model": model, "messages": [{"role": "user", "content": "只回答两个字：好的"}],
            "max_tokens": 128}
    try:
        status, raw = post(url, headers, body, timeout)
        data = json.loads(raw)
        text = (data["choices"][0]["message"].get("content") or "").strip()
        usage = data.get("usage") or {}
        out.append((bool(text), "不带工具", f"HTTP {status}，回复={text[:20]!r}，用量={usage or '无'}"))
    except Exception as exc:  # noqa: BLE001
        out.append((False, "不带工具", f"{type(exc).__name__}: {exc}"))
    return out


def check_anthropic(base: str, key: str, model: str, timeout: int) -> list[tuple[bool, str, str]]:
    base = base.rstrip("/")
    url = base + "/v1/messages" if not base.endswith("/v1") else base + "/messages"
    headers = {"Content-Type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"}
    body = {
        "model": model, "max_tokens": 512,
        "system": "You are a coding agent. Use the tool when it helps.",
        "messages": [{"role": "user",
                      "content": "用 pwsh 工具执行 `echo hi`，然后把结果告诉我。必须真的调用工具。"}],
        "tools": [{"name": CMD_SCHEMA["name"], "description": CMD_SCHEMA["description"],
                   "input_schema": CMD_SCHEMA["parameters"]}],
    }
    try:
        status, raw = post(url, headers, body, timeout)
        data = json.loads(raw)
        blocks = data.get("content") or []
        uses = [b for b in blocks if b.get("type") == "tool_use"]
        text = "".join(b.get("text") or "" for b in blocks if b.get("type") == "text")
        return [(bool(uses), "Messages API + 工具",
                 f"HTTP {status}，tool_use={len(uses)}" + (f"，{uses[0]['name']}" if uses else "，它只回了话")),
                (bool(text) or bool(uses), "内容解析", f"文本={text[:20]!r}，用量={data.get('usage') or '无'}")]
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:200]
        return [(False, "Messages API + 工具", f"HTTP {exc.code}：{detail}")]
    except Exception as exc:  # noqa: BLE001
        return [(False, "Messages API + 工具", f"{type(exc).__name__}: {exc}")]


def check_azure(base: str, key: str, model: str, timeout: int, deployment: str, api_version: str):
    base = base.rstrip("/")
    url = f"{base}/openai/deployments/{deployment}/chat/completions?api-version={api_version}"
    headers = {"Content-Type": "application/json", "api-key": key}
    body = {"messages": [{"role": "user", "content": "用 pwsh 工具执行 `echo hi`。"}],
            "tools": [{"type": "function", "function": CMD_SCHEMA}], "tool_choice": "auto"}
    try:
        status, raw = post(url, headers, body, timeout)
        data = json.loads(raw)
        calls = data["choices"][0]["message"].get("tool_calls") or []
        return [(bool(calls), "Azure chat/completions + 工具",
                 f"HTTP {status}，tool_calls={len(calls)}")]
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:200]
        return [(False, "Azure chat/completions + 工具", f"HTTP {exc.code}：{detail}")]
    except Exception as exc:  # noqa: BLE001
        return [(False, "Azure chat/completions + 工具", f"{type(exc).__name__}: {exc}")]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="openai", choices=["openai", "anthropic", "azure"])
    ap.add_argument("--base-url")
    ap.add_argument("--model")
    ap.add_argument("--key")
    ap.add_argument("--config", help="读 agent.json：provider/model/base_url/api_key_env/deployment/api_version")
    ap.add_argument("--deployment")
    ap.add_argument("--api-version", default="2024-10-21")
    ap.add_argument("--timeout", type=int, default=60)
    a = ap.parse_args()

    cfg: dict = {}
    if a.config:
        cfg = json.loads(Path(a.config).read_text(encoding="utf-8-sig"))
    provider = a.provider if a.provider != "openai" or not cfg.get("provider") else cfg["provider"]
    if provider not in ("openai", "anthropic", "azure"):
        provider = "openai"      # deepseek / responses 之类先按 OpenAI 兼容测
    base = a.base_url or cfg.get("base_url") or "https://api.openai.com/v1"
    model = a.model or cfg.get("model") or "gpt-4o-mini"
    key = a.key or cfg.get("api_key_env") or ""
    deployment = a.deployment or cfg.get("deployment") or model
    api_version = a.api_version or cfg.get("api_version") or "2024-10-21"

    if not key:
        print("没有密钥：用 --key 传，或 --config 指向一份填了 api_key_env 的 agent.json")
        return 2

    print(f"测的是：provider={provider}  model={model}  base={base}  密钥=***{key[-4:]}")
    if provider == "anthropic":
        rows = check_anthropic(base, key, model, a.timeout)
    elif provider == "azure":
        rows = check_azure(base, key, model, a.timeout, deployment, api_version)
    else:
        rows = check_openai(base, key, model, a.timeout)

    for ok, name, detail in rows:
        print(("PASS  " if ok else "FAIL  ") + name + "  " + detail)
    bad = sum(1 for ok, _, _ in rows if not ok)
    if bad == 0:
        print("\n这家可以用：能带工具跑，空手的循环就走得通。")
    elif bad == len(rows):
        print("\n这家现在用不了：看上面的 HTTP 报错。参数不认的，空手会自动降级重试；"
              "地址/鉴权错的，按报错改 base_url 或换密钥变量。")
    else:
        print("\n部分可用：至少有一项没过，先看是哪一项——工具不通等于干不了活。")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
