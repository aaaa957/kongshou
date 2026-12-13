from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any


class TranscriptError(Exception):
    pass


_UNRUN = "[harness] 这条命令没有执行（上一轮在它执行前就结束了）。"


class Transcript:
    """The conversation, stored in the environment as an editable file.

    The file contains the provider-native request body seed:
      openai    -> {"messages": [...]}
      anthropic -> {"system": "...", "messages": [...]}
      mock      -> {"messages": [...]}   (openai-shaped)

    Whatever the model writes into that file is what gets sent next, as long as
    it validates and the API accepts it.
    """

    def __init__(self, path: str | Path, provider: str):
        self.path = Path(path)
        self.provider = provider
        self.payload: dict[str, Any] = {}
        self._baseline: str = ""
        self._snapshot: dict[str, Any] | None = None
        self.last_repairs: list[str] = []

    # ---------------- construction ----------------

    def seed(self, system_prompt: str, user_task: Any) -> None:
        if self.provider == "anthropic":
            self.payload = {
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_task}],
            }
        else:
            self.payload = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_task},
                ]
            }
        self.write()

    def append_user(self, content: Any) -> None:
        """追加一条用户消息。content 可以是字符串，也可以是带图片的 parts 列表。"""
        self.messages.append({"role": "user", "content": content})

    # ---------------- disk sync ----------------

    def load(self) -> None:
        """接着上次那份记忆跑：读回文件并校验，不改写它。

        配对只做宽松检查：一份被停掉/手改过的记忆可能留着"有 tool_calls 没结果"
        的尾巴，那是可修的，不该让整条会话打不开。真正的修复在 repair() 里做。
        """
        raw = self.path.read_text(encoding="utf-8")
        data = json.loads(raw)
        self._validate(data, pairing=False)
        self.payload = data
        self._baseline = self._hash_text(raw)

    def write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.payload, ensure_ascii=False, indent=1)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, self.path)
        self._baseline = self._hash_text(text)

    def _hash_file(self) -> str | None:
        try:
            return self._hash_text(self.path.read_text(encoding="utf-8", errors="replace"))
        except FileNotFoundError:
            return None

    @staticmethod
    def _hash_text(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def edited(self) -> bool:
        current = self._hash_file()
        return current is not None and current != self._baseline

    # ---------------- adopting edits ----------------

    def snapshot(self) -> None:
        self._snapshot = copy.deepcopy(self.payload)

    def restore_snapshot(self) -> None:
        if self._snapshot is not None:
            self.payload = copy.deepcopy(self._snapshot)
            self.write()

    def adopt(self) -> tuple[bool, str | None]:
        """Adopt the on-disk version. Returns (adopted, error)."""
        if not self.edited():
            return False, None
        self.snapshot()
        try:
            raw = self.path.read_text(encoding="utf-8")
            data = json.loads(raw)
            self._validate(data, pairing=False)
        except Exception as exc:  # malformed -> revert with feedback
            self.restore_snapshot()
            return False, f"{type(exc).__name__}: {exc}"
        self.payload = data
        # 结构对但配对断了（比如把 assistant 的 tool_calls 删了却留下 tool 结果）：
        # 不整份退回，就地修好，再把修了什么写回给模型看。
        # 这一轮自己的 tool_calls 还没执行完，末尾别替它补结果。
        self.last_repairs = self.repair(fill_tail=False)
        self.write()
        return True, None

    def _validate(self, data: Any, pairing: bool = True) -> None:
        if not isinstance(data, dict):
            raise TranscriptError("top level must be a JSON object")
        msgs = data.get("messages")
        if not isinstance(msgs, list) or not msgs:
            raise TranscriptError('"messages" must be a non-empty list')
        if self.provider == "anthropic":
            if "system" in data and not isinstance(data["system"], str):
                raise TranscriptError('"system" must be a string')
            allowed = {"user", "assistant"}
        else:
            allowed = {"system", "user", "assistant", "tool"}
        for i, m in enumerate(msgs):
            if not isinstance(m, dict):
                raise TranscriptError(f"messages[{i}] is not an object")
            role = m.get("role")
            if role not in allowed:
                raise TranscriptError(f"messages[{i}].role={role!r} not allowed for {self.provider}")
            if "content" not in m and "tool_calls" not in m:
                raise TranscriptError(f"messages[{i}] has neither content nor tool_calls")
        if pairing:
            self._check_pairing(msgs)

    def _pairs(self, messages: list[dict]) -> list[str]:
        """按顺序走一遍，返回配对问题的人话描述（空列表 = 合法）。"""
        problems: list[str] = []
        if self.provider == "anthropic":
            pending: list[str] = []
            for i, m in enumerate(messages):
                blocks = m.get("content")
                if not isinstance(blocks, list):
                    if pending:
                        problems.append(f"messages[{i}] 之前有 {len(pending)} 个 tool_use 没有 tool_result")
                        pending = []
                    continue
                kinds = set()
                for b in blocks:
                    if not isinstance(b, dict):
                        continue
                    kinds.add(b.get("type"))
                    if b.get("type") == "tool_use":
                        pending.append(str(b.get("id")))
                    elif b.get("type") == "tool_result":
                        tid = str(b.get("tool_use_id"))
                        if tid in pending:
                            pending.remove(tid)
                        else:
                            problems.append(f"messages[{i}] 的 tool_result 没有对应的 tool_use（{tid}）")
                if m.get("role") != "user" and pending:
                    problems.append(f"messages[{i}] 之前有 {len(pending)} 个 tool_use 没有 tool_result")
                    pending = []
            return problems

        pending: list[str] = []
        for i, m in enumerate(messages):
            role = m.get("role")
            if role == "tool":
                tid = str(m.get("tool_call_id"))
                if tid in pending:
                    pending.remove(tid)
                else:
                    problems.append(f"messages[{i}] 是一条 tool 结果，但前面没有对应的 tool_calls（{tid}）")
                continue
            if pending:
                problems.append(f"messages[{i}]（{role}）之前还有 {len(pending)} 个 tool_calls 没有 tool 结果")
                pending = []
            if role == "assistant":
                for c in m.get("tool_calls") or []:
                    if isinstance(c, dict) and c.get("id"):
                        pending.append(str(c["id"]))
        # 末尾允许 pending：命令还没跑完 / 被停掉，repair() 会补一条"未执行"
        return problems

    def _check_pairing(self, messages: list[dict]) -> None:
        problems = self._pairs(messages)
        if problems:
            raise TranscriptError(
                "消息配对不合法（API 会直接 400）：" + "；".join(problems[:4])
            )

    def repair(self, fill_tail: bool = True) -> list[str]:
        """把断掉的 tool_calls / tool 结果配对修好，写回文件，返回修了什么。

        规则只有两条，都是 API 的硬要求：
          1. 每条 tool 结果前面必须有带同 id 的 tool_calls —— 孤儿结果丢掉；
          2. 每个 tool_calls 后面必须有对应的结果 —— 没执行的补一条"未执行"。
        其它内容一个字不动。

        fill_tail=False 用于"一轮还没跑完"的时候：末尾那条 tool_calls 的结果
        正要由 harness 自己补上，这时候替它补一条"未执行"就会变成两条结果。
        """
        notes: list[str] = []
        msgs = self.messages
        if self.provider == "anthropic":
            out, _ = self._repair_anthropic(msgs, notes, fill_tail)
        else:
            out, _ = self._repair_openai(msgs, notes, fill_tail)
        if out != msgs:
            self.payload["messages"] = out
            self.write()
        self.last_repairs = notes
        return notes

    @staticmethod
    def _repair_openai(msgs: list[dict], notes: list[str], fill_tail: bool = True
                       ) -> tuple[list[dict], list[str]]:
        out: list[dict] = []
        pending: list[str] = []
        made_up = 0
        orphan = 0

        def flush():
            nonlocal made_up
            for pid in pending:
                out.append({"role": "tool", "tool_call_id": pid, "content": _UNRUN})
                made_up += 1
            pending.clear()

        for i, m in enumerate(msgs):
            if m.get("role") == "tool":
                tid = str(m.get("tool_call_id"))
                if tid in pending:
                    pending.remove(tid)
                    out.append(m)
                else:
                    orphan += 1
                    notes.append(f"messages[{i}] 是没有 tool_calls 的孤儿结果，已删除")
                continue
            flush()
            out.append(m)
            if m.get("role") == "assistant":
                for c in m.get("tool_calls") or []:
                    if isinstance(c, dict) and c.get("id"):
                        pending.append(str(c["id"]))
        if fill_tail:
            flush()
        if made_up:
            notes.append(f"补了 {made_up} 条「未执行」的 tool 结果")
        if orphan and not any("孤儿" in n for n in notes):
            notes.append(f"删了 {orphan} 条孤儿 tool 结果")
        return out, pending

    @staticmethod
    def _repair_anthropic(msgs: list[dict], notes: list[str], fill_tail: bool = True
                          ) -> tuple[list[dict], list[str]]:
        out: list[dict] = []
        pending: list[str] = []
        made_up = 0
        orphan = 0

        def flush():
            nonlocal made_up
            if not pending:
                return
            blocks = [{"type": "tool_result", "tool_use_id": pid, "content": _UNRUN} for pid in pending]
            out.append({"role": "user", "content": blocks})
            made_up += len(blocks)
            pending.clear()

        for i, m in enumerate(msgs):
            blocks = m.get("content")
            if not isinstance(blocks, list):
                flush()
                out.append(m)
                continue
            kept = []
            is_result_msg = any(isinstance(b, dict) and b.get("type") == "tool_result" for b in blocks)
            if not is_result_msg:
                flush()
            for b in blocks:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    tid = str(b.get("tool_use_id"))
                    if tid in pending:
                        pending.remove(tid)
                        kept.append(b)
                    else:
                        orphan += 1
                        notes.append(f"messages[{i}] 的孤儿 tool_result（{tid}）已删除")
                    continue
                kept.append(b)
            if kept:
                nm = dict(m)
                nm["content"] = kept
                out.append(nm)
            if m.get("role") == "assistant":
                for b in kept:
                    if isinstance(b, dict) and b.get("type") == "tool_use":
                        pending.append(str(b.get("id")))
        if fill_tail:
            flush()
        if made_up:
            notes.append(f"补了 {made_up} 条「未执行」的 tool_result")
        if orphan and not any("孤儿" in n for n in notes):
            notes.append(f"删了 {orphan} 条孤儿 tool_result")
        return out, pending

    # ---------------- appending ----------------

    @property
    def messages(self) -> list[dict]:
        return self.payload["messages"]

    def append_assistant(self, message: dict) -> None:
        self.messages.append(message)

    def append_tool_results(self, results: list[dict], footer: str) -> None:
        """results: provider-native tool result entries, in call order."""
        if not results:
            return
        if self.provider == "anthropic":
            blocks = [r for r in results]
            blocks.append({"type": "text", "text": footer})
            self.messages.append({"role": "user", "content": blocks})
        else:
            for i, r in enumerate(results):
                if i == len(results) - 1:
                    r = dict(r)
                    r["content"] = f"{r.get('content', '')}\n{footer}"
                self.messages.append(r)

    def append_plain(self, role: str, text: str) -> None:
        """Host-level note (used only for error feedback, never for steering)."""
        self.messages.append({"role": role, "content": text})

    def to_request(self) -> dict:
        return copy.deepcopy(self.payload)
