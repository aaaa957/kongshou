"""Validate both real provider adapters against local stub servers.

No API key needed: the servers implement just enough of each wire format to
check request construction, tool-call parsing, native message round-trip,
usage accounting, and the editable transcript for anthropic's block format.

Run: python tests/providers_stub.py
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kongshou.config import Config
from kongshou.loop import Harness
from kongshou.shell import resolve_shell, tool_name

SHELL = resolve_shell("auto")
TOOL = tool_name(SHELL)
ECHO = 'Write-Output "stub-ok"' if SHELL == "pwsh" else "echo stub-ok"


class Stub:
    def __init__(self, kind: str):
        self.kind = kind
        self.requests: list[dict] = []

    def reply(self, n: int) -> dict:
        if self.kind == "openai-strict":
            if n <= 1:
                return {
                    "choices": [{"message": {
                        "role": "assistant", "content": None, "reasoning_content": "secret chain of thought",
                        "tool_calls": [{"id": "call_x", "type": "function",
                                        "function": {"name": TOOL, "arguments": json.dumps({"command": ECHO})}}],
                    }}],
                    "usage": {"prompt_tokens": 800, "completion_tokens": 60},
                }
            return {"choices": [{"message": {"role": "assistant", "content": "all done",
                                             "reasoning_content": "done thinking"}}],
                    "usage": {"prompt_tokens": 900, "completion_tokens": 10}}
        if self.kind == "openai":
            if n == 0:
                return {
                    "choices": [{"message": {
                        "role": "assistant", "content": None,
                        "tool_calls": [{"id": "call_x", "type": "function",
                                        "function": {"name": TOOL, "arguments": json.dumps({"command": ECHO})}}],
                    }}],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 50,
                              "prompt_tokens_details": {"cached_tokens": 400}},
                }
            return {"choices": [{"message": {"role": "assistant", "content": "all done"}}],
                    "usage": {"prompt_tokens": 1200, "completion_tokens": 20}}
        if n == 0:
            return {
                "content": [{"type": "text", "text": "checking"},
                            {"type": "tool_use", "id": "toolu_x", "name": TOOL, "input": {"command": ECHO}}],
                "usage": {"input_tokens": 900, "output_tokens": 40,
                          "cache_read_input_tokens": 300, "cache_creation_input_tokens": 100},
            }
        return {"content": [{"type": "text", "text": "all done"}],
                "usage": {"input_tokens": 1100, "output_tokens": 15}}


def serve(stub: Stub) -> str:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            stub.requests.append(body)
            data = json.dumps(stub.reply(len(stub.requests) - 1)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}"


def serve_strict(stub: Stub) -> str:
    """A server that acts like o-series / GPT-5: no max_tokens, no echoed CoT."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            stub.requests.append(body)
            if "max_tokens" in body:
                data = json.dumps({"error": {
                    "message": "Unsupported parameter: 'max_tokens' is not supported with this model. "
                               "Use 'max_completion_tokens' instead.",
                    "type": "invalid_request_error"}}).encode()
                self.send_response(400)
            else:
                data = json.dumps(stub.reply(len(stub.requests) - 1)).encode()
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}"


def run_strict_case(tmp: Path) -> list[str]:
    """Token field fallback + reasoning_content must not be fed back."""
    notes = []
    stub = Stub("openai-strict")
    base = serve_strict(stub)
    cfg = Config(
        provider="openai", model="o-stub", base_url=base, api_key_env="STUB_KEY",
        session_dir=str(tmp / "strict"), verbose=False, max_turns=5,
    )
    code = Harness(cfg, "echo something", tmp / "strict" / "work").run()
    assert code == 0, f"harness exited {code}"
    assert len(stub.requests) == 3, f"expected 3 posts (1 rejected + 2 ok), got {len(stub.requests)}"
    assert "max_tokens" in stub.requests[0], "first attempt should use max_tokens"
    assert "max_tokens" not in stub.requests[1], "retry must drop max_tokens"
    assert stub.requests[1]["max_completion_tokens"] > 0, "retry must send max_completion_tokens"

    raw = (tmp / "strict" / "transcript.json").read_text(encoding="utf-8")
    assert "reasoning_content" not in raw, "thinking must not be written back into the transcript"
    assert "call_x" in raw, "tool call should still round-trip"
    notes.append(f"{len(stub.requests)} posts")
    notes.append("max_tokens→max_completion_tokens ok")
    notes.append("reasoning_content stripped")
    return notes


def run_case(kind: str, tmp: Path) -> list[str]:
    notes = []
    stub = Stub(kind)
    base = serve(stub)
    cfg = Config(
        provider=kind, model="stub-model", base_url=base, api_key_env="STUB_KEY",
        price_input=10.0, price_cache_read=1.0, price_cache_write=12.5, price_output=30.0,
        session_dir=str(tmp / kind), verbose=False, max_turns=5,
    )
    code = Harness(cfg, "echo something", tmp / kind / "work").run()
    assert code == 0, f"harness exited {code}"

    first, second = stub.requests[0], stub.requests[1]
    notes.append(f"{len(stub.requests)} requests")

    if kind == "openai":
        assert first["tools"][0]["function"]["name"] == TOOL
        assert first["messages"][0]["role"] == "system"
        assert second["messages"][-1]["role"] == "tool"
        assert second["messages"][-1]["tool_call_id"] == "call_x"
        assert "[harness] turn 1" in second["messages"][-1]["content"], "meter footer missing"
        assert "stub-ok" in second["messages"][-1]["content"], "tool output missing"
        report = json.loads((tmp / kind / "run_report.json").read_text(encoding="utf-8"))
        assert report["cached_input_tokens"] == 400
        # turn 1: (1000-400) billable + 400 cached + 50 out; turn 2: 1200 billable + 20 out
        expected = (1800 * 10 + 400 * 1 + 70 * 30) / 1e6
    else:
        assert first["system"].startswith("You are a coding agent")
        assert first["tools"][0]["input_schema"]["required"] == ["command"]
        last = second["messages"][-1]
        assert last["role"] == "user", last
        kinds = [b.get("type") for b in last["content"]]
        assert "tool_result" in kinds, kinds
        assert any(b.get("type") == "text" and "[harness] turn 1" in b.get("text", "") for b in last["content"])
        report = json.loads((tmp / kind / "run_report.json").read_text(encoding="utf-8"))
        assert report["cached_input_tokens"] == 300
        # total in 2000 (300 cache-read, 100 cache-write) out 55
        expected = (1600 * 10 + 300 * 1 + 100 * 12.5 + 55 * 30) / 1e6

    assert abs(report["cost_usd"] - expected) < 1e-9, f"cost {report['cost_usd']} != {expected}"
    notes.append(f"cost ${report['cost_usd']:.4f}")
    notes.append("native round-trip ok")
    return notes


def serve_picky(stub: Stub) -> str:
    """A server that refuses thinking-related fields, like many OpenAI-compatible gateways."""

    class Handler(BaseHTTPRequestHandler):
        ok = 0

        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            stub.requests.append(body)
            if "reasoning_effort" in body or "thinking" in body:
                data = json.dumps({"error": {"message": "Unrecognized request argument supplied: reasoning_effort",
                                             "type": "invalid_request_error"}}).encode()
                self.send_response(400)
            else:
                data = json.dumps(stub.reply(Handler.ok)).encode()
                Handler.ok += 1
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}"


def run_thinking_case(tmp: Path) -> list[str]:
    """思考开关：先按用户要求发，被 400 拒了自动丢掉重发；Anthropic 走 budget_tokens。"""
    from kongshou.providers import AnthropicProvider

    stub = Stub("openai")
    base = serve_picky(stub)
    cfg = Config(
        provider="openai", model="stub-thinking", base_url=base, api_key_env="STUB_KEY",
        session_dir=str(tmp / "thinking"), verbose=False, max_turns=5,
        thinking="off", reasoning_effort="high",
        extra_body={"thinking": {"type": "disabled"}},
    )
    code = Harness(cfg, "echo something", tmp / "thinking" / "work").run()
    assert code == 0, f"harness exited {code} (it should survive a rejected optional param)"

    first, second = stub.requests[0], stub.requests[1]
    assert first["reasoning_effort"] == "none", "off must beat the effort level"
    assert first["thinking"] == {"type": "disabled"}, "extra_body should reach the wire"
    assert "reasoning_effort" not in second and "thinking" not in second, "retry must drop them"
    assert len(stub.requests) == 3, f"1 rejected + 2 accepted posts, got {len(stub.requests)}"

    acc = AnthropicProvider(Config(provider="anthropic", model="claude-stub",
                                  max_output_tokens=4096, thinking="on"))
    body = acc._body({"messages": [], "system": "s"}, [], extras=True)
    assert body["thinking"]["type"] == "enabled"
    assert 1024 <= body["thinking"]["budget_tokens"] < 4096, body["thinking"]

    off = AnthropicProvider(Config(provider="anthropic", model="claude-stub", thinking="off"))
    assert "thinking" not in off._body({"messages": []}, [], extras=True), "off means omit it"

    return ["off→none, extra_body on the wire", "400 drops optional params", "anthropic budget ok"]


def main() -> int:
    tmp = Path(__file__).parent / "_tmp_providers"
    tmp.mkdir(exist_ok=True)
    failed = 0
    for kind in ("openai", "anthropic"):
        try:
            notes = run_case(kind, tmp)
            print(f"PASS  {kind:<10} " + " | ".join(notes))
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {kind:<10} {type(exc).__name__}: {exc}")
    try:
        notes = run_strict_case(tmp)
        print("PASS  strict    " + " | ".join(notes))
    except Exception as exc:  # noqa: BLE001
        failed += 1
        print(f"FAIL  strict    {type(exc).__name__}: {exc}")
    try:
        notes = run_thinking_case(tmp)
        print("PASS  thinking  " + " | ".join(notes))
    except Exception as exc:  # noqa: BLE001
        failed += 1
        print(f"FAIL  thinking  {type(exc).__name__}: {exc}")
    print(f"\n{4 - failed}/4 adapters verified (shell={SHELL}, tool={TOOL})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
