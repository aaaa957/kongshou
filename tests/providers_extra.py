"""Azure OpenAI 与 OpenAI Responses 两条适配路径，用本地假服务端验证。

检查的是这两条路径真正不同的地方：
  azure      —— URL 形状（deployments/<名>/chat/completions?api-version=）与 api-key 头
  responses  —— messages 翻译成 input items，输出解析回 chat 形状的 transcript

Run: python tests/providers_extra.py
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
CALL_ARGS = json.dumps({"command": ECHO})


class Stub:
    def __init__(self, kind: str):
        self.kind = kind
        self.hits: list[dict] = []      # {"path":..., "headers":..., "body":...}

    def reply(self, n: int) -> dict:
        if self.kind == "azure":
            if n == 0:
                return {"choices": [{"message": {
                    "role": "assistant", "content": None,
                    "tool_calls": [{"id": "call_z", "type": "function",
                                    "function": {"name": TOOL, "arguments": CALL_ARGS}}]}}],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 50,
                              "prompt_tokens_details": {"cached_tokens": 400}}}
            return {"choices": [{"message": {"role": "assistant", "content": "all done"}}],
                    "usage": {"prompt_tokens": 1200, "completion_tokens": 20}}
        if n == 0:
            return {"output": [
                {"type": "message", "id": "msg_1",
                 "content": [{"type": "output_text", "text": "checking"}]},
                {"type": "function_call", "id": "fc_1", "call_id": "call_y",
                 "name": TOOL, "arguments": CALL_ARGS},
            ], "usage": {"input_tokens": 900, "output_tokens": 40,
                         "input_tokens_details": {"cached_tokens": 300}}}
        return {"output": [{"type": "message", "id": "msg_2",
                            "content": [{"type": "output_text", "text": "all done"}]}],
                "usage": {"input_tokens": 1000, "output_tokens": 12}}


def serve(stub: Stub) -> str:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            stub.hits.append({
                "path": self.path,
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "body": body,
            })
            data = json.dumps(stub.reply(len(stub.hits) - 1)).encode()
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


def run_case(kind: str, tmp: Path) -> list[str]:
    notes = []
    stub = Stub(kind)
    base = serve(stub)
    if kind == "responses":
        base += "/v1"   # 真实默认是 https://api.openai.com/v1
    cfg = Config(
        provider=kind, model="stub-model", base_url=base, api_key_env="STUB_KEY",
        deployment="dep", api_version="2024-10-21",
        price_input=10.0, price_cache_read=1.0, price_cache_write=12.5, price_output=30.0,
        session_dir=str(tmp / kind), verbose=False, max_turns=5,
    )
    code = Harness(cfg, "echo something", tmp / kind / "work").run()
    assert code == 0, f"harness exited {code}"
    assert len(stub.hits) == 2, f"expected 2 posts, got {len(stub.hits)}"
    first, second = stub.hits[0], stub.hits[1]

    if kind == "azure":
        assert first["path"].startswith("/openai/deployments/dep/chat/completions"), first["path"]
        assert "api-version=2024-10-21" in first["path"], first["path"]
        assert first["headers"].get("api-key") == "", "api-key header missing (env unset -> empty)"
        assert "authorization" not in first["headers"], "azure must not send a Bearer token"
        assert first["body"]["tools"][0]["function"]["name"] == TOOL
        assert second["body"]["messages"][-1]["role"] == "tool"
        assert second["body"]["messages"][-1]["tool_call_id"] == "call_z"
        report = json.loads((tmp / kind / "run_report.json").read_text(encoding="utf-8"))
        assert report["cached_input_tokens"] == 400
        expected = (1800 * 10 + 400 * 1 + 70 * 30) / 1e6
        notes.append("deployments path + api-key ok")
    else:
        assert first["path"].startswith("/v1/responses"), first["path"]
        assert first["headers"].get("authorization", "").startswith("Bearer"), "responses uses Bearer"
        assert first["body"]["instructions"].startswith("You are a coding agent"), "system prompt missing"
        assert first["body"]["tools"][0] == {"type": "function", **first["body"]["tools"][0]}
        assert first["body"]["tools"][0]["name"] == TOOL and "parameters" in first["body"]["tools"][0]
        assert first["body"]["store"] is False
        assert "messages" not in first["body"], "responses must not send a messages array"

        items = second["body"]["input"]
        kinds = [i.get("type") or i.get("role") for i in items]
        assert "function_call" in kinds, kinds
        assert "function_call_output" in kinds, kinds
        out = next(i for i in items if i.get("type") == "function_call_output")
        assert out["call_id"] == "call_y", out
        assert "stub-ok" in out["output"], out["output"][:200]
        assert "[harness] turn 1" in out["output"], "meter footer missing"
        assert out is items[-1], "tool result must be the last item"

        raw = (tmp / kind / "transcript.json").read_text(encoding="utf-8")
        assert '"role": "tool"' in raw, "transcript should stay chat-shaped (editable)"
        assert "call_y" in raw
        report = json.loads((tmp / kind / "run_report.json").read_text(encoding="utf-8"))
        assert report["cached_input_tokens"] == 300
        expected = (600 * 10 + 300 * 1 + 40 * 30 + 1000 * 10 + 12 * 30) / 1e6
        notes.append("input items + output parsing ok")

    assert abs(report["cost_usd"] - expected) < 1e-9, f"cost {report['cost_usd']} != {expected}"
    notes.append(f"cost ${report['cost_usd']:.4f}")
    return notes


def main() -> int:
    tmp = Path(__file__).parent / "_tmp_extra"
    tmp.mkdir(exist_ok=True)
    failed = 0
    for kind in ("azure", "responses"):
        try:
            notes = run_case(kind, tmp)
            print(f"PASS  {kind:<10} " + " | ".join(notes))
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {kind:<10} {type(exc).__name__}: {exc}")
    print(f"\n{2 - failed}/2 extra adapters verified (shell={SHELL}, tool={TOOL})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
