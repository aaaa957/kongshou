"""0.9.5：卡片改名、记忆配对自动修好（那次 400 的根因）。

Run: python tests/v11.py
"""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kongshou.config import Config
from kongshou.loop import Harness
from kongshou.providers import BaseProvider, OpenAIProvider, ProviderError, Response, ToolCall
from kongshou.transcript import Transcript, TranscriptError
from kongshou.web import Handler

RESULTS: list[tuple[bool, str, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    RESULTS.append((bool(cond), name, detail))


def get_json(base: str, path: str) -> dict:
    import urllib.request

    with urllib.request.urlopen(base + path, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def get_text(base: str, path: str) -> tuple[int, str]:
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(base + path, timeout=30) as r:
            return r.status, r.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def post(base: str, path: str, payload: dict) -> tuple[int, dict]:
    import urllib.error
    import urllib.request

    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, {"raw": body}


def wait_done(base: str, run_id: str, limit: float = 120.0) -> list[dict]:
    deadline, events, nxt = time.time() + limit, [], 0
    while time.time() < deadline:
        j = get_json(base, f"/api/poll?run_id={run_id}&from={nxt}")
        events.extend(j.get("events") or [])
        nxt = j.get("next", nxt)
        if j.get("done"):
            return events
        time.sleep(0.15)
    return events


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def base_payload() -> dict:
    return {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "干点活"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "a1", "type": "function",
                 "function": {"name": "pwsh", "arguments": "{\"command\":\"echo hi\"}"}}]},
            {"role": "tool", "tool_call_id": "a1", "content": "hi"},
            {"role": "assistant", "content": "好了"},
        ]
    }


def main() -> int:
    tmp = Path(__file__).parent / "_tmp_v11"
    if tmp.exists():
        import shutil

        shutil.rmtree(tmp)
    tmp.mkdir()

    # 1) 合法的记忆：配对检查通过
    p = tmp / "a.json"
    write(p, base_payload())
    tr = Transcript(p, "openai")
    tr.load()
    ok = True
    try:
        tr._check_pairing(tr.messages)
    except TranscriptError:
        ok = False
    check("well-formed transcript passes pairing", ok)

    # 2) 孤儿 tool 结果（正是那次 400）：严格校验拦下，repair 就地删掉
    bad = base_payload()
    bad["messages"].insert(3, {"role": "tool", "tool_call_id": "zzz", "content": "野的"})
    write(p, bad)
    tr = Transcript(p, "openai")
    tr.load()
    try:
        tr._check_pairing(tr.messages)
        rejected = False
    except TranscriptError:
        rejected = True
    check("orphan tool result is rejected by strict check", rejected)

    notes = tr.repair()
    roles = [m.get("role") for m in tr.messages]
    ids = [m.get("tool_call_id") for m in tr.messages if m.get("role") == "tool"]
    check("repair drops the orphan", "zzz" not in ids and notes, f"notes={notes}")
    check("repair keeps the valid pair", "a1" in ids and roles.count("assistant") == 2, str(roles))
    tr._check_pairing(tr.messages)
    check("repaired transcript validates", True)

    # 3) 助手发了 tool_calls 却没有结果（停在中途）：补一条「未执行」
    p2 = tmp / "b.json"
    write(p2, {"messages": [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "跑一下"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "b1", "type": "function", "function": {"name": "pwsh", "arguments": "{}"}},
            {"id": "b2", "type": "function", "function": {"name": "pwsh", "arguments": "{}"}}]},
    ]})
    tr2 = Transcript(p2, "openai")
    tr2.load()
    notes = tr2.repair()
    tools = [m for m in tr2.messages if m.get("role") == "tool"]
    check("missing tool results are filled", {t.get("tool_call_id") for t in tools} == {"b1", "b2"}, str(notes))
    check("filled results say not executed", "没有执行" in tools[0].get("content", ""))

    # 4) 模型自己改坏了：adopt 不整份回滚，修好并把修了什么记下来
    p3 = tmp / "c.json"
    tr3 = Transcript(p3, "openai")
    tr3.seed("sys", "任务")
    broken = base_payload()
    broken["messages"].insert(1, {"role": "tool", "tool_call_id": "ghost", "content": "x"})
    write(p3, broken)          # 绕过 write()，模拟模型自己动文件
    adopted, err = tr3.adopt()
    check("adopt accepts a repairable edit", adopted and err is None, f"{adopted} {err}")
    check("adopt reports what it repaired", bool(tr3.last_repairs), str(tr3.last_repairs))
    check("adopt wrote the repair back",
          "ghost" not in p3.read_text(encoding="utf-8"))

    # 5) 一个停在 tool_calls 上的会话：开跑前自动修好并说出来
    sess = tmp / "sessions" / "20260101-000000-abcd"
    write(sess / "transcript.json", {"messages": [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "你好"},
        {"role": "assistant", "content": "在",
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "pwsh", "arguments": "{\"command\":\"echo x\"}"}}]},
    ]})
    events: list[dict] = []
    cfg = Config(provider="mock", model="mock-model", session_dir=str(sess), max_turns=1,
                 confirm_risky=False, verbose=False)
    Harness(cfg, "继续", tmp / "ws", on_event=events.append,
            resume_from=sess / "transcript.json").run()
    notices = [e.get("message", "") for e in events if e.get("type") == "notice"]
    check("run repairs before sending and says so",
          any("自动修好" in n for n in notices), str(notices[:2]))

    # 7) 思考链：DeepSeek 必须原样回传，别家必须剥掉
    ds = OpenAIProvider(Config(provider="openai", model="deepseek-flash",
                               base_url="https://api.deepseek.com/v1", thinking="on"))
    msgs = [{"role": "assistant", "content": "x", "reasoning_content": "想过了"}]
    check("deepseek keeps reasoning_content on the wire",
          ds._wire_messages(msgs)[0].get("reasoning_content") == "想过了")
    body = ds._body({"messages": msgs}, [], "max_tokens")
    check("deepseek gets thinking.enabled", body.get("thinking") == {"type": "enabled"}, str(body.get("thinking")))
    ds.cfg.thinking = "off"
    off = ds._body({"messages": msgs}, [], "max_tokens")
    check("deepseek thinking off uses thinking.disabled",
          off.get("thinking") == {"type": "disabled"} and "reasoning_effort" not in off, str(off))
    other = OpenAIProvider(Config(provider="openai", model="gpt-4o",
                                  base_url="https://api.openai.com/v1", thinking="on"))
    check("other providers never see reasoning_content",
          "reasoning_content" not in other._wire_messages(msgs)[0])

    class Script(BaseProvider):
        needs_key = False
        native_image_part = "text"

        def __init__(self, steps):
            super().__init__(Config(provider="mock", model="mock-model"))
            self.steps = list(steps)

        def complete(self, payload, tools, on_delta=None):
            step = self.steps.pop(0)
            if isinstance(step, Exception):
                raise step
            return step

        def tool_result(self, call, output: str) -> dict:
            return {"role": "tool", "tool_call_id": call.id, "content": output}

    def report_of(events: list[dict]) -> dict:
        done = [e for e in events if e.get("type") == "done"]
        return (done[-1].get("report") or {}) if done else {}

    # 8) 撞上 "reasoning_content must be passed back"：自动关思考重发，并记住这份会话
    sess2 = tmp / "sessions" / "r1"
    cfg2 = Config(provider="mock", model="mock-model", session_dir=str(sess2),
                  max_turns=2, confirm_risky=False, verbose=False, thinking="on",
                  reasoning_effort="max")
    events2: list[dict] = []
    h2 = Harness(cfg2, "任务", tmp / "ws2", on_event=events2.append)
    h2.provider = Script([
        ProviderError("HTTP 400: The `reasoning_content` in the thinking mode must be passed back to the API.", 400),
        Response(text="好了", assistant_message={"role": "assistant", "content": "好了"}),
    ])
    h2.run()
    rep2 = report_of(events2)
    notes2 = [e.get("message", "") for e in events2 if e.get("type") == "notice"]
    check("400 reasoning -> retried and finished", rep2.get("status") == "done", str(rep2.get("status")))
    check("400 reasoning -> thinking turned off", cfg2.thinking == "off" and cfg2.reasoning_effort is None)
    check("400 reasoning -> remembered in the report", rep2.get("reasoning_echo_missing") is True, str(rep2))
    check("400 reasoning -> said why", any("reasoning_content" in n for n in notes2), str(notes2))

    # 9) 反过来：接口不接受思维链，剥掉重发
    sess3 = tmp / "sessions" / "r2"
    cfg3 = Config(provider="mock", model="mock-model", session_dir=str(sess3),
                  max_turns=2, confirm_risky=False, verbose=False)
    events3: list[dict] = []
    h3 = Harness(cfg3, "任务", tmp / "ws3", on_event=events3.append)
    prov3 = Script([
        ProviderError("HTTP 400: reasoning_content is not allowed in this request", 400),
        Response(text="好了", assistant_message={"role": "assistant", "content": "好了"}),
    ])
    h3.provider = prov3
    h3.run()
    rep3 = report_of(events3)
    notes3 = [e.get("message", "") for e in events3 if e.get("type") == "notice"]
    check("400 not-allowed reasoning -> strip and retry",
          rep3.get("status") == "done" and prov3.strip_reasoning, f"{rep3.get('status')} {prov3.strip_reasoning}")
    check("400 not-allowed reasoning -> said so", any("去掉" in n for n in notes3), str(notes3))

    # 10) 模型改写记忆时删掉了这一轮的 assistant：补回来，工具结果有归属
    sess4 = tmp / "sessions" / "r3"
    cfg4 = Config(provider="mock", model="mock-model", session_dir=str(sess4),
                  max_turns=4, confirm_risky=False, verbose=False)
    events4: list[dict] = []
    h4 = Harness(cfg4, "任务", tmp / "ws4", on_event=events4.append)
    target = h4.transcript_path
    squash = (
        'python -c "import json,io;p=r\'' + str(target) + '\';'
        "json.dump({'messages':[{'role':'system','content':'sys'},{'role':'user','content':'压缩后'}]},"
        "io.open(p,'w',encoding='utf-8'),ensure_ascii=False)\""
    )
    h4.provider = Script([
        Response(text="", tool_calls=[ToolCall(id="c9", name="pwsh", arguments={"command": squash})],
                 assistant_message={"role": "assistant", "content": None, "tool_calls": [
                     {"id": "c9", "type": "function",
                      "function": {"name": "pwsh", "arguments": json.dumps({"command": squash})}}]}),
        Response(text="好了", assistant_message={"role": "assistant", "content": "好了"}),
    ])
    h4.run()
    rep4 = report_of(events4)
    saved = json.loads(target.read_text(encoding="utf-8"))["messages"]
    has_owner = any(m.get("role") == "assistant" and any(
        (tc or {}).get("id") == "c9" for tc in (m.get("tool_calls") or [])) for m in saved)
    has_result = any(m.get("role") == "tool" and m.get("tool_call_id") == "c9" for m in saved)
    notes4 = [e.get("message", "") for e in events4 if e.get("type") == "notice"]
    check("squashed assistant is restored", has_owner and has_result, str([m.get("role") for m in saved]))
    check("squashed assistant restoration is explained", any("补回去" in n for n in notes4), str(notes4))
    check("run after squash finishes", rep4.get("status") == "done", str(rep4.get("status")))


    # 11) 真走一遍 HTTP：DeepSeek 形状的响应 -> 存进记忆 -> 下一次请求原样带回
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen: list[dict] = []

    class DS(BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            seen.append(body)
            if len(seen) == 1:
                msg = {"role": "assistant", "content": "", "reasoning_content": "先想一下",
                       "tool_calls": [{"id": "t1", "type": "function",
                                       "function": {"name": "pwsh", "arguments": "{\"command\":\"echo hi\"}"}}]}
            else:
                msg = {"role": "assistant", "content": "好了"}
            out = json.dumps({"choices": [{"message": msg}],
                              "usage": {"prompt_tokens": 3, "completion_tokens": 2}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass

    fake = HTTPServer(("127.0.0.1", 0), DS)
    threading.Thread(target=fake.serve_forever, daemon=True).start()
    dcfg = Config(provider="openai", model="deepseek-chat", thinking="on", reasoning_effort="max",
                  base_url=f"http://127.0.0.1:{fake.server_address[1]}/v1",
                  api_key_env="sk-test-0123456789abcdef", verbose=False)
    dp = OpenAIProvider(dcfg)
    first = dp.complete({"messages": [{"role": "system", "content": "s"},
                                      {"role": "user", "content": "u"}]}, [])
    p5 = tmp / "d.json"
    tr5 = Transcript(p5, "openai")
    tr5.seed("s", "u")
    tr5.append_assistant(first.assistant_message)
    tr5.write()
    saved5 = json.loads(p5.read_text(encoding="utf-8"))["messages"]
    check("reasoning is written to memory",
          saved5[-1].get("reasoning_content") == "先想一下", str(saved5[-1]))
    dp.complete({"messages": tr5.messages}, [])
    echoed = seen[1]["messages"][-1].get("reasoning_content")
    check("next request echoes reasoning_content", echoed == "先想一下", str(seen[1]["messages"][-1]))
    check("next request sends thinking.enabled",
          seen[1].get("thinking") == {"type": "enabled"}, str(seen[1].get("thinking")))
    fake.shutdown()

    # 6) 改名 + 改名后追问不丢
    Handler.workdir = tmp
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    sid = "20260101-000000-abcd"
    report = {"session_id": sid, "task": "你好啊", "status": "done", "provider": "mock",
              "model": "mock-model", "turns": 3, "cost_usd": 0.01}
    write(sess / "run_report.json", report)

    def session_of(sid: str) -> dict:
        rows = get_json(base, "/api/sessions")["sessions"]
        return next((s for s in rows if s.get("session_id") == sid), {})

    sessions = get_json(base, "/api/sessions")["sessions"]
    check("sessions carry an empty title by default",
          sessions and session_of(sid).get("title") == "", str(sessions[:1]))

    code, j = post(base, "/api/session/rename", {"session_id": sid, "title": "  我的  试验  "})
    check("rename trims and stores", code == 200 and j.get("title") == "我的 试验", f"{code} {j}")
    check("rename shows up in the list", session_of(sid)["title"] == "我的 试验")

    code, run = post(base, "/api/follow", {"session_id": sid, "task": "接着说", "provider": "mock",
                                           "workdir": str(tmp / "ws"), "budget": "0",
                                           "confirm_risky": False})
    if code == 200:
        wait_done(base, run.get("run_id", sid))
        after = session_of(sid)
        check("title survives a follow-up run", after.get("title") == "我的 试验", str(after))
        check("task still remembers the first question", after.get("task") == "你好啊", str(after.get("task")))
    else:
        check("follow after rename starts", False, f"{code} {run}")

    post(base, "/api/session/rename", {"session_id": sid, "title": ""})
    check("empty rename falls back to the task", session_of(sid)["title"] == "")

    # 9) 最大轮次 0 = 不限：不会被 4 轮之外的上限截断，照常跑完
    code, run = post(base, "/api/run", {"task": "跑一下就收工", "provider": "mock",
                                        "workdir": str(tmp / "ws-inf"), "max_turns": "0",
                                        "budget": "0", "confirm_risky": False})
    if code == 200:
        events = wait_done(base, run.get("run_id", ""))
        finals = [e for e in events if e.get("type") == "final"]
        capped = [e for e in events if e.get("type") == "max_turns"]
        check("max_turns=0 means no turn cap", bool(finals) and not capped,
              f"final={len(finals)} capped={len(capped)}")
    else:
        check("max_turns=0 run starts", False, f"{code} {run}")

    # 10) 停止之后别在底下继续喊"还在后台跑"
    page = (Path(__file__).resolve().parents[1] / "kongshou" / "static" / "index.html").read_text(encoding="utf-8")
    check("stop marks the run so the lost bar closes",
          "stopped.add(runId)" in page and "stopped.has(runId)" in page)
    check("max turns has an unlimited switch",
          'id="turnsInf"' in page and 'body.max_turns="0"' in page)

    # 11) 子代理：源码说 `python -m kongshou`，打包版说 exe + 等待 + 答复文件
    import sys as _sys

    def prompt_of(frozen: bool) -> str:
        had, old = hasattr(_sys, "frozen"), getattr(_sys, "frozen", None)
        if frozen:
            _sys.frozen = True
        try:
            d2 = tmp / ("ws-src" if not frozen else "ws-exe")
            h = Harness(Config(provider="mock", session_dir=str(d2 / "s")), "x", d2,
                        on_event=lambda e: None)
            return h.transcript.payload["messages"][0]["content"]
        finally:
            if frozen and not had:
                del _sys.frozen
            elif had:
                _sys.frozen = old

    src_prompt, exe_prompt = prompt_of(False), prompt_of(True)
    check("source build tells the model about python -m kongshou",
          "python -m kongshou --answer-only" in src_prompt)
    check("exe build points at Start-Process -Wait and --answer-file",
          "Start-Process -Wait" in exe_prompt and "--answer-file" in exe_prompt)
    check("exe build no longer advertises python -m kongshou",
          "python -m kongshou" not in exe_prompt)

    # 12) 子代理会话：历史里能看见、点开能读（不用真起进程，按磁盘结构造一份）
    sub = sess / "subs" / "a1"
    sub.mkdir(parents=True, exist_ok=True)
    write(sub / "transcript.json", {"messages": [
        {"role": "system", "content": "you are a sub-agent"},
        {"role": "user", "content": "你是一个子代理。请在当前目录创建 hello_a1.txt"},
        {"role": "assistant", "content": "完成。"},
    ]})
    (sub / "events.jsonl").write_text('{"type": "meter", "turn": 1}\n{"type": "meter", "turn": 2}\n',
                                      encoding="utf-8")
    write(sub / "run_report.json", {"task": "子代理 a1", "status": "done", "turns": 2, "cost_usd": 0.01})
    # 还在跑的子代理：没有 run_report，只有正在写的 transcript
    live_sub = sess / "subs" / "a9"
    live_sub.mkdir(parents=True, exist_ok=True)
    write(live_sub / "transcript.json", {"messages": [{"role": "user", "content": "还在跑的子代理 a9"}]})
    rows = get_json(base, "/api/sessions")["sessions"]
    sub_row = next((s for s in rows if s.get("session_id") == "a1"), {})
    check("sub-agent shows up in history", sub_row.get("sub") is True and sub_row.get("parent") == sid,
          str(sub_row)[:120])
    check("sub-agent task comes from its transcript", "子代理" in (sub_row.get("task") or ""))
    check("sub-agent turns counted from events", sub_row.get("turns") == 2, str(sub_row.get("turns")))
    code, tr = get_text(base, "/api/transcript?session_id=a1")
    check("sub-agent transcript is readable", code == 200 and "子代理" in tr, f"{code} {len(tr)}B")
    code, rep = get_text(base, "/api/events?session_id=a1")
    check("sub-agent events are readable", code == 200 and '"meter"' in rep, f"{code} {len(rep)}B")
    live_row = next((s for s in rows if s.get("session_id") == "a9"), {})
    check("still-running sub-agent shows as running",
          live_row.get("running") is True and (live_row.get("turns") or 0) >= 1, str(live_row)[:120])

    # 13) 中文乱码：Windows PowerShell 5.1 默认按 ANSI 读写，必须钉成 UTF-8
    import inspect

    from kongshou import shell as ks_shell
    src = inspect.getsource(ks_shell._argv)
    check("shell pins Get-Content to utf-8 (5.1 would read mojibake)",
          "Get-Content:Encoding" in src and "[Text.Encoding]::UTF8" in src)
    res = ks_shell.run("Write-Output '中文测试'", tmp, "pwsh", 30)
    check("non-ascii output survives the pipe", "中文测试" in res.output,
          res.output.strip()[:40] or "(empty)")

    # 14) 子代理重名（a1、a2）靠 parent 区分；删父会话把子代理一起删
    other = tmp / "sessions" / "20260101-000000-zzzz"
    (other / "subs" / "a1").mkdir(parents=True, exist_ok=True)
    write(other / "run_report.json", {"session_id": "20260101-000000-zzzz", "task": "另一个父", "status": "done"})
    write(other / "subs" / "a1" / "run_report.json", {"task": "另一个父的 a1", "status": "done", "turns": 1})
    write(other / "subs" / "a1" / "transcript.json",
          {"messages": [{"role": "user", "content": "另一个父的 a1 的记忆"}]})
    code, tr = get_text(base, "/api/transcript?session_id=a1&parent=20260101-000000-zzzz")
    check("same-name sub-agent resolved by parent", code == 200 and "另一个父" in tr, f"{code} {len(tr)}B")
    code, tr2 = get_text(base, "/api/transcript?session_id=a1&parent=" + sid)
    check("parent keeps the two a1 apart", code == 200 and "另一个父" not in tr2, f"{code} {len(tr2)}B")

    code, j = post(base, "/api/session/delete", {"session_id": "20260101-000000-zzzz"})
    check("deleting a parent removes it", code == 200 and not other.exists(), f"{code} {j}")
    check("deleting a parent takes the sub-agents with it", code == 200 and not (other / "subs").exists())

    passed = sum(1 for ok, _, _ in RESULTS if ok)
    for ok, name, detail in RESULTS:
        print(("PASS  " if ok else "FAIL  ") + name + (("      " + detail) if detail and not ok else ""))
    print(f"\n{passed}/{len(RESULTS)} passed")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
