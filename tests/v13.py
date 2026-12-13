"""0.9.14：目标模式（自动继续）+ 运行中插话 + 模型举手提问。

Run: python tests/v13.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kongshou.config import Config
from kongshou.loop import Harness, Inbox, goal_mark, strip_goal_mark
from kongshou.providers import BaseProvider, Response, ToolCall, Usage
from kongshou.web import Handler

RESULTS: list[tuple[bool, str, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    RESULTS.append((bool(cond), name, detail))


class Script(BaseProvider):
    needs_key = False
    native_image_part = "text"

    def __init__(self, steps):
        super().__init__(Config(provider="mock", model="mock-model"))
        self.steps = list(steps)

    def complete(self, payload, tools, on_delta=None):
        return self.steps.pop(0) if self.steps else Response(
            text="没料了 [GOAL: done]", assistant_message={"role": "assistant", "content": "没料了 [GOAL: done]"})

    def tool_result(self, call, output: str) -> dict:
        return {"role": "tool", "tool_call_id": call.id, "content": output}


def say(text):
    return Response(text=text, assistant_message={"role": "assistant", "content": text})


def call_sh(command, cid="c1"):
    args = {"command": command}
    return Response(
        text="",
        tool_calls=[ToolCall(cid, "pwsh", args)],
        usage=Usage(input_tokens=100, output_tokens=20),
        assistant_message={"role": "assistant", "content": None,
                           "tool_calls": [{"id": cid, "type": "function",
                                           "function": {"name": "pwsh", "arguments": json.dumps(args)}}]},
    )


def make(tmp: Path, name: str, steps, auto: bool, task: str = "把目录列一下", inbox=None):
    cfg = Config(provider="mock", model="mock-model", session_dir=str(tmp / "sessions" / name),
                 max_turns=8, confirm_risky=False, verbose=False)
    events: list[dict] = []
    h = Harness(cfg, task, tmp / name, on_event=events.append,
                auto_continue=auto, inbox=inbox or Inbox(), interactive=True)
    h.provider = Script(steps)
    return h, events


def kinds(events, kind):
    return [e for e in events if e.get("type") == kind]


def report_of(events):
    done = kinds(events, "done")
    return (done[-1].get("report") or {}) if done else {}


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="ks-v13-") as td:
        tmp = Path(td)

        # 1) 标记解析：写在正文中间、大小写混着都能认出来
        check("goal_mark finds the last marker anywhere in the text",
              goal_mark("先做 A [GOAL: DONE]\n再说 B") == "done")
        check("goal_mark understands blocked on its own line",
              goal_mark("缺密钥，做不了\n[goal: blocked]") == "blocked",
              str(goal_mark("缺密钥，做不了\n[goal: blocked]")))
        check("a blocked marker glued to a sentence is not a hand-raise",
              goal_mark("图都发完了 [GOAL: blocked]——如果你想让我改渲染逻辑，先说方案") is None,
              str(goal_mark("图都发完了 [GOAL: blocked]——如果你想让我改渲染逻辑，先说方案")))
        check("strip_goal_mark removes the marker",
              "[GOAL: done]" not in strip_goal_mark("做完了 [GOAL: done]"))

        # 2) 不开目标模式：还是"不调工具就结束"（旧行为不能变）
        h, ev = make(tmp, "off", [say("好了")], auto=False)
        rc = h.run()
        check("auto off: a plain reply still ends the run", rc == 0 and report_of(ev).get("status") == "done",
              f"rc={rc} status={report_of(ev).get('status')}")
        check("auto off: no auto_continue events", not kinds(ev, "auto_continue"))

        # 2b) 不勾目标模式也能举手：blocked → 等你 → 回答后接着跑
        inbox2 = Inbox()
        h, ev = make(tmp, "ask_off", [say("要你拍板：\n问题：删哪个目录？\n[GOAL: blocked]"),
                                      say("删了 old/，完事。")], auto=False, inbox=inbox2)
        h.wait_timeout_s = 5
        threading.Timer(0.6, lambda: inbox2.push("删 old/")).start()
        rc = h.run()
        check("auto off: raising a hand still waits for the user",
              len(kinds(ev, "waiting")) == 1 and rc == 0 and report_of(ev).get("status") == "done",
              f"rc={rc} waiting={len(kinds(ev, 'waiting'))} status={report_of(ev).get('status')}")
        task_msg = h.transcript.messages[1].get("content") or ""
        check("auto off: the task message explains how to raise a hand",
              "[GOAL: blocked]" in task_msg and "一直给你下一轮" not in task_msg, task_msg[-80:])

        # 3) 目标模式：只汇报 → 自动继续一轮；下一轮动手；最后自己交卷
        h, ev = make(tmp, "auto", [say("我先看看情况。"), call_sh("Write-Output hi"),
                                   say("做完啦 [GOAL: done]")], auto=True)
        rc = h.run()
        rep = report_of(ev)
        check("auto on: a report-only reply triggers auto_continue",
              len(kinds(ev, "auto_continue")) == 1, str(kinds(ev, "auto_continue")))
        check("auto on: finished only after [GOAL: done]",
              rc == 0 and rep.get("status") == "done" and len(h.turns) == 3,
              f"rc={rc} turns={len(h.turns)}")
        finals = kinds(ev, "final")
        check("auto on: the marker is stripped from the final text",
              finals and "[GOAL" not in finals[-1].get("text", "") and finals[-1].get("goal") is True,
              str(finals[-1])[:120] if finals else "(no final)")
        check("auto on: the task message carries the goal rule",
              "这是一目标" in (h.transcript.messages[1].get("content") or "")
              or "这是目标" in (h.transcript.messages[1].get("content") or ""),
              (h.transcript.messages[1].get("content") or "")[-90:])

        # 3b) 正常收尾里顺手挂的 blocked 不能把任务挂住（0.9.17 实测的那种误用）
        h, ev = make(tmp, "glued", [say("6 张图都放出来了。\n\n![a](shots/a.png)\n\n以上是最终输出。\n\n"
                                        "[GOAL: blocked]——如果你想让我改渲染逻辑，先说方案")], auto=False)
        h.wait_timeout_s = 2
        t0 = time.monotonic()
        rc = h.run()
        check("a marker glued to the last sentence does not sit and wait",
              rc == 0 and report_of(ev).get("status") == "done" and time.monotonic() - t0 < 3,
              f"rc={rc} status={report_of(ev).get('status')} waited={time.monotonic() - t0:.1f}s")

        # 3c) 规则只教一次：追问不再重复注入，否则标记会变成"格式要求"
        h, _ = make(tmp, "once", [say("好了 [GOAL: done]")], auto=True)
        h.run()
        cfg2 = Config(provider="mock", model="mock-model", session_dir=str(tmp / "sessions" / "once"),
                      max_turns=3, confirm_risky=False, verbose=False)
        h2 = Harness(cfg2, "", tmp / "once", resume_from=h.transcript_path,
                     follow_up="再来一次", interactive=True)
        h2.provider = Script([say("第二次也好了")])
        h2.run()
        users = [m for m in h2.transcript.messages if m.get("role") == "user"]
        taught = sum(1 for m in users if "这是目标" in (m.get("content") or ""))
        check("the goal rule is taught once, not on every follow-up",
              taught == 1, f"{len(users)} user messages, {taught} carry the rule")

        # 4) 连续两轮只汇报、没动手 → stalled，别无限转
        h, ev = make(tmp, "stall", [say("看一下。"), say("再看一下。"), say("还看。")], auto=True)
        rc = h.run()
        check("auto on: two report-only turns in a row stop as stalled",
              rc == 3 and report_of(ev).get("status") == "stalled" and len(kinds(ev, "stalled")) == 1,
              f"rc={rc} status={report_of(ev).get('status')} turns={len(h.turns)} np={h.no_progress}")

        # 5) 模型举手：blocked → waiting → 用户回答 → 继续 → done
        inbox = Inbox()
        h, ev = make(tmp, "wait", [say("需要你定一下。\n问题：用 A 还是 B？\n[GOAL: blocked]"),
                                   say("好，用 A，做完了 [GOAL: done]")], auto=True, inbox=inbox)
        h.wait_timeout_s = 5
        threading.Timer(0.6, lambda: inbox.push("用 A")).start()
        rc = h.run()
        waits = kinds(ev, "waiting")
        check("blocked -> waiting event with the question",
              waits and "用 A 还是 B" in waits[0].get("question", ""), str(waits[:1])[:140])
        check("waiting -> the reply goes into the memory and the run continues",
              len(kinds(ev, "user_message")) >= 1 and rc == 0 and report_of(ev).get("status") == "done",
              f"rc={rc} user_msgs={len(kinds(ev, 'user_message'))}")

        # 6) 没人回答：到点自己收工，不挂着
        h, ev = make(tmp, "wait_timeout", [say("要你定。\n问题：选哪个？\n[GOAL: blocked]")], auto=True)
        h.wait_timeout_s = 3
        t0 = time.monotonic()
        rc = h.run()
        check("waiting alone times out and stops",
              rc == 3 and report_of(ev).get("status") == "wait_timeout" and time.monotonic() - t0 < 8,
              f"rc={rc} status={report_of(ev).get('status')}")

        # 7) 插话：跑着的时候塞一句，下一轮请求里必须能看到
        inbox = Inbox()
        h, ev = make(tmp, "inbox",
                     [call_sh("Start-Sleep -Seconds 2; '慢命令'"), say("改好了 [GOAL: done]")],
                     auto=True, inbox=inbox)
        threading.Timer(0.4, lambda: inbox.push("别用 Python，用 Node")).start()
        h.run()
        joined = json.dumps(h.transcript.messages, ensure_ascii=False)
        check("mid-run message lands in the transcript",
              "别用 Python" in joined, joined[-120:])
        check("mid-run message is announced as an event",
              any("别用 Python" in (e.get("text") or "") for e in kinds(ev, "user_message")),
              str(kinds(ev, "user_message"))[:120])
        last_user = [m for m in h.transcript.messages if m.get("role") == "user"][-1].get("content")
        check("mid-run message is a plain string, not a nested message",
              isinstance(last_user, str) and "别用 Python" in last_user, repr(last_user)[:100])

        # 8) 没人能回答的场合（子代理、命令行直跑）：不给举手规则，写了也不干等
        cfg = Config(provider="mock", model="mock-model", session_dir=str(tmp / "sessions" / "nobody"),
                     max_turns=4, confirm_risky=False, verbose=False)
        h = Harness(cfg, "只回答两个字：好的", tmp / "nobody", auto_continue=False, interactive=False)
        h.provider = Script([say("缺密钥，做不了 [GOAL: blocked]")])
        h.wait_timeout_s = 1
        t0 = time.monotonic()
        rc = h.run()
        task_msg = h.transcript.messages[1].get("content") or ""
        check("no one can answer (sub-agent): no ask rule is injected",
              "[GOAL: blocked]" not in task_msg and "拍板" not in task_msg, task_msg[-60:])
        check("no one can answer (sub-agent): writing blocked does not sit and wait",
              rc == 0 and time.monotonic() - t0 < 5, f"rc={rc} elapsed={time.monotonic() - t0:.1f}s")

        # 9) 网页层：跑着的时候发 follow，不能再 409，要排进收件箱
        Handler.workdir = tmp
        srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{port}"
        import urllib.request

        def post(path, payload):
            req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return r.status, json.loads(r.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:  # noqa: F401
                return exc.code, json.loads(exc.read().decode() or "{}")

        # mock 的第 2 步会 sleep 3 秒，正好留出"它在跑"的窗口
        code, j = post("/api/run", {"task": "跑个慢命令", "provider": "mock", "model": "mock-model",
                                    "max_turns": 5, "budget": "0"})
        run_id = j.get("run_id")
        time.sleep(1.0)
        code2, j2 = post("/api/follow", {"session_id": run_id, "message": "顺便把日志也清了"})
        check("follow on a running session is queued, not rejected",
              code2 == 200 and j2.get("queued") is True, f"{code2} {j2}")
        check("run started for the inbox test", code == 200 and bool(run_id), f"{code} {j.get('run_id')}")

        # 10) /api/asset：回复里引用的本地图能取到，但只能取工作目录里的图片
        import base64
        import urllib.error

        png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")
        (tmp / "shots").mkdir(exist_ok=True)
        (tmp / "shots" / "ok.png").write_bytes(png)
        (tmp / "shots" / "note.txt").write_text("hi", encoding="utf-8")

        def get_asset(rel):
            try:
                with urllib.request.urlopen(f"{base}/api/asset?p={rel}", timeout=10) as r:
                    return r.status, r.headers.get("Content-Type"), r.read()
            except urllib.error.HTTPError as exc:
                return exc.code, exc.headers.get("Content-Type"), b""

        st, ct, body = get_asset("shots%2Fok.png")
        check("an image inside the working directory is served",
              st == 200 and ct == "image/png" and body.startswith(b"\x89PNG"), f"{st} {ct} {len(body)}B")
        st2, _, _ = get_asset("..%2Fescape.png")
        st3, _, _ = get_asset("shots%2Fnote.txt")
        check("paths outside the working directory are refused",
              st2 in (400, 403, 404), str(st2))
        check("non-image files are refused", st3 in (400, 404), str(st3))
        # 收尾：先把还在跑的 mock 停掉，否则临时目录被它占着删不掉
        if run_id:
            post("/api/stop", {"run_id": run_id})
        time.sleep(2.0)
        srv.shutdown()
        srv.server_close()

    ok = sum(1 for r in RESULTS if r[0])
    for passed, name, detail in RESULTS:
        print(("PASS  " if passed else "FAIL  ") + name + (f"       {detail}" if detail else ""))
    print(f"\n{ok}/{len(RESULTS)} passed")
    return 0 if ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
