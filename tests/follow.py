"""追问：在同一条会话里接着说，而不是每次开新会话。

Run: python tests/follow.py
"""

from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kongshou.web import Handler

RESULTS: list[tuple[bool, str, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    RESULTS.append((bool(cond), name, detail))


def post_status(base: str, path: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8", errors="replace"))


def get_json(base: str, path: str) -> dict:
    with urllib.request.urlopen(base + path, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_done(base: str, run_id: str, limit: float = 90.0) -> dict:
    """poll 到 done，顺带把事件收全。"""
    deadline = time.time() + limit
    events: list[dict] = []
    nxt = 0
    while time.time() < deadline:
        j = get_json(base, f"/api/poll?run_id={run_id}&from={nxt}")
        events.extend(j.get("events") or [])
        nxt = j.get("next", nxt)
        if j.get("done"):
            return {"events": events, "done": True}
        time.sleep(0.15)
    return {"events": events, "done": False}


def main() -> int:
    tmp = Path(__file__).parent / "_tmp_follow"
    tmp.mkdir(exist_ok=True)
    Handler.workdir = tmp

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    cfg = {"provider": "mock", "model": "mock-model", "workdir": str(tmp / "workspace"),
           "confirm_risky": True, "budget": "0"}

    # 1) 第一条任务：开一条新会话
    code, j = post_status(base, "/api/run", {**cfg, "task": "第一问：列一下目录"})
    sid = j.get("run_id", "")
    check("run starts a session", code == 200 and bool(sid), f"{code} {j}")
    first = wait_done(base, sid)
    check("first run finishes", first["done"], f"{len(first['events'])} events")

    report = json.loads((tmp / "sessions" / sid / "run_report.json").read_text(encoding="utf-8"))
    turns1 = int(report.get("turns") or 0)
    check("first report has no follow-ups", report.get("follow_ups") == 0, str(report.get("follow_ups")))
    check("first report keeps the first task", report.get("task") == "第一问：列一下目录", str(report.get("task")))

    # 2) 追问：同一个 session_id，追加一条用户消息再跑
    code, j2 = post_status(base, "/api/follow", {**cfg, "session_id": sid, "task": "第二问：刚才跑了几条命令"})
    check("follow accepted", code == 200 and j2.get("run_id") == sid, f"{code} {j2}")
    check("follow returns prior event count", int(j2.get("events") or 0) > 0, str(j2.get("events")))

    second = wait_done(base, sid)
    check("follow run finishes", second["done"], f"{len(second['events'])} events")

    report2 = json.loads((tmp / "sessions" / sid / "run_report.json").read_text(encoding="utf-8"))
    check("follow-ups counted", report2.get("follow_ups") == 1, str(report2.get("follow_ups")))
    check("history title stays the first task", report2.get("task") == "第一问：列一下目录", str(report2.get("task")))
    check("last message recorded", report2.get("last_message") == "第二问：刚才跑了几条命令",
          str(report2.get("last_message")))
    check("turns continue numbering", int(report2.get("turns") or 0) > turns1,
          f"{turns1} -> {report2.get('turns')}")

    # 3) 记忆接得上：transcript 里留着第一问、且追加了第二问
    tpath = tmp / "sessions" / sid / "transcript.json"
    data = json.loads(tpath.read_text(encoding="utf-8"))
    msgs = data["messages"]
    users = [m for m in msgs if m.get("role") == "user" and isinstance(m.get("content"), str)]
    check("first question still in memory", any("第一问" in m["content"] for m in users), f"{len(users)} user msgs")
    check("follow-up appended to memory", any("第二问" in m["content"] for m in users), f"{len(users)} user msgs")
    check("memory did not restart", len(msgs) > 8, f"{len(msgs)} messages")

    # 4) 每次跑都会留一条 run_start，回放时能看见自己问过什么
    starts = [e for e in second["events"] if e.get("type") == "run_start"]
    tasks = [e.get("task") for e in starts]
    check("both questions replayed in order", tasks[:2] == ["第一问：列一下目录", "第二问：刚才跑了几条命令"], str(tasks))

    # 5) 会话还在跑的时候插话：从"拒绝"改成"排进收件箱"
    code, j3 = post_status(base, "/api/run", {**cfg, "task": "慢活：等三秒"})
    sid2 = j3.get("run_id", "")
    code2, j4 = post_status(base, "/api/follow", {**cfg, "session_id": sid2, "task": "插一句"})
    check("following a running session is queued instead of refused",
          code2 == 200 and j4.get("queued") is True, f"{code2} {j4}")
    wait_done(base, sid2)

    httpd.shutdown()
    width = max(len(n) for _, n, _ in RESULTS)
    for status, name, detail in RESULTS:
        print(f"{'PASS' if status else 'FAIL'}  {name:<{width}}  {detail}")
    failed = sum(1 for ok, _, _ in RESULTS if not ok)
    print(f"\n{len(RESULTS) - failed}/{len(RESULTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
