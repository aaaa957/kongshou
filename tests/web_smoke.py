"""End-to-end test of the web UI backend: run a task, stream events, reload it.

Run: python tests/web_smoke.py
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


def get(base: str, path: str) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(base + path, timeout=30) as r:
            return r.status, r.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def post(base: str, path: str, payload: dict) -> dict:
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def post_status(base: str, path: str, payload: dict) -> tuple[int, dict]:
    """Like post(), but returns the status code instead of raising on 4xx."""
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8", errors="replace"))


def main() -> int:
    tmp = Path(__file__).parent / "_tmp_web"
    tmp.mkdir(exist_ok=True)
    Handler.workdir = tmp

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    try:
        status, html = get(base, "/")
        check("ui page served", status == 200 and "KONGSHOU" in html, f"{len(html)} bytes")
        check("ui wires meter, spark and json panel",
              all(k in html for k in ("m-cost", "spark", "chart", "记忆文件", "系统提示")))
        check("ui is localized", "PROVIDER" not in html and "system prompt" not in html)

        status, meta = get(base, "/api/meta")
        check("meta endpoint", status == 200 and json.loads(meta)["workdir"] == str(tmp))

        run = post(base, "/api/run", {"task": "web smoke test", "provider": "mock",
                                      "workdir": str(tmp / "work"), "budget": 1})
        run_id = run["run_id"]
        check("run accepted", bool(run_id), run_id)

        events, seen, deadline = [], 0, time.time() + 90
        while time.time() < deadline:
            status, body = get(base, f"/api/poll?run_id={run_id}&from={seen}")
            data = json.loads(body)
            events += data["events"]
            seen = data["next"]
            if data["done"]:
                break
            time.sleep(0.05)

        kinds = [e["type"] for e in events]
        check("stream terminated", "done" in kinds, f"{len(events)} events")
        check("assistant turns streamed", kinds.count("assistant") >= 3, f"{kinds.count('assistant')} turns")
        check("tool calls and results pair up", kinds.count("tool_call") == kinds.count("tool_result") == 3)
        check("tool output captured",
              any(e["type"] == "tool_result" and e["exit_code"] == 0 and e["output"].strip() for e in events))
        check("transcript edit surfaced", any(e["type"] == "transcript_edit" and e["ok"] for e in events))
        check("meter emitted per turn", kinds.count("meter") == 3)

        report = next(e["report"] for e in events if e["type"] == "done")
        check("report written", report["turns"] == 4 and report["cost_usd"] > 0,
              f"{report['turns']} turns, ${report['cost_usd']}")

        status, body = get(base, "/api/sessions")
        check("history lists the run", any(s["session_id"] == run_id for s in json.loads(body)["sessions"]))

        status, body = get(base, f"/api/events?session_id={run_id}")
        check("event log replayable", len(json.loads(body)) >= len(events) - 1)

        status, body = get(base, f"/api/transcript?session_id={run_id}")
        msgs = json.loads(body)["messages"]
        check("transcript retrievable", msgs[0]["role"] == "system" and any(m["role"] == "tool" for m in msgs))
        check("model pruning persisted", "[pruned by model" in body)

        status, body = get(base, "/api/transcript?session_id=../../etc/passwd")
        check("path traversal blocked", status == 400, f"http {status}")

        status, body = get(base, f"/api/report?session_id={run_id}")
        check("report endpoint", status == 200 and json.loads(body)["status"] == "done")

        # --- 不限预算：budget=0 时，花了钱也不该停 ---
        run2 = post(base, "/api/run", {"task": "unlimited budget", "provider": "mock",
                                       "workdir": str(tmp / "work"), "budget": 0})
        rid2 = run2["run_id"]
        ev2, seen2, deadline = [], 0, time.time() + 90
        while time.time() < deadline:
            status, body = get(base, f"/api/poll?run_id={rid2}&from={seen2}")
            data = json.loads(body)
            ev2 += data["events"]
            seen2 = data["next"]
            if data["done"]:
                break
            time.sleep(0.05)
        rep2 = next((e["report"] for e in ev2 if e["type"] == "done"), {})
        check("budget=0 means unlimited",
              rep2.get("status") == "done" and rep2.get("cost_usd", 0) > 0,
              f"{rep2.get('status')}, ${rep2.get('cost_usd')}")

        # --- 历史删除 ---
        status, _ = post_status(base, "/api/session/delete", {"session_id": rid2})
        check("history delete works", status == 200 and not (tmp / "sessions" / rid2).exists(), f"http {status}")
        status, _ = post_status(base, "/api/session/delete", {"session_id": rid2})
        check("deleting twice -> 404", status == 404, f"http {status}")
        status, _ = post_status(base, "/api/session/delete", {"session_id": "../escape"})
        check("delete rejects traversal", status == 400, f"http {status}")
        status, body = get(base, "/api/sessions")
        check("history drops the deleted run",
              not any(s["session_id"] == rid2 for s in json.loads(body)["sessions"]))
        check("ui has an unlimited-budget switch", 'id="budgetInf"' in html and "不限" in html)
        check("ui has per-item history delete", 'hist-acts' in html and 'session/delete' in html)
        check("ui exposes thinking controls",
              'id="thinking"' in html and 'id="reasoning_effort"' in html and 'id="extra_body"' in html)
        check("ui clears everything on new task",
              "function resetView()" in html and 'id="newBtn"' in html and "clearFeed()" in html)
        check("ui has a light/dark switch",
              'id="themeBtn"' in html and ':root.light' in html and '/api/theme' in html)
        check("ui can stop mid-command, confirm risky commands, stream and switch runs",
              all(k in html for k in ('id="stopBtn"', "addConfirm", 'id="live"', "refreshRuns", "resumeSession")))
        # 点历史卡片不等于"停任务"：正在跑的会话要接回实时，而不是切成静态回放
        # （0.9.11 起卡片要带上 parent，否则同名的子代理会串到别人家的会话）
        check("history click goes through openRun",
              "b.onclick=()=>openRun(s.session_id, s.parent||" in html and "async function openRun" in html)
        check("replay keeps live for a running session",
              'const runningNow = activeRuns.some(r=>r.run_id===id);' in html
              and "if(runningNow) setRunning(true); else setRunning(false);" in html)
        check("running session is re-attached automatically",
              "pump(runId, seen[runId]||0)" in html and "seen[id]=from" in html)
        check("stop is not undone by auto re-attach", "noAuto.add(runId)" in html)
        check("ui shows the version it is running",
              'id="ver"' in html and '"version": __version__' in open(
                  str(Path(__file__).resolve().parents[1] / "kongshou" / "web.py"), encoding="utf-8").read())
        check("ui says so when a run continues without being followed",
              'id="lostBar"' in html and "还在后台跑" in html and 'id="lostBtn"' in html)
        check("failed follow does not loop forever",
              "failed=true; noAuto.add(id)" in html and "if(!failed) noAuto.delete(id)" in html)
        check("stopping hides the lost bar right away",
              "stopped.add(runId)" in html and "stopped.has(runId)" in html
              and "syncLost();" in html)
        check("turn limit can be switched to unlimited",
              'id="turnsInf"' in html and "function syncTurns()" in html
              and 'body.max_turns="0"' in html)

        # --- 目录选择框：用假实现，测试里不弹真窗口 ---
        import kongshou.web as webmod

        real_pick = webmod.pick_folder
        try:
            webmod.pick_folder = lambda title="", initial=None: str(tmp / "picked")
            status, body = post_status(base, "/api/pick-folder", {"initial": ""})
            check("folder picker returns a path",
                  status == 200 and body.get("path") == str(tmp / "picked"), f"http {status}")

            webmod.pick_folder = lambda title="", initial=None: None
            status, body = post_status(base, "/api/pick-folder", {"initial": ""})
            check("folder picker cancel is not an error",
                  status == 200 and body.get("path") is None, f"http {status}")

            def boom(title="", initial=None):
                raise RuntimeError("no shell dialog")

            webmod.pick_folder = boom
            status, body = post_status(base, "/api/pick-folder", {"initial": ""})
            check("folder picker failure is reported",
                  status == 500 and "选择框" in body.get("error", ""), f"http {status}")
        finally:
            webmod.pick_folder = real_pick
        check("ui has a folder picker button", 'id="pickDir"' in html)

        # --- 主题：默认深色，可切浅色，落在数据目录里给桌面壳读 ---
        status, body = get(base, "/api/theme")
        check("theme defaults to light", status == 200 and json.loads(body)["theme"] == "light")
        status, _ = post_status(base, "/api/theme", {"theme": "dark"})
        status2, body = get(base, "/api/theme")
        check("theme can switch to dark",
              status == 200 and json.loads(body)["theme"] == "dark", f"http {status}/{status2}")
        status, _ = post_status(base, "/api/theme", {"theme": "neon"})
        check("bad theme rejected", status == 400, f"http {status}")
        status, _ = post_status(base, "/api/theme", {"theme": "light"})
    finally:
        httpd.shutdown()

    for ok, name, detail in RESULTS:
        print(("PASS  " if ok else "FAIL  ") + name + (f"  {detail}" if detail else ""))
    failed = sum(1 for ok, _, _ in RESULTS if not ok)
    print(f"\n{len(RESULTS) - failed}/{len(RESULTS)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
