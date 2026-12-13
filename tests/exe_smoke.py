"""Verify the packaged exe: it starts, serves the UI, and runs a task.

Run after building:  python tests/exe_smoke.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "dist" / "Kongshou.exe"
HOME = Path(__file__).parent / "_tmp_exe"
PORT = 8801
BASE = f"http://127.0.0.1:{PORT}"


def get(path: str):
    with urllib.request.urlopen(BASE + path, timeout=20) as r:
        return r.status, r.read().decode("utf-8")


def wait_ready(timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            status, body = get("/api/meta")
            if status == 200:
                return json.loads(body)
        except Exception:
            time.sleep(0.4)
    raise TimeoutError("server did not come up")


def main() -> int:
    if not EXE.exists():
        print(f"missing {EXE}; build it first")
        return 1

    HOME.mkdir(exist_ok=True)
    env = dict(os.environ, KONGSHOU_HOME=str(HOME), KONGSHOU_NO_BROWSER="1", KONGSHOU_NO_TRAY="1", KONGSHOU_PORT=str(PORT))
    # 模拟用户双击启动：PATH 里没有 pwsh（这台机器就没装 PowerShell 7），
    # 必须自己退到系统自带的 Windows PowerShell 5.1，而不是 WinError 2。
    env["PATH"] = r"C:\Windows\System32;C:\Windows"
    proc = subprocess.Popen([str(EXE)], env=env, cwd=str(ROOT),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    failures = []
    checks = 0

    def check(name, cond, detail=""):
        nonlocal checks
        checks += 1
        print(("PASS  " if cond else "FAIL  ") + name + (f"  {detail}" if detail else ""))
        if not cond:
            failures.append(name)

    try:
        meta = wait_ready()
        check("exe starts and answers", meta.get("version") is not None, f"v{meta.get('version')}")
        check("data dir honoured", Path(meta["workdir"]) == HOME.resolve(), meta["workdir"])

        status, html = get("/")
        check("bundled UI is served", status == 200 and "KONGSHOU" in html, f"{len(html)} bytes")
        check("bundled UI is the new one",
              'id="budgetInf"' in html and "hist-acts" in html and "details.seg" in html)

        req = urllib.request.Request(BASE + "/api/run",
                                     data=json.dumps({"task": "packaged smoke", "provider": "mock",
                                                      "workdir": str(HOME / "workspace")}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=20) as r:
            run_id = json.loads(r.read().decode())["run_id"]

        events, seen, deadline = [], 0, time.time() + 90
        while time.time() < deadline:
            status, body = get(f"/api/poll?run_id={run_id}&from={seen}")
            data = json.loads(body)
            events += data["events"]
            seen = data["next"]
            if data["done"]:
                break
            time.sleep(0.1)

        kinds = [e["type"] for e in events]
        start = next((e for e in events if e["type"] == "run_start"), {})
        exe_used = (start.get("shell_exe") or "").lower()
        check("shell falls back when pwsh is absent",
              exe_used.endswith("powershell.exe"), exe_used)
        check("task runs inside the exe", "done" in kinds, f"{len(events)} events")
        check("tool executed", kinds.count("tool_result") == 3)
        report = next((e["report"] for e in events if e["type"] == "done"), {})
        check("report written", report.get("turns") == 4, f"${report.get('cost_usd')}")
        check("no shell crash in the report", not any(e["type"] == "error" for e in events),
              str([e for e in events if e["type"] == "error"][:1]))

        sessions = json.loads(get("/api/sessions")[1])["sessions"]
        check("sessions persisted under KONGSHOU_HOME", any(s["session_id"] == run_id for s in sessions))
    finally:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 打包版当子代理用：带参数启动不该开窗口，答复写进 --answer-file
    sub_cwd = Path(__file__).parent / "_tmp_exe_sub"
    sub_cwd.mkdir(exist_ok=True)
    answer = sub_cwd / "answer.txt"
    if answer.exists():
        answer.unlink()
    env2 = dict(env, KONGSHOU_MOCK_DELAY="0")
    code = subprocess.run([str(EXE), "--answer-only", "--mock", "--cwd", str(sub_cwd),
                           "--answer-file", str(answer), "子代理被试一次"],
                          env=env2, cwd=str(ROOT), timeout=120).returncode
    text = answer.read_text(encoding="utf-8") if answer.exists() else ""
    check("exe works as a sub-agent", code == 0 and len(text) > 10, f"exit={code} {len(text)} chars")
    check("sub-agent answer keeps its chinese", "模拟" in text, text[:30])
    check("sub-agent keeps its own transcript",
          any(p.is_file() for p in (sub_cwd / ".kongshou" / "subs").rglob("transcript.json")))

    print(f"\n{checks - len(failures)}/{checks} checks passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
