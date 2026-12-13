"""0.9.3 的四件事：贴图、改记忆、改/删说过的话、子代理。

Run: python tests/v10.py
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kongshou.web import Handler

ROOT = Path(__file__).resolve().parents[1]
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
RESULTS: list[tuple[bool, str, str]] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    RESULTS.append((bool(cond), name, detail))


def post_status(base: str, path: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(body)
        except json.JSONDecodeError:
            return exc.code, {"raw": body}


def get_json(base: str, path: str) -> dict:
    with urllib.request.urlopen(base + path, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def wait_done(base: str, run_id: str, limit: float = 90.0) -> list[dict]:
    deadline, events, nxt = time.time() + limit, [], 0
    while time.time() < deadline:
        j = get_json(base, f"/api/poll?run_id={run_id}&from={nxt}")
        events.extend(j.get("events") or [])
        nxt = j.get("next", nxt)
        if j.get("done"):
            return events
        time.sleep(0.15)
    return events


def main() -> int:
    tmp = Path(__file__).parent / "_tmp_v10"
    tmp.mkdir(exist_ok=True)
    Handler.workdir = tmp
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    cfg = {"provider": "mock", "model": "mock-model", "workdir": str(tmp / "ws"),
           "confirm_risky": True, "budget": "0"}

    # 1) 贴图上传：落到 uploads/，再作为 image part 进记忆
    code, up = post_status(base, "/api/upload", {"name": "shot.png",
                                                "data": "data:image/png;base64," + base64.b64encode(PNG).decode()})
    up_path = Path(up.get("path", ""))
    check("upload saves the file", code == 200 and up_path.exists(), f"{code} {up_path}")
    code, run = post_status(base, "/api/run", {**cfg, "task": "看一眼这张图", "images": [str(up_path)]})
    sid = run.get("run_id", "")
    wait_done(base, sid)
    tr = json.loads((tmp / "sessions" / sid / "transcript.json").read_text(encoding="utf-8"))
    first_user = next(m for m in tr["messages"] if m.get("role") == "user")
    parts = first_user.get("content")
    check("image becomes a native part",
          isinstance(parts, list) and any(p.get("type") == "image_url" for p in parts),
          str(type(parts)))

    # 2) 追问也带图
    code, j = post_status(base, "/api/follow", {**cfg, "session_id": sid, "task": "这张图里是什么颜色",
                                               "images": [str(up_path)]})
    wait_done(base, sid)
    tr = json.loads((tmp / "sessions" / sid / "transcript.json").read_text(encoding="utf-8"))
    users = [m for m in tr["messages"] if m.get("role") == "user"]
    check("follow-up can carry an image too", isinstance(users[-1].get("content"), list),
          f"{len(users)} user msgs")

    # 3) 记忆直接可改：合法就落盘，不合法拒绝
    good = json.loads((tmp / "sessions" / sid / "transcript.json").read_text(encoding="utf-8"))
    good["messages"].append({"role": "user", "content": "手写进来的一句话"})
    code, j = post_status(base, "/api/transcript/save",
                          {"session_id": sid, "text": json.dumps(good, ensure_ascii=False)})
    saved = json.loads((tmp / "sessions" / sid / "transcript.json").read_text(encoding="utf-8"))
    check("edited memory is saved", code == 200 and saved["messages"][-1]["content"] == "手写进来的一句话", str(j))
    code, j = post_status(base, "/api/transcript/save", {"session_id": sid, "text": '{"messages": [}'})
    check("broken memory is rejected", code == 400, f"{code} {j.get('error')}")

    # 4) 系统提示可改
    code, j = post_status(base, "/api/prompt/save", {"session_id": sid, "text": "You are a terse agent."})
    saved = json.loads((tmp / "sessions" / sid / "transcript.json").read_text(encoding="utf-8"))
    sys_msg = next(m for m in saved["messages"] if m.get("role") == "system")
    check("edited system prompt is saved", code == 200 and sys_msg["content"] == "You are a terse agent.", str(j))

    # 5) 改一句 → 从这儿重跑；旧的答复从记忆和事件里消失
    before = len(json.loads((tmp / "sessions" / sid / "transcript.json").read_text(
        encoding="utf-8"))["messages"])
    code, j = post_status(base, "/api/rewind", {**cfg, "session_id": sid, "user_index": 1,
                                               "text": "改过的第二问"})
    check("rewind accepted", code == 200 and j.get("rewound"), f"{code} {j}")
    wait_done(base, sid)
    tr = json.loads((tmp / "sessions" / sid / "transcript.json").read_text(encoding="utf-8"))
    tasks = [m["content"] for m in tr["messages"]
             if m.get("role") == "user" and isinstance(m.get("content"), str)]
    check("edited question replaced in memory", "改过的第二问" in tasks and "这张图里是什么颜色" not in tasks,
          str(tasks[:3]))
    check("memory got shorter after rewind", len(tr["messages"]) < before + 12, f"{len(tr['messages'])} msgs")
    report = json.loads((tmp / "sessions" / sid / "run_report.json").read_text(encoding="utf-8"))
    check("report keeps the first task", report.get("task") == "看一眼这张图", str(report.get("task")))

    evs = json.loads(urllib.request.urlopen(f"{base}/api/events?session_id={sid}", timeout=30).read())
    asks = [e.get("task") for e in evs if e.get("type") == "run_start"]
    check("old answer dropped from the timeline", "这张图里是什么颜色" not in asks, str(asks[:3]))

    # 6) 删一句 → 这句和之后都没了，也不再跑
    code, j = post_status(base, "/api/rewind", {**cfg, "session_id": sid, "user_index": 1})
    tr = json.loads((tmp / "sessions" / sid / "transcript.json").read_text(encoding="utf-8"))

    def task_texts(msgs: list[dict]) -> list[str]:
        out = []
        for m in msgs:
            if m.get("role") != "user":
                continue
            c = m.get("content")
            if isinstance(c, str):
                out.append(c)
            elif isinstance(c, list) and not any(p.get("type") == "tool_result" for p in c if isinstance(p, dict)):
                out.append("[带图的这句]")
        return out

    tasks = task_texts(tr["messages"])
    report = json.loads((tmp / "sessions" / sid / "run_report.json").read_text(encoding="utf-8"))
    check("delete drops the sentence and everything after", code == 200 and len(tasks) == 1, str(tasks))
    check("follow-up count goes back to zero", report.get("follow_ups") == 0, str(report.get("follow_ups")))

    # 7) 子代理：命令行只回最终答复，自己的会话放 .kongshou/subs
    sub_ws = tmp / "ws"
    proc = subprocess.run([sys.executable, "-m", "kongshou", "子任务：数一下目录", "--mock", "--answer-only",
                           "--cwd", str(sub_ws)], cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    subs = list((sub_ws / ".kongshou" / "subs").glob("*/transcript.json"))
    check("sub-agent prints only the answer",
          proc.returncode == 0 and "模拟运行结束" in proc.stdout and proc.stdout.count("\n") <= 3,
          f"rc={proc.returncode} lines={proc.stdout.count(chr(10))}")
    check("sub-agent keeps its own transcript", bool(subs), str(len(subs)))

    # 8) 提示里给了子代理的起法
    from kongshou.prompt import build_system_prompt

    prompt = build_system_prompt("pwsh", "t.json", 86400, 120, "image", agent_cfg=".kongshou/agent.json")
    check("prompt mentions sub-agents", "--answer-only" in prompt and ".kongshou/agent.json" in prompt,
          f"{len(prompt.split())} words")

    # 9) 各家图片格式不一样：Anthropic 用 image block，Responses 用 input_image
    from kongshou.providers import ResponsesProvider, user_content

    aimg = [{"media_type": "image/png", "b64": "AA"}]
    anth = user_content("anthropic", "看图", aimg)
    items, _ = ResponsesProvider._to_items(
        [{"role": "user", "content": user_content("responses", "看图", aimg)}])
    check("anthropic gets an image block", anth[1]["type"] == "image" and anth[1]["source"]["data"] == "AA", "")
    check("responses gets input_image", items[0]["content"][1]["type"] == "input_image",
          str(items[0]["content"][1]["type"]))

    httpd.shutdown()
    width = max(len(n) for _, n, _ in RESULTS)
    failed = 0
    for ok, name, detail in RESULTS:
        print(f"{'PASS' if ok else 'FAIL'}  {name:<{width}}  {detail}")
        failed += 0 if ok else 1
    print(f"\n{len(RESULTS) - failed}/{len(RESULTS)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
