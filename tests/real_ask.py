"""真模型验证：0.9.18 的 blocked 收紧后，正常收尾不再挂标记、真该问时还敢问。

Run: python tests/_real_ask.py
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kongshou.config import Config
from kongshou.loop import Harness, Inbox

BASE = Path(__file__).resolve().parents[1]
CFG = BASE / "workspace" / ".kongshou" / "agent.json"


def run_one(name: str, task: str) -> None:
    root = BASE / "tests" / f"_real_{name}"
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    (root / "a.txt").write_text("a", encoding="utf-8")
    (root / "b.md").write_text("b", encoding="utf-8")

    cfg = Config.load(CFG)
    cfg.session_dir = str(root / "sessions")
    cfg.max_turns = 12
    ev: list[dict] = []
    h = Harness(cfg, task, root, on_event=ev.append,
                auto_continue=False, inbox=Inbox(), interactive=True)
    h.wait_timeout_s = 3          # 真举手也别真等 30 分钟
    rc = h.run()
    last = h.transcript.messages[-1]["content"] or ""
    marks = [t for t in ("[GOAL: done]", "[GOAL: blocked]") if t in last]
    reps = sorted((root / "sessions").glob("*/run_report.json"))
    status = json.loads(reps[-1].read_text(encoding="utf-8"))["status"] if reps else "?"
    print(f"\n=== {name}: rc={rc} status={status} waiting={h.waiting} turns={len(h.turns)} marks={marks}")
    print("...tail:", last[-260:].replace("\n", " ⏎ "))
    for e in ev:
        if e["type"] in ("waiting", "wait_timeout", "auto_continue", "stalled"):
            print("  event:", e["type"], {k: v for k, v in e.items() if k not in ("type", "question")},
                  (e.get("question") or "")[:60])


run_one("plan", "列一下当前目录里的文件，然后给我三种不同的整理方案，简单说明各自适合什么情况。")
run_one("ask", "我想给这个目录建一个 README。有两个方案：A 一页纸极简，B 分章节详细。动手之前必须先让我选，不许自己替我决定，我选完你再写。")
run_one("finish", "在这个目录里新建 hello.txt，写一行“你好”，然后告诉我文件名和大小，做完就结束。")
