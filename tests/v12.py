"""0.9.12：子代理就算被模型写歪了路径，也得挂回父会话、界面上看得见。

用户实测：主代理汇报"三个子代理都跑完了"，左侧却一条都没有。
原因是模型没照提示走，把 --session-dir 写成了 workspace\\subs\\sub1。

Run: python tests/v12.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kongshou.web import guess_parent, list_sessions, session_dir_of

RESULTS: list[tuple[bool, str, str]] = []
ROOT = Path(__file__).resolve().parents[1]


def check(name: str, cond: bool, detail: str = "") -> None:
    RESULTS.append((bool(cond), name, detail))


def write(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def run_sub(parent: Path, wrong_dir: Path, task: str, cfg_file: Path) -> subprocess.CompletedProcess:
    """真跑一次 --answer-only，带着父会话的环境变量。"""
    env = dict(os.environ, KONGSHOU_PARENT=str(parent), PYTHONIOENCODING="utf-8")
    return subprocess.run(
        [sys.executable, "-m", "kongshou", "--answer-only", "--config", str(cfg_file),
         "--session-dir", str(wrong_dir), "--cwd", str(ROOT), task],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120,
    )


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="ks-v12-") as td:
        tmp = Path(td)
        sessions = tmp / "sessions"
        # 父会话的时间戳必须取"现在"：guess_parent 只认 1 小时内，
        # 写死一个固定日期会让这条用例隔一小时就自己挂掉。
        parent = sessions / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-v12t")
        parent.mkdir(parents=True, exist_ok=True)
        write(parent / "run_report.json",
              {"session_id": parent.name, "task": "你能开启子代理吗，开几个我看看", "status": "done"})

        cfg = tmp / "agent.json"
        write(cfg, {"provider": "mock", "model": "mock-model", "session_dir": str(tmp / "x"),
                    "max_turns": 1, "confirm_risky": False})

        # 1) 模型把 --session-dir 写到 workspace\subs\sub1 —— 实际必须落到 <父>/subs/sub1
        wrong = tmp / "workspace" / "subs" / "sub1"
        proc = run_sub(parent, wrong, "只回答两个字：好的", cfg)
        landed = parent / "subs" / "sub1"
        check("sub-agent ignores bogus --session-dir and lands under the parent",
              landed.is_dir() and not wrong.is_dir(),
              f"rc={proc.returncode} out={proc.stdout.strip()[:40]} landed={landed.is_dir()}")

        # 2) 名字里的非法字符会被清掉，不会造出奇怪目录
        proc = run_sub(parent, tmp / "workspace" / "subs" / "<sub1>", "只回答两个字：好的", cfg)
        kids = sorted(p.name for p in (parent / "subs").iterdir()) if (parent / "subs").is_dir() else []
        check("angle-bracket placeholder does not become a directory name",
              all("<" not in k and ">" not in k for k in kids), str(kids))

        # 3) 历史里能看见，并且折在父会话下面
        rows = list_sessions(tmp)
        sub_row = next((s for s in rows if s.get("session_id") == "sub1"), {})
        check("sub-agent shows up in history", sub_row.get("sub") is True, str(sub_row)[:100])
        check("sub-agent is grouped under its parent", sub_row.get("parent") == parent.name)

        # 4) 历史脏数据：0.9.11 之前模型自己落在 workspace\subs\sub2，没有 parent 记录
        legacy = tmp / "workspace" / "subs" / "sub2"
        write(legacy / "run_report.json", {"task": "旧落点的子代理", "status": "done", "turns": 1})
        write(legacy / "transcript.json", {"messages": [{"role": "user", "content": "旧落点的子代理"}]})
        os.utime(legacy, (parent.stat().st_mtime + 6, parent.stat().st_mtime + 6))
        rows = list_sessions(tmp)
        legacy_row = next((s for s in rows if s.get("session_id") == "sub2"), {})
        check("orphan sub-agent in workspace/subs is listed", legacy_row.get("sub") is True, str(legacy_row)[:100])
        check("its parent is inferred from the time window", legacy_row.get("parent") == parent.name,
              str(legacy_row.get("parent")))
        check("session_dir_of finds the orphan dir", session_dir_of(tmp, "sub2") == legacy)

        # 5) 任务文本里带半角双引号：Windows 命令行会被拆成几段，不能因此退出
        sys.path.insert(0, str(ROOT))
        from kongshou.__main__ import main as ks_main
        q_cfg = tmp / "q.json"
        write(q_cfg, {"provider": "mock", "model": "mock-model", "max_turns": 2})
        qdir = tmp / "qdir"
        qdir.mkdir(parents=True, exist_ok=True)
        rc = ks_main(["--answer-only", "--config", str(q_cfg),
                      "--session-dir", str(qdir / "subs" / "q1"),
                      "--cwd", str(qdir), "--answer-file", str(qdir / "q1.txt"),
                      "在当前目录创建 a.txt，内容为", "Hello", "，然后读回来"])
        qrep = qdir / "subs" / "q1" / "run_report.json"
        task_seen = json.loads(qrep.read_text(encoding="utf-8")).get("task", "") if qrep.exists() else ""
        check("quotes torn into several argv pieces still start the sub-agent",
              qrep.exists() and "Hello" in task_seen, f"rc={rc} task={task_seen[:60]}")

        # 6) 连任务都没拿到时，也要写一份能读的答复，别让父代理死等
        empty_out = tmp / "empty.txt"
        rc = ks_main(["--answer-only", "--config", str(q_cfg),
                      "--cwd", str(qdir), "--answer-file", str(empty_out)])
        check("early failure still writes an answer file",
              empty_out.exists() and "子代理" in empty_out.read_text(encoding="utf-8"),
              f"rc={rc} text={empty_out.read_text(encoding='utf-8')[:50] if empty_out.exists() else '(none)'}")

        # 7) 删父会话，把落在 workspace 里的子代理一并清掉
        from kongshou.web import Handler  # noqa: F401  (确保模块可用)
        import urllib.request
        from http.server import ThreadingHTTPServer

        handler_cls = Handler
        handler_cls.workdir = tmp
        srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        port = srv.server_address[1]
        import threading
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/session/delete",
                data=json.dumps({"session_id": parent.name}).encode(),
                headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req, timeout=30) as r:
                status = r.status
            srv.shutdown()
        except Exception as exc:  # noqa: BLE001
            srv.shutdown()
            print("delete request failed:", exc)
            status = 0
        check("deleting the parent removes it", status == 200 and not parent.exists(), f"http={status}")
        check("deleting the parent also clears orphan sub-agents in workspace",
              not legacy.exists(), f"legacy exists={legacy.exists()}")

    ok = sum(1 for r in RESULTS if r[0])
    for passed, name, detail in RESULTS:
        print(("PASS  " if passed else "FAIL  ") + name + (f"       {detail}" if detail else ""))
    print(f"\n{ok}/{len(RESULTS)} passed")
    return 0 if ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
