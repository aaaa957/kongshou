"""Self-checks for the harness mechanics. Run: python tests/smoke.py"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kongshou import shell as shellmod
from kongshou.prompt import build_system_prompt
from kongshou.providers import build_tool_schema
from kongshou.transcript import Transcript

SHELL = shellmod.resolve_shell("auto")
OK, FAIL = "PASS", "FAIL"
results: list[tuple[str, str, str]] = []


def check(name: str, fn):
    try:
        detail = fn() or ""
        results.append((OK, name, detail))
    except AssertionError as exc:
        results.append((FAIL, name, str(exc)))
    except Exception as exc:  # noqa: BLE001
        results.append((FAIL, name, f"{type(exc).__name__}: {exc}"))


def test_timeout_kills():
    cmd = "Start-Sleep -Seconds 30" if SHELL == "pwsh" else "sleep 30"
    t0 = time.monotonic()
    r = shellmod.run(cmd, ".", SHELL, timeout_s=1)
    elapsed = time.monotonic() - t0
    assert r.timed_out, "command should be reported as timed out"
    assert r.exit_code is None, "timed-out command must not report an exit code"
    assert "[timeout]" in r.output, "timeout must be explained to the model"
    assert elapsed < 15, f"kill took {elapsed:.1f}s"
    return f"killed in {elapsed:.1f}s"


def test_exit_code_and_output():
    cmd = 'Write-Output "hello"; exit 7' if SHELL == "pwsh" else "echo hello; exit 7"
    r = shellmod.run(cmd, ".", SHELL, timeout_s=20)
    assert r.exit_code == 7, f"expected 7, got {r.exit_code}"
    assert "hello" in r.output, "stdout must be captured"
    return "exit code + stdout captured"


def test_output_truncation():
    cmd = '1..5000 | ForEach-Object { "x" * 20 }' if SHELL == "pwsh" else 'for i in $(seq 1 5000); do echo xxxxxxxxxxxxxxxxxxxx; done'
    r = shellmod.run(cmd, ".", SHELL, timeout_s=60, max_output_chars=2000)
    assert r.truncated_chars > 0, "expected truncation"
    assert len(r.output) < 4000, "truncated output should stay near the cap"
    assert "omitted by the host runner" in r.output
    return f"{r.truncated_chars} chars dropped"


def test_prompt_is_small():
    p = build_system_prompt("bash", "/s/transcript.json", 86400, 120, "image")
    words = len(p.split())
    assert 150 <= words <= 260, f"prompt is {words} words; the paper's is ~200"
    for banned in ("first,", "you must", "step 1", "workflow", "always"):
        assert banned not in p.lower(), f"prompt leaks a prescription: {banned!r}"
    return f"{words} words, no workflow rules"


def test_single_tool():
    tools = [build_tool_schema("bash", 120, 86400)]
    assert len(tools) == 1
    props = tools[0]["parameters"]["properties"]
    assert set(props) == {"command", "timeout_s"}, props
    return "exactly one tool, two parameters"


def test_transcript_edit_adopted(tmp: Path):
    t = Transcript(tmp / "t.json", "mock")
    t.seed("sys", "task")
    t.append_assistant({"role": "assistant", "content": "hi"})
    t.write()
    data = json.loads((tmp / "t.json").read_text(encoding="utf-8"))
    data["messages"][2]["content"] = "hi (edited by the model)"
    (tmp / "t.json").write_text(json.dumps(data), encoding="utf-8")
    adopted, err = t.adopt()
    assert adopted and err is None, f"edit should be adopted, got {err}"
    assert t.messages[2]["content"].endswith("(edited by the model)")
    return "model's version wins"


def test_bad_edit_reverted(tmp: Path):
    t = Transcript(tmp / "t2.json", "mock")
    t.seed("sys", "task")
    before = len(t.messages)
    (tmp / "t2.json").write_text("{not json", encoding="utf-8")
    adopted, err = t.adopt()
    assert not adopted and err, "malformed edit must be rejected"
    assert len(t.messages) == before, "transcript must be reverted"
    assert json.loads((tmp / "t2.json").read_text(encoding="utf-8"))["messages"], "file must be restored"
    return "reverted with error feedback"


def test_edit_can_remove_messages(tmp: Path):
    t = Transcript(tmp / "t3.json", "mock")
    t.seed("sys", "task")
    t.append_assistant({"role": "assistant", "content": "a" * 1000})
    t.write()
    (tmp / "t3.json").write_text(json.dumps({"messages": [{"role": "user", "content": "only me"}]}), encoding="utf-8")
    adopted, err = t.adopt()
    assert adopted and err is None, err
    assert len(t.messages) == 1 and t.messages[0]["content"] == "only me"
    return "pruning to one message works"


def test_no_console_window():
    """每条命令都不能在桌面上弹控制台窗口（否则会闪窗、抢前台焦点）。"""
    if not sys.platform.startswith("win"):
        return "skipped (not windows)"
    assert shellmod._win_flags() & shellmod.CREATE_NO_WINDOW, "CREATE_NO_WINDOW missing from creation flags"

    import ctypes
    import subprocess
    import threading
    from ctypes import wintypes

    # 抓住 shell.run 真正启动的那个 pid，再看它有没有窗口。
    recorded: dict = {}
    real_popen = subprocess.Popen

    class Spy(real_popen):  # type: ignore[misc, valid-type]
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            recorded["pid"] = self.pid

    shellmod.subprocess.Popen = Spy
    try:
        worker = threading.Thread(target=lambda: shellmod.run("Start-Sleep -Seconds 4", ".", SHELL, 30), daemon=True)
        worker.start()
        time.sleep(1.5)
    finally:
        shellmod.subprocess.Popen = real_popen
    assert recorded.get("pid"), "shell child was never started"

    pid = recorded["pid"]
    hits: list[str] = []
    user32 = ctypes.windll.user32
    proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def visit(hwnd, _):
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid and user32.IsWindowVisible(hwnd):
            cls = ctypes.create_unicode_buffer(128)
            user32.GetClassNameW(hwnd, cls, 128)
            hits.append(cls.value)
        return True

    user32.EnumWindows(proc(visit), 0)
    worker.join(timeout=30)
    assert not hits, f"visible window(s) on the shell child pid {pid}: {hits}"
    return f"shell pid {pid}, 0 visible windows"


def main() -> int:
    tmp = Path(__file__).parent / "_tmp"
    tmp.mkdir(exist_ok=True)
    check("timeout kills the process tree", test_timeout_kills)
    check("exit code and stdout", test_exit_code_and_output)
    check("host-side output cap", test_output_truncation)
    check("prompt stays minimal", test_prompt_is_small)
    check("single tool schema", test_single_tool)
    check("model edit is adopted", lambda: test_transcript_edit_adopted(tmp))
    check("malformed edit reverted", lambda: test_bad_edit_reverted(tmp))
    check("model may delete history", lambda: test_edit_can_remove_messages(tmp))
    check("no console window pops up", test_no_console_window)

    width = max(len(n) for _, n, _ in results)
    for status, name, detail in results:
        print(f"{status}  {name:<{width}}  {detail}")
    failed = sum(1 for s, _, _ in results if s == FAIL)
    print(f"\n{len(results) - failed}/{len(results)} passed (shell={SHELL})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
