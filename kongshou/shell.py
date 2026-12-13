from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ShellResult:
    output: str
    exit_code: int | None
    timed_out: bool
    duration_s: float
    truncated_chars: int = 0
    stopped: bool = False


def resolve_shell(kind: str) -> str:
    if kind == "bash":
        return "bash"
    if kind == "pwsh":
        return "pwsh"
    return "pwsh" if sys.platform.startswith("win") else "bash"


def resolve_exe(shell: str) -> str:
    """找到真正要执行的那个程序，别指望 PATH 上一定有 pwsh。

    Windows 上很多人没装 PowerShell 7，系统自带的 5.1 一定在
    %SystemRoot%\\System32\\WindowsPowerShell\\v1.0\\powershell.exe。
    找不到 pwsh 就退到它，而不是抛 WinError 2 把整轮跑挂掉。
    """
    if shell == "bash":
        return shutil.which("bash") or "bash"
    if sys.platform.startswith("win"):
        for name in ("pwsh", "powershell"):
            found = shutil.which(name)
            if found:
                return found
        fallback = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
        return str(fallback)
    return shutil.which("bash") or "bash"


def tool_name(shell: str) -> str:
    return "bash" if shell == "bash" else "pwsh"


def describe(kind: str | None = None) -> dict:
    """这台机器上实际会用哪个 shell。界面左下角显示它，省得用户猜。"""
    kind = resolve_shell(kind or "auto")
    exe = resolve_exe(kind)
    low = exe.lower()
    if low.endswith("pwsh.exe"):
        label = "PowerShell 7"
    elif low.endswith("powershell.exe"):
        label = "Windows PowerShell 5.1"
    elif kind == "bash":
        label = "bash"
    else:
        label = os.path.basename(exe)
    return {"kind": kind, "exe": exe, "label": label, "exists": Path(exe).exists()}


CREATE_NO_WINDOW = 0x08000000


def _win_flags() -> int:
    """新进程组 + 不分配控制台。

    exe 是 GUI 程序（--windowed），本身没有控制台；子进程如果再申请控制台，
    Windows 就会给每条命令弹一个黑窗，还会把前台焦点抢走——看起来就是
    "运行一次闪一个窗口，别的窗口点不动"。CREATE_NO_WINDOW 直接不给它控制台。
    """
    return (getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | CREATE_NO_WINDOW)


def _argv(shell: str, command: str) -> list[str]:
    if shell == "bash":
        return [resolve_exe("bash"), "-lc", command]
    # 两件事一起做：
    # 1) 强制 UTF-8，非 ASCII 输出才过得去管道；
    # 2) 把 Get-Content / Set-Content 的默认编码也钉成 UTF-8。
    #    第 2 点是为 Windows PowerShell 5.1 准备的：它默认按 ANSI(GBK) 读写文本，
    #    于是 `Get-Content x.txt -Raw` 读一个 UTF-8 文件会读成"鎶�鑻..."那种乱码。
    #    设成默认参数后，模型不写 -Encoding 也是对的。
    prefix = (
        "[Console]::OutputEncoding=[Text.Encoding]::UTF8; "
        "$OutputEncoding=[Text.Encoding]::UTF8; "
        "$PSDefaultParameterValues['Get-Content:Encoding']='utf8'; "
        "$PSDefaultParameterValues['Set-Content:Encoding']='utf8'; "
        "$PSDefaultParameterValues['Add-Content:Encoding']='utf8'; "
        "$PSDefaultParameterValues['Out-File:Encoding']='utf8'; "
    )
    return [resolve_exe("pwsh"), "-NoProfile", "-NonInteractive", "-Command", prefix + command]


def run(
    command: str,
    cwd: str | Path,
    shell: str,
    timeout_s: int,
    max_output_chars: int = 0,
    stop_event: threading.Event | None = None,
    extra_env: dict | None = None,
) -> ShellResult:
    started = time.monotonic()
    kwargs: dict = {}
    if shell == "bash":
        kwargs["start_new_session"] = True
    else:
        kwargs["creationflags"] = _win_flags()

    argv = _argv(shell, command)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", NO_COLOR="1")
    if extra_env:
        # 给子进程的提示：这条命令是从哪条会话里发出去的（子代理靠它把会话挂回父会话）
        env.update({k: str(v) for k, v in extra_env.items() if v is not None})
    try:
        proc = subprocess.Popen(
            argv,
            cwd=str(cwd),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            **kwargs,
        )
    except FileNotFoundError:
        # 要么 shell 不在，要么工作目录不在。把话说清楚，别让整轮直接炸掉。
        return ShellResult(
            output=(
                f"[harness] 无法启动 {argv[0]}：文件或目录不存在。\n"
                f"  工作目录：{cwd}\n"
                "  可能是工作目录已被删除/改名，或这台机器上没有可用的 shell。"
            ),
            exit_code=127,
            timed_out=False,
            duration_s=time.monotonic() - started,
        )
    timed_out = False
    stopped = False

    # communicate() 会一直阻塞到进程退出，那样「停止」就插不进去——它只能等到
    # 下一条命令才生效，而用户点停止时正在跑的可能是一条 24 小时上限的长命令。
    # 所以把读输出丢到后台线程，主线程每 0.1 秒看一眼：停了就杀，超时也杀。
    box: dict = {}

    def _collect() -> None:
        try:
            box["raw"], _ = proc.communicate()
        except Exception as exc:  # noqa: BLE001  (killed mid-read on purpose)
            box["err"] = exc

    reader = threading.Thread(target=_collect, daemon=True)
    reader.start()

    deadline = started + timeout_s
    while reader.is_alive():
        if stop_event is not None and stop_event.is_set():
            stopped = True
            _kill_tree(proc)
            break
        if time.monotonic() > deadline:
            timed_out = True
            _kill_tree(proc)
            break
        time.sleep(0.1)
    reader.join(timeout=10)
    raw = box.get("raw") or b""
    duration = time.monotonic() - started

    text = (raw or b"").decode("utf-8", errors="replace")
    truncated = 0
    if max_output_chars and len(text) > max_output_chars:
        keep_head = int(max_output_chars * 0.8)
        keep_tail = max_output_chars - keep_head
        truncated = len(text) - max_output_chars
        text = (
            text[:keep_head]
            + f"\n... [{truncated} chars omitted by the host runner] ...\n"
            + text[-keep_tail:]
        )
    if timed_out:
        text = text.rstrip() + (
            f"\n[timeout] command exceeded timeout_s={timeout_s}s and was killed; "
            "no exit code is available."
        )
    if stopped:
        text = text.rstrip() + (
            f"\n[stopped] the user pressed stop after {duration:.1f}s; "
            "the command and its child processes were killed."
        )
    return ShellResult(
        output=text,
        exit_code=None if (timed_out or stopped) else proc.returncode,
        timed_out=timed_out,
        duration_s=duration,
        truncated_chars=truncated,
        stopped=stopped,
    )


def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        if sys.platform.startswith("win"):
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=15,
                creationflags=CREATE_NO_WINDOW,
            )
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
