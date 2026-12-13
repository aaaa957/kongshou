"""双击启动：一个独立窗口 + 后台服务。没有控制台窗口。

默认走独立窗口（WebView2）；窗口打不开时自动退回浏览器 + 托盘图标。

环境变量：
  KONGSHOU_HOME        数据目录（默认 exe 同级，不可写则 %LOCALAPPDATA%\\Kongshou）
  KONGSHOU_PORT        端口（默认 8765，被占用会自动往后找）
  KONGSHOU_SHELL       browser = 强制用浏览器打开，不建窗口
  KONGSHOU_NO_TRAY     1 = 只跑服务、不建任何界面（测试 / 无人值守）
  KONGSHOU_NO_BROWSER  1 = 退回浏览器模式时不自动打开浏览器
"""

from __future__ import annotations

import os
import sys
import threading
import urllib.request
import webbrowser
from pathlib import Path

APP_NAME = "空手 Kongshou"


def bundled(name: str) -> Path:
    """Path to a file shipped with the exe (or next to this script in source mode)."""
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
    return base / name


def app_home() -> Path:
    """Where sessions and the default workspace live."""
    override = os.environ.get("KONGSHOU_HOME")
    if override:
        p = Path(override).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        return p

    base = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
    try:
        probe = base / ".kongshou-write-test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return base
    except Exception:
        fallback = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "Kongshou"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def already_running(port: int) -> tuple[str, str] | None:
    """If a Kongshou instance already owns this port, return (url, its version)."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/meta", timeout=1.5) as r:
            if r.status == 200:
                import json

                try:
                    version = str(json.loads(r.read().decode("utf-8")).get("version") or "?")
                except Exception:  # noqa: BLE001
                    version = "?"
                return f"http://127.0.0.1:{port}/", version
    except Exception:
        pass
    return None


def notify(text: str, title: str = APP_NAME) -> None:
    """Message box, so a windowed build never fails silently."""
    try:
        import ctypes

        ctypes.windll.user32.MessageBoxW(0, text, title, 0x40)
    except Exception:
        print(text)


def run_tray(url: str, home: Path, stop) -> None:
    """Fallback shell: keep the app in the notification area, UI in the browser."""
    import pystray
    from PIL import Image

    def open_ui(icon, item):
        webbrowser.open(url)

    def copy_url(icon, item):
        try:
            import subprocess

            subprocess.run(["clip"], input=url, text=True, check=False)
        except Exception:
            pass

    def open_data(icon, item):
        try:
            os.startfile(home)  # type: ignore[attr-defined]
        except Exception:
            pass

    def quit_app(icon, item):
        try:
            stop()
        finally:
            icon.stop()

    menu = pystray.Menu(
        pystray.MenuItem("打开界面", open_ui, default=True),
        pystray.MenuItem("复制访问地址", copy_url),
        pystray.MenuItem("打开数据目录", open_data),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("退出", quit_app),
    )

    try:
        image = Image.open(bundled("kongshou.ico"))
    except Exception:
        image = Image.new("RGB", (64, 64), (15, 18, 22))

    icon = pystray.Icon("kongshou", image, f"{APP_NAME} · {url}", menu)
    icon.run()


def main() -> int:
    if sys.version_info < (3, 9):
        notify("需要 Python 3.9 或更高版本。")
        return 1

    # 带参数启动 = 命令行模式（子代理、--web、--audit 等），不进 GUI、不占端口。
    # 双击启动时 argv 为空，才走下面的窗口流程。
    if len(sys.argv) > 1:
        from kongshou.__main__ import main as cli_main

        return cli_main(sys.argv[1:])

    home = app_home()
    (home / "workspace").mkdir(parents=True, exist_ok=True)
    (home / "sessions").mkdir(parents=True, exist_ok=True)

    port = int(os.environ.get("KONGSHOU_PORT", "8765"))
    shell = os.environ.get("KONGSHOU_SHELL", "").strip().lower()
    headless = os.environ.get("KONGSHOU_NO_TRAY") == "1"
    quiet_browser = os.environ.get("KONGSHOU_NO_BROWSER") == "1"

    # One instance only.
    existing = already_running(port)
    if existing:
        url, running_version = existing
        if headless:
            return 0
        from kongshou import __version__

        if running_version not in ("?", __version__):
            # 最常见的一种"我明明更新了却没生效"：旧版本还开着，新的被单实例逻辑挡回去。
            notify(
                f"已经有一个旧版本的空手在运行：v{running_version}\n"
                f"你现在打开的是 v{__version__}，它不会接管那个窗口。\n\n"
                "请先在任务栏找到空手的窗口关掉（或在托盘里点「退出」），再重新打开本程序。"
            )
            return 0
        if shell == "browser":
            if not quiet_browser:
                webbrowser.open(url)
        else:
            notify(f"空手已经在运行了。\n\n去任务栏找它的窗口，或者访问：{url}")
        return 0

    from kongshou.web import build_server

    try:
        httpd, url = build_server(home, port)
    except Exception as exc:  # noqa: BLE001
        notify(f"启动失败：{exc}")
        return 1

    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    # Headless mode (tests / unattended): server only.
    if headless:
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        httpd.shutdown()
        return 0

    # Preferred shell: a real window, no browser involved.
    if shell != "browser":
        try:
            from kongshou.desktop import run_window

            run_window(url, home, icon=bundled("kongshou.ico"))
            httpd.shutdown()
            return 0
        except Exception as exc:  # noqa: BLE001
            notify(
                f"未能打开独立窗口：{exc}\n\n"
                f"已退回浏览器模式（界面：{url}）。\n"
                f"源码运行时可以 pip install pywebview 补上这个能力。"
            )

    # Fallback shell: browser + tray icon.
    if not quiet_browser:
        webbrowser.open(url)
    try:
        run_tray(url, home, httpd.shutdown)
    except Exception as exc:  # noqa: BLE001
        notify(f"托盘启动失败：{exc}\n\n界面仍在运行：{url}")
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
