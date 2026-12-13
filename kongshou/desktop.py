"""桌面窗口外壳：把本地界面放进自己的窗口，不经过浏览器。

用的是 WebView2（Win10/11 自带的内核，和 Edge 同源），所以页面渲染、长轮询、
localStorage 都和浏览器里完全一致，只是没有地址栏、没有标签页。
"""

from __future__ import annotations

import ctypes
import json
import os
import threading
import time
import urllib.request
from ctypes import wintypes
from pathlib import Path

DEFAULT_TITLE = "空手 Kongshou"


def _screen() -> tuple[int, int]:
    try:
        user32 = ctypes.windll.user32
        return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    except Exception:
        return 1440, 900


def _fit() -> tuple[int, int, int, int]:
    """Window size + centred position, never larger than the screen."""
    sw, sh = _screen()
    width = min(1440, int(sw * 0.86))
    height = min(940, int(sh * 0.86))
    return width, height, max(0, (sw - width) // 2), max(0, (sh - height) // 2)


def _active_runs(url: str) -> list:
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/meta", timeout=1.2) as r:
            return json.loads(r.read().decode("utf-8")).get("active") or []
    except Exception:
        return []


def _find_window(title: str) -> int:
    """Top-level visible window of this process carrying the given title."""
    user32 = ctypes.windll.user32
    owner = os.getpid()
    hits: list[int] = []
    proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def visit(hwnd, _):
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == owner and user32.IsWindowVisible(hwnd):
            buf = ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(hwnd, buf, 256)
            if buf.value == title:
                hits.append(hwnd)
        return True

    user32.EnumWindows(proc(visit), 0)
    return hits[0] if hits else 0


def _read_theme(home: str | Path) -> str:
    try:
        data = json.loads((Path(home) / "ui_theme.json").read_text(encoding="utf-8"))
        theme = str(data.get("theme") or "")
        return theme if theme in ("light", "dark") else "light"
    except Exception:  # noqa: BLE001
        return "light"


def _set_dark_title(hwnd: int, dark: bool) -> None:
    try:
        dwm = ctypes.windll.dwmapi
        value = ctypes.c_int(1 if dark else 0)
        for attr in (20, 19):  # DWMWA_USE_IMMERSIVE_DARK_MODE, legacy value
            dwm.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(value), ctypes.sizeof(value))
    except Exception:
        pass


def _polish(title: str, dark: bool = True) -> None:
    """Dark title bar once the window exists (a white strip on a dark app looks broken)."""
    hwnd = 0
    for _ in range(50):
        hwnd = _find_window(title)
        if hwnd:
            break
        time.sleep(0.1)
    if not hwnd:
        return
    _set_dark_title(hwnd, dark)


def _watch_theme(title: str, home: str | Path) -> None:
    """页面里切主题会写 ui_theme.json；标题栏跟着变，不用重启。"""
    last = _read_theme(home)
    while True:
        time.sleep(1.0)
        theme = _read_theme(home)
        if theme == last:
            continue
        last = theme
        hwnd = _find_window(title)
        if hwnd:
            _set_dark_title(hwnd, theme != "light")


def run_window(url: str, home: str | Path, title: str = DEFAULT_TITLE, icon: str | Path | None = None) -> None:
    """Block until the window is closed."""
    import webview

    light = _read_theme(home) == "light"
    width, height, x, y = _fit()
    window = webview.create_window(
        title,
        url,
        width=width,
        height=height,
        x=x,
        y=y,
        min_size=(960, 640),
        background_color="#f6f7f9" if light else "#0a0c0f",
        text_select=True,
    )

    def on_closing():
        if _active_runs(url):
            return window.create_confirmation_dialog(
                "任务还在跑",
                "现在退出会中断正在运行的任务。确定退出吗？",
            )
        return True

    window.events.closing += on_closing

    def after_start():
        _polish(title, dark=not light)
        threading.Thread(target=_watch_theme, args=(title, home), daemon=True).start()

    webview.start(
        after_start,
        gui="edgechromium",
        debug=False,
        private_mode=False,          # 让界面设置（模型、预算、目录）能记住
        storage_path=str(Path(home) / "webview"),
        icon=str(icon) if icon else None,
    )
