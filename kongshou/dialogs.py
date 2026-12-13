"""原生目录选择框（Windows，纯 ctypes，不依赖 tkinter）。

为什么不用 tkinter：为了让 exe 保持在 20MB 左右，不把 tcl/tk 打进去。
为什么放在服务端：浏览器和 WebView2 都拿不到「用户选了哪个目录」的绝对路径
（`<input webkitdirectory>` 只给文件列表，Chromium 故意不给路径）。

SHBrowseForFolderW 是 shell 的老接口，但加上 BIF_NEWDIALOGSTYLE 就是可缩放、
带「新建文件夹」的现代外观，够用，而且没有任何额外依赖。
"""

from __future__ import annotations

import os

BIF_RETURNONLYFSDIRS = 0x0001
BIF_EDITBOX = 0x0010
BIF_NEWDIALOGSTYLE = 0x0040
BFFM_INITIALIZED = 1
BFFM_SETSELECTIONW = 0x0467          # WM_USER + 103


def supported() -> bool:
    return os.name == "nt"


def _resolve(initial: str | None) -> str | None:
    """把界面里那个值变成选择框能定位的绝对路径；不存在的就当没给。"""
    if not initial:
        return None
    try:
        from pathlib import Path

        p = Path(initial).expanduser()
        if not p.is_absolute():
            p = Path.cwd() / p
        p = p.resolve()
        return str(p) if p.is_dir() else None
    except Exception:  # noqa: BLE001
        return None


def pick_folder(title: str = "选择工作目录", initial: str | None = None) -> str | None:
    """弹出一个模态目录选择框。返回绝对路径；用户取消返回 None。"""
    if os.name != "nt":
        raise RuntimeError("目录选择框目前只在 Windows 上实现")

    import ctypes
    from ctypes import wintypes

    shell32 = ctypes.WinDLL("shell32", use_last_error=True)
    ole32 = ctypes.WinDLL("ole32")
    user32 = ctypes.WinDLL("user32", use_last_error=True)

    class BROWSEINFOW(ctypes.Structure):
        _fields_ = [
            ("hwndOwner", wintypes.HWND),
            ("pidlRoot", ctypes.c_void_p),
            ("pszDisplayName", wintypes.LPWSTR),
            ("lpszTitle", wintypes.LPCWSTR),
            ("ulFlags", wintypes.UINT),
            ("lpfn", ctypes.c_void_p),
            ("lParam", wintypes.LPARAM),
            ("iImage", ctypes.c_int),
        ]

    shell32.SHBrowseForFolderW.restype = ctypes.c_void_p
    shell32.SHBrowseForFolderW.argtypes = [ctypes.POINTER(BROWSEINFOW)]
    shell32.SHGetPathFromIDListW.restype = wintypes.BOOL
    shell32.SHGetPathFromIDListW.argtypes = [ctypes.c_void_p, wintypes.LPWSTR]
    # SendMessageW 在 user32 里，不在 shell32
    user32.SendMessageW.restype = wintypes.LPARAM
    user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
    start = _resolve(initial)
    start_buf = ctypes.create_unicode_buffer(start) if start else None
    start_ptr = ctypes.cast(start_buf, ctypes.c_void_p).value if start_buf is not None else 0

    CB = ctypes.WINFUNCTYPE(ctypes.c_int, wintypes.HWND, wintypes.UINT,
                            wintypes.LPARAM, wintypes.LPARAM)

    @CB
    def _on_event(hwnd, msg, lp, data):  # noqa: ANN001
        if msg == BFFM_INITIALIZED and data:
            # 1 = 把 data（字符串指针）当作初始选中项
            user32.SendMessageW(hwnd, BFFM_SETSELECTIONW, 1, data)
        return 0

    name_buf = ctypes.create_unicode_buffer(260)
    bi = BROWSEINFOW()
    bi.hwndOwner = user32.GetForegroundWindow()      # 让对话框压在应用窗口上面
    bi.pidlRoot = None
    bi.pszDisplayName = ctypes.cast(name_buf, wintypes.LPWSTR)
    bi.lpszTitle = title
    bi.ulFlags = BIF_RETURNONLYFSDIRS | BIF_NEWDIALOGSTYLE | BIF_EDITBOX
    bi.lpfn = ctypes.cast(_on_event, ctypes.c_void_p)
    bi.lParam = start_ptr
    bi.iImage = 0

    hr = ole32.CoInitialize(None)                    # shell 对话框要 COM
    try:
        pidl = shell32.SHBrowseForFolderW(ctypes.byref(bi))
        if not pidl:
            return None
        try:
            out = ctypes.create_unicode_buffer(1024)
            if not shell32.SHGetPathFromIDListW(ctypes.c_void_p(pidl), out):
                return None
            return out.value
        finally:
            ole32.CoTaskMemFree(ctypes.c_void_p(pidl))
    finally:
        if hr in (0, 1):                             # S_OK / S_FALSE：由本次调用初始化
            ole32.CoUninitialize()
