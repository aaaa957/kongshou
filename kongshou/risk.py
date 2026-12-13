"""危险命令识别。

不是沙箱：沙箱要在系统层面隔离文件、网络、权限，这个工具做不到，也不该假装能做到。
这里做的是一件更窄、但真的有用的事——**把不可逆的破坏性命令拦下来，先问一句**。

命中就弹确认；用户点"跳过"，模型收到的是"用户拒绝执行"，而不是命令真的跑了。
规则刻意写得保守：宁可漏一点，也不要每两条命令就弹一次，那样用户会闭着眼睛点允许。
"""

from __future__ import annotations

import re

# (正则, 说明)。全部按小写匹配，所以不用管大小写。
RULES: list[tuple[str, str]] = [
    # ---- 递归删根 / 删主目录 ----
    (r"\brm\s+(-[a-z]*\s+)*-[a-z]*[rf][a-z]*\s+(-[a-z]*\s+)*(/|/\*|~|\$home)(\s|;|$)",
     "递归删除根目录或用户主目录"),
    (r"\brm\s+-[a-z]*[rf][a-z]*\s+/(etc|usr|var|home|bin|opt|boot)(\s|/|$)",
     "递归删除系统目录"),
    (r"\b(del|erase)\s+/[fsq]\b[^\n]*\s[a-z]:\\?\s*(\*|$)",
     "强制递归删除整个盘"),
    (r"\b(rd|rmdir)\s+/s\s+/q\s+[a-z]:\\?\s*(\*|$)",
     "递归删除整个盘"),
    (r"remove-item\s+[^\n|;]*-recurse[^\n|;]*\s(c:\\\s*$|c:\\\\?\s*$|c:\\windows|c:\\users\\?\s*$|\$env:userprofile\s*$|~\s*$)",
     "递归删除系统目录或用户主目录"),

    # ---- 分区 / 引导 / 系统配置 ----
    (r"\bformat(\.com)?\s+[a-z]:", "格式化磁盘"),
    (r"\bdiskpart\b", "磁盘分区操作"),
    (r"\bbcdedit\b", "修改启动引导配置"),
    (r"\bcipher\s+/w", "擦除磁盘空闲空间"),
    (r"\breg\s+delete\s+hklm", "删除本地机器注册表项"),
    (r"\bvssadmin\s+delete\b", "删除卷影副本（备份）"),
    (r"\bwbadmin\s+delete\b", "删除备份"),

    # ---- 关机 / 重启 / 杀关键进程 ----
    (r"\bshutdown\b[^\n]*(/s|/r|/p|-s|-r)", "关机或重启"),
    (r"\b(stop-computer|restart-computer)\b", "关机或重启"),
    (r"taskkill[^\n]*/im\s+(explorer|winlogon|csrss|lsass)\.exe", "结束关键系统进程"),

    # ---- 权限 / 账户 ----
    (r"\bset-executionpolicy\b", "修改脚本执行策略"),
    (r"\bnet\s+user\s+\S+\s+\S+\s+/add\b", "新建系统账户"),
    (r"\bnet\s+localgroup\s+administrators\s+\S+\s+/add\b", "把账户加进管理员组"),
    (r"\btakeown\b[^\n]*/f\s+[a-z]:\\(windows|program files)", "夺取系统目录所有权"),
    (r"\bicacls\s+[a-z]:\\(windows|program files)", "修改系统目录权限"),

    # ---- 从网络直接执行代码 ----
    (r"(curl|wget|invoke-webrequest|iwr)\b[^\n|]*\|\s*(bash|sh|zsh|iex|invoke-expression)",
     "从网络下载内容直接执行"),
    (r"invoke-expression\s*\(?\s*(new-object\s+net\.webclient|iwr|invoke-webrequest|curl|wget)",
     "从网络下载内容直接执行"),
]


def check(command: str) -> str | None:
    """命中就返回一句人话说明，否则 None。"""
    if not command or not command.strip():
        return None
    low = command.lower()
    for pattern, reason in RULES:
        try:
            if re.search(pattern, low, re.MULTILINE):
                return reason
        except re.error:      # 规则写错不该拖垮整轮
            continue
    return None
