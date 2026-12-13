from __future__ import annotations

import json
import re
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from . import risk
from . import shell as shellmod
from .config import Config
from .prompt import build_system_prompt
from .providers import ProviderError, ToolCall, make_provider, user_content
from .transcript import Transcript

Event = dict
Emitter = Callable[[Event], None]
# confirm({...}) -> True 允许执行 / False 跳过。没有回调（命令行、无人值守）就默认允许。
Confirmer = Callable[[dict], bool]


class Stopped(Exception):
    """用户点了停止：正在跑的命令已经被杀掉了，这一轮不该再往下走。"""


class Inbox:
    """运行中的收件箱：用户在它跑着的时候插的话，排队等这一轮结束再交出去。

    插话不打断正在跑的命令（那是「停止」的事），只是下一轮请求带上它。
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._items: list[str] = []
        self._ev = threading.Event()

    def push(self, text: str) -> None:
        text = (text or "").strip()
        if not text:
            return
        with self._lock:
            self._items.append(text)
        self._ev.set()

    def count(self) -> int:
        with self._lock:
            return len(self._items)

    def take(self) -> list[str]:
        with self._lock:
            items, self._items = self._items, []
            if not items:
                self._ev.clear()
            return items

    def wait(self, timeout_s: float, stop_event: threading.Event | None = None) -> str | None:
        """等一条消息；等不到（或到点、或用户按了停止）就返回 None。"""
        deadline = time.monotonic() + max(1.0, timeout_s)
        while True:
            with self._lock:
                if self._items:
                    return self._items.pop(0)
                self._ev.clear()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            if stop_event is not None and stop_event.is_set():
                return None
            # 分小段等，好让停止按钮和超时都能及时生效
            self._ev.wait(min(0.5, remaining))


GOAL_RULE = (
    "——这是目标。目标彻底达成之前，这个会话会一直给你下一轮，不会停下来等你回复。\n"
    "判断标准是工作目录里真的有东西、能验证，不是「我觉得写完了」。\n"
    "彻底达成后，最后一行写 [GOAL: done] 结束目标。\n"
    "只有你彻底停住、必须有人的回答才能往下走（缺密钥、缺文件、只有人能做的取舍）才写 [GOAL: blocked]，"
    "让它单独占最后一行；别拿它当提前收工的出口，也别在正常收尾时顺手挂一个。"
)

NO_PROGRESS_NUDGE = (
    "你上一条只做了汇报、没有调用工具，也没有写 [GOAL: done]。"
    "如果目标还没完成，就接着动手；真做完了才写 [GOAL: done] 收尾。"
)

# 没勾「自动继续」时只附这一句：举手是独立能力，不该被目标模式绑住。
# 措辞刻意"只认一种情况 + 明确排除常见的顺手附注"，因为模型会把它当礼貌收尾：
# 实测有模型在把图都发完之后，末尾补一句"[GOAL: blocked]——如果你想让我改渲染逻辑…"，
# 于是整条任务停在等待里，其实它早干完了。
ASK_RULE = (
    "只有一种情况写 [GOAL: blocked]：你彻底停住了，没有任何一步能自己往下做，"
    "必须有人的回答才能继续（缺密钥、缺文件、只有人能做的取舍）。"
    "写的时候让它单独占最后一行，别在后面接着写话。"
    "「如果你想让我做别的，告诉我」不是这种情况——那属于正常收尾，不带标记。"
    "写错会让这条任务停在原地等人，最长半小时。"
)

_GOAL_RE = re.compile(r"\[GOAL:\s*(done|blocked)\s*\]", re.IGNORECASE)
# blocked 必须独占一行：句尾顺手挂一个不算，否则模型会把"需要的话告诉我"都挂上
_BLOCKED_LINE_RE = re.compile(r"^[ \t]*\[GOAL:\s*blocked\][ \t]*$", re.IGNORECASE | re.MULTILINE)


def goal_mark(text: str) -> str | None:
    """认 [GOAL: done|blocked]。

    done 全文搜（写在正文里也算完成，宽容无害）；
    blocked 只认"独占一行"——它是"我停住了"的信号，不能当句尾附注用。
    """
    body = text or ""
    if _BLOCKED_LINE_RE.search(body):
        return "blocked"
    for hit in _GOAL_RE.findall(body):
        if hit.lower() == "done":
            return "done"
    return None


def strip_goal_mark(text: str) -> str:
    return _GOAL_RE.sub("", text or "").strip()


@dataclass
class TurnRecord:
    turn: int
    action: str                     # "tool" | "final"
    commands: list[str] = field(default_factory=list)
    exit_codes: list[int | None] = field(default_factory=list)
    duration_s: list[float] = field(default_factory=list)
    context_tokens: int = 0
    cost_usd: float = 0.0
    transcript_edited: bool = False
    stopped: bool = False


class Harness:
    def __init__(
        self,
        cfg: Config,
        task: str,
        workdir: str | Path,
        on_event: Emitter | None = None,
        stop_event: threading.Event | None = None,
        session_id: str | None = None,
        resume_from: str | Path | None = None,
        confirm: Confirmer | None = None,
        follow_up: str | None = None,
        images: list[dict] | None = None,
        auto_continue: bool = False,
        goal: str | None = None,
        inbox: Inbox | None = None,
        interactive: bool = False,
    ):
        self.cfg = cfg
        self.task = task
        self.workdir = Path(workdir).resolve()
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.on_event: Emitter = on_event or (lambda e: None)
        self.stop_event = stop_event or threading.Event()
        self.confirm = confirm
        self.resumed = bool(resume_from)
        # 追问：在同一条会话的记忆末尾追一条用户消息，接着跑，不重开一局
        self.follow_up = (follow_up or "").strip() or None
        self.images = images or []
        self.first_task = task
        self.follow_ups = 0
        # 目标模式：模型自己判"完成没有"，宿主只负责"没说完就再给一轮"。
        self.auto_continue = bool(auto_continue)
        self.goal = (goal or task or "").strip()
        self.inbox = inbox or Inbox()
        self.auto_rounds = 0          # 宿主替用户说了几次"继续"
        self.waiting = False          # 此刻在等用户回话
        self.no_progress = 0          # 连续几轮：没调工具、也没写标记
        self.wait_timeout_s = 1800    # 等用户最多半小时，别让进程挂着
        # 有没有人能回答它：只有界面背后有收件箱（能在运行中插话）才算。
        # 子代理、命令行直跑都没有——它们写 blocked 只会干等半小时，父代理跟着卡死。
        self.interactive = bool(interactive)
        self.title = None      # 用户自己起的名字，跟着报告走，别被追问冲掉
        self.reasoning_echo_missing = False   # 这份记忆没有思维链，DeepSeek 思考模式会拒收

        if resume_from:
            self.transcript_path = Path(resume_from).resolve()
            self.session_dir = self.transcript_path.parent
            self.session_id = session_id or self.session_dir.name
        else:
            stamp = session_id or datetime.now().strftime("%Y%m%d-%H%M%S")
            self.session_id = stamp
            self.session_dir = Path(cfg.session_dir or self.workdir / "sessions" / stamp)
            self.session_dir.mkdir(parents=True, exist_ok=True)
            self.transcript_path = self.session_dir / "transcript.json"

        self.shell = shellmod.resolve_shell(cfg.shell)
        self.tool = shellmod.tool_name(self.shell)

        # 续跑时接着上次的轮次往下数，免得同一条会话里出现两个「第 1 轮」
        self.turn_offset = 0
        if resume_from:
            try:
                prev = json.loads((self.session_dir / "run_report.json").read_text(encoding="utf-8"))
                self.turn_offset = max(0, int(prev.get("turns") or 0))
                # 历史列表永远显示最早那个任务名，追问不会把标题顶掉
                self.first_task = prev.get("task") or task
                self.follow_ups = int(prev.get("follow_ups") or 0) + (1 if self.follow_up else 0)
                self.title = prev.get("title") or None
                self.reasoning_echo_missing = bool(prev.get("reasoning_echo_missing"))
            except Exception:  # noqa: BLE001
                self.turn_offset = 0

        self.tools = [self._tool_schema()]
        self.provider = make_provider(cfg, self.shell, str(self.transcript_path))

        # 子代理：源码跑用 `python -m kongshou`；打包成 exe 后就用 exe 自己，
        # 而且没有控制台，只能把答复写进文件，回来读那个文件。
        # 会话目录固定挂到本会话的 subs/ 下面——这样界面的历史栏能把子代理列出来，
        # 点进去就能看它每一轮做了什么，不必只等它把结论汇总回来。
        agent_cfg = str(self.workdir / ".kongshou" / "agent.json")
        subs = str(Path(self.session_dir).resolve() / "subs")
        frozen = bool(getattr(sys, "frozen", False))
        if frozen:
            exe = str(Path(sys.executable).resolve())
            sub_cmd = (f'Start-Process -Wait -FilePath "{exe}" -ArgumentList '
                       f'\'--answer-only\',\'--config\',\'"{agent_cfg}"\','
                       f'\'--session-dir\',\'"{subs}\\<sub1>"\','
                       f'\'--cwd\',\'"<dir>"\','
                       f'\'--answer-file\',\'"<answer.txt>"\',\'"<subtask>"\' ; Get-Content "<answer.txt>"')
        else:
            sub_cmd = (f'python -m kongshou --answer-only --config "{agent_cfg}" '
                       f'--session-dir "{subs}\\<sub1>" '
                       f'--cwd "<dir>" "<subtask>"')
        prompt = build_system_prompt(
            tool=self.tool,
            transcript_path=str(self.transcript_path),
            max_timeout=cfg.max_timeout_s,
            default_timeout=cfg.default_timeout_s,
            image_part=self.provider.native_image_part,
            agent_cfg=agent_cfg,
            sub_cmd=sub_cmd,
            sub_exe=frozen,
        )
        self.transcript = Transcript(self.transcript_path, cfg.provider)
        if resume_from:
            self.transcript.load()          # 接着上次那份记忆跑，不重新造
            if self.follow_up:
                # 追问就是往同一份记忆里加一条用户消息；模型看到的仍是完整上文。
                # 规则只在第一条消息里教过一次就够：每轮都重复会把"写标记"变成格式要求，
                # 模型真会为了守格式在正常收尾时挂一个 [GOAL: blocked]（0.9.17 实测）。
                text = self.follow_up
                if "[GOAL" not in json.dumps(self.transcript.messages, ensure_ascii=False):
                    text = self._with_goal_rule(text)      # 老会话里还没有规则，补一次
                self.transcript.append_user(user_content(cfg.provider, text, self.images))
                self.transcript.write()
        else:
            self.transcript.seed(prompt, user_content(cfg.provider, self._with_goal_rule(task), self.images))

        self.total_cost = 0.0
        self.total_input = 0
        self.total_cached = 0
        self.total_output = 0
        self.turns: list[TurnRecord] = []
        self.started = time.monotonic()

        # 流式：模型正在写的内容放这里，前端用 /api/live 每 300ms 取一次。
        # 不塞进事件流——一轮几千个 token 会把 events.jsonl 撑成垃圾。
        self.live_lock = threading.Lock()
        self.live = {"turn": 0, "phase": "idle", "text": "", "reasoning": "", "since": 0.0}

    # ------------------------------------------------------------------ #

    def _after_final(self, turn: int, text: str, record: TurnRecord) -> int | None:
        """模型这一轮没调工具。返回退出码；None 表示"还没完，继续下一轮"。

        目标模式下，"没调工具"不是终点，是分叉点：
          [GOAL: done]     → 交卷，结束
          [GOAL: blocked]  → 停下等你（超时就收工，别挂着）
          没写标记         → 按"没做完"处理：再给一轮；连续两次光说不做就停

        举手不受目标模式约束：没勾"自动继续"时写了 [GOAL: blocked] 一样进等待，
        回答之后接着跑一轮，跑完就按老规矩收尾（没调工具即结束）。
        """
        mark = goal_mark(text)
        clean = strip_goal_mark(text)
        self._live_set_phase("idle")
        self.turns.append(record)
        self.transcript.write()

        if mark == "blocked" and self.interactive:
            question = self._question_of(text)
            self.waiting = True
            self._emit(type="waiting", turn=turn, question=question,
                       timeout_s=self.wait_timeout_s, auto_rounds=self.auto_rounds)
            reply = self.inbox.wait(self.wait_timeout_s, self.stop_event)
            self.waiting = False
            if self.stop_event.is_set():
                self._emit(type="stopped", turn=turn)
                self._finish("stopped")
                return 4
            if reply is None:
                self._emit(type="wait_timeout", turn=turn, question=question)
                self._emit(type="final", turn=turn, text=clean, goal=False, status="wait_timeout")
                self._finish("wait_timeout")
                return 3
            self.transcript.append_user(reply)
            self.transcript.write()
            self._emit(type="user_message", turn=turn, text=reply)
            self.no_progress = 0
            return None

        if not self.auto_continue:
            self._log("")
            self._log(clean or "[harness] (empty final reply)")
            self._emit(type="final", turn=turn, text=clean)
            self._finish("done")
            return 0

        if mark == "done":
            self._log("")
            self._log(clean or "[harness] (empty final reply)")
            self._emit(type="final", turn=turn, text=clean, goal=True)
            self._finish("done")
            return 0

        # 没写标记：按"没做完"处理
        self.no_progress += 1
        if self.no_progress >= 2:
            self._log("[harness] 连续两轮只汇报不动手，停。")
            self._emit(type="stalled", turn=turn, rounds=self.no_progress)
            self._emit(type="final", turn=turn, text=clean, goal=False, status="stalled")
            self._finish("stalled")
            return 3

        # 预算仍然是硬边界：续跑也得先看钱包
        if self.cfg.max_cost_usd and self.cfg.max_cost_usd > 0 and self.total_cost > self.cfg.max_cost_usd:
            self._emit(type="budget_exhausted", cost_usd=self.total_cost, budget=self.cfg.max_cost_usd)
            self._emit(type="final", turn=turn, text=clean, goal=False)
            self._finish("budget")
            return 3

        self.auto_rounds += 1
        self._emit(type="auto_continue", turn=turn, rounds=self.auto_rounds)
        self.transcript.append_user(NO_PROGRESS_NUDGE)
        self.transcript.write()
        self._log(f"[turn {turn}] 自动继续（第 {self.auto_rounds} 次）：它只汇报、没动手")
        return None

    @staticmethod
    def _question_of(text: str) -> str:
        """把 [GOAL: blocked] 里那句"问题：..."拎出来，界面直接摆给用户。"""
        clean = strip_goal_mark(text).strip()
        for line in clean.splitlines():
            s = line.strip()
            if s.startswith("问题："):
                return s[3:].strip() or clean[:400]
        return clean[:400]

    def _with_goal_rule(self, text: str) -> str:
        """目标模式：规则写在任务消息本身里，不动系统提示。

        顺序很重要——先说目标、再说"不会停下来等你"，最后才给收尾标记的写法。
        否定式的话（"不用问我'要继续吗'"）故意不写：那等于提醒它还有这个选项。

        没勾自动继续时只附 ASK_RULE：能举手，但不会自己续跑。
        """
        if not self.interactive:
            # 没人能回答它，就别告诉它"举手"这条路，否则它会写 blocked 然后干等半小时
            return text
        if self.auto_continue:
            return f"{text}\n\n{GOAL_RULE}"
        return f"{text}\n\n{ASK_RULE}"

    def _drain_inbox(self, turn: int) -> None:
        """这一轮开始前，把用户插的话并进记忆。"""
        items = self.inbox.take()
        if not items:
            return
        for text in items:
            self.transcript.append_user(text)
            self._emit(type="user_message", turn=turn, text=text)
            self._log(f"[turn {turn}] 用户插话：{text[:120]}")
        self.transcript.write()
        self.no_progress = 0          # 有人说话，就不算"它自己空转"

    def _tool_schema(self) -> dict:
        from .providers import build_tool_schema

        return build_tool_schema(self.tool, self.cfg.default_timeout_s, self.cfg.max_timeout_s)

    def _price(self, usage) -> float:
        billable_input = max(usage.input_tokens - usage.cached_input_tokens - usage.cache_write_tokens, 0)
        return (
            billable_input * self.cfg.price_input
            + usage.cached_input_tokens * self.cfg.price_cache_read
            + usage.cache_write_tokens * self.cfg.price_cache_write
            + usage.output_tokens * self.cfg.price_output
        ) / 1_000_000

    def _footer(self, turn: int, context_tokens: int) -> str:
        elapsed = time.monotonic() - self.started
        return (
            f"[harness] turn {turn} | context {context_tokens} tokens | "
            f"total in {self.total_input} (cached {self.total_cached}) out {self.total_output} | "
            f"${self.total_cost:.4f} | {elapsed / 60:.1f} min elapsed"
        )

    def _log(self, msg: str) -> None:
        if self.cfg.verbose:
            print(msg, flush=True)

    def _emit(self, **event) -> None:
        try:
            self.on_event(event)
        except Exception:  # a broken UI must never break a run
            pass

    # ---------------- live (streaming) ----------------

    def snapshot_live(self) -> dict:
        with self.live_lock:
            return dict(self.live)

    def _live_begin(self, turn: int, phase: str) -> None:
        with self.live_lock:
            self.live = {"turn": turn, "phase": phase, "text": "", "reasoning": "",
                         "since": time.time()}

    def _live_set_phase(self, phase: str) -> None:
        with self.live_lock:
            self.live["phase"] = phase

    def _on_delta(self, kind: str, text: str) -> None:
        if not text:
            return
        with self.live_lock:
            key = "reasoning" if kind == "reasoning" else "text"
            self.live[key] = (self.live.get(key) or "") + text

    # ------------------------------------------------------------------ #

    def run(self) -> int:
        self._log(f"[harness] session {self.session_dir}")
        self._log(f"[harness] shell={self.shell} tool={self.tool} provider={self.cfg.provider} model={self.cfg.model}")
        self._emit(
            type="run_start",
            session_id=self.session_id,
            session_dir=str(self.session_dir),
            shell=self.shell,
            shell_exe=shellmod.resolve_exe(self.shell),
            shell_label=shellmod.describe(self.shell)["label"],
            tool=self.tool,
            provider=self.cfg.provider,
            model=self.cfg.model,
            task=self.task,
            resumed=self.resumed,
            follow_up=bool(self.follow_up),
        )

        if getattr(self.provider, "key_missing", False):
            self._emit(
                type="notice",
                message=(
                    "没读到密钥。这一格可以填 key 本身（sk-…），也可以填环境变量名；"
                    "填变量名的话，得先在系统里设过它，并重启一次应用。"
                ),
            )

        # 一份被停掉、或被模型自己改过的记忆，可能留着断掉的 tool_calls 配对：
        # 那东西发出去就是 400。开跑前先就地修好，并把修了什么说出来。
        fixes = self.transcript.repair()
        if fixes:
            self._emit(
                type="notice",
                message="记忆里有不合法的消息配对（接口会直接 400），已自动修好：" + "；".join(fixes),
            )

        # 旧版本没把 reasoning_content 存进记忆；DeepSeek 思考模式要求原样回传，
        # 这份历史永远补不回来，只能这次起按「不思考」跑（新会话才有）。
        if self.reasoning_echo_missing and self.cfg.thinking != "off":
            self.cfg.thinking = "off"
            self.cfg.reasoning_effort = None
            self._emit(
                type="notice",
                message=(
                    "这份会话的历史里没有保存思维链（旧版本记录）。DeepSeek 在思考模式下要求把上一轮的 "
                    "reasoning_content 原样回传，缺了就直接 400；这次起按「不思考」继续。"
                    "想保留思考，新开一个会话即可。"
                ),
            )

        # max_turns<=0 就是不限：只受预算、停止按钮和模型自己"不调工具"约束
        steps = 10 ** 9 if self.cfg.max_turns <= 0 else max(1, self.cfg.max_turns - self.turn_offset)
        for i in range(1, steps + 1):
            turn = i + self.turn_offset
            if self.stop_event.is_set():
                self._emit(type="stopped", turn=turn)
                self._finish("stopped")
                return 4

            # 0. 用户插的话：上一轮跑完、下一轮还没发出去，正好并进记忆
            self._drain_inbox(turn)

            # 1. dispatch
            self._live_begin(turn, "model")
            try:
                resp = self.provider.complete(self.transcript.to_request(), self.tools,
                                              on_delta=self._on_delta)
            except ProviderError as exc:
                self._live_set_phase("idle")
                if exc.status == 400 and "reasoning_content" in str(exc):
                    msg = str(exc)
                    if ("passed back" in msg or "must be" in msg) and self.cfg.thinking != "off":
                        # 这份历史缺思维链，思考模式救不回来：关掉思考重发，并记住
                        self.cfg.thinking = "off"
                        self.cfg.reasoning_effort = None
                        self.reasoning_echo_missing = True
                        self._emit(
                            type="notice",
                            message=(
                                "DeepSeek 拒收了这次请求：思考模式要求把上一轮的 reasoning_content "
                                "原样回传，而记忆里没有（旧版本没存，或模型改写时丢了）。"
                                "已关掉思考重发；这份会话之后的请求都按「不思考」跑，新开会话可恢复思考。"
                            ),
                        )
                        continue
                    if ("not allowed" in msg or "unexpected" in msg or "invalid" in msg) \
                            and not getattr(self.provider, "strip_reasoning", False):
                        # 反过来：有的兼容服务不接受输入里的思维链，剥掉重发
                        self.provider.strip_reasoning = True
                        self._emit(type="notice",
                                   message="这个接口不接受回传的思维链，已去掉 reasoning_content 后重发。")
                        continue
                if exc.status == 400 and self.transcript.edited():
                    self.transcript.restore_snapshot()
                    self.transcript.append_plain(
                        "user",
                        f"[harness] your edit to the transcript was rejected by the API; "
                        f"reverted to the previous version. Error: {exc}",
                    )
                    self.transcript.write()
                    self._log("[harness] transcript edit rejected by API; reverted.")
                    self._emit(type="transcript_edit", turn=turn, ok=False,
                               error="API rejected the edited transcript; reverted")
                    continue
                if exc.status == 400 and not getattr(self, "_retried_repair", False):
                    # 不是编辑引起的 400：先试着把配对修好再发一次（只试一次）
                    fixes = self.transcript.repair()
                    if fixes:
                        self._retried_repair = True
                        self._emit(
                            type="notice",
                            message="接口拒绝这份记忆（消息配对不合法），已就地修好并重发：" + "；".join(fixes),
                        )
                        continue
                self._log(f"[harness] provider error: {exc}")
                self._emit(type="error", turn=turn, message=str(exc))
                self._finish("error")
                return 2
            except Exception as exc:  # noqa: BLE001  (流断了、连接被重置)
                self._live_set_phase("idle")
                self._log(f"[harness] provider crash: {exc}")
                self._emit(type="error", turn=turn, message=f"{type(exc).__name__}: {exc}")
                self._finish("error")
                return 2

            dropped = getattr(self.provider, "dropped", None)
            if dropped and not getattr(self, "_dropped_notified", False):
                self._dropped_notified = True
                names = "、".join(dropped)
                self._log(f"[harness] server rejected optional params, dropped: {names}")
                self._emit(
                    type="notice",
                    message=(
                        f"接口不接受这些可选参数，已自动去掉后重发：{names}。"
                        "想换写法就改「高级设置 → 额外参数」。"
                    ),
                )

            usage = resp.usage
            self.total_input += usage.input_tokens
            self.total_cached += usage.cached_input_tokens
            self.total_output += usage.output_tokens
            self.total_cost += self._price(usage)
            context_tokens = usage.input_tokens

            self.transcript.append_assistant(resp.assistant_message or {"role": "assistant", "content": resp.text})
            # 立刻落盘：模型这一轮要跑的命令会去改这份文件，磁盘上得先有这条
            # assistant（含 tool_calls），否则它按旧内容重写，就会把这条冲掉，
            # 变成"有 tool 结果、没有 tool_calls"的孤儿配对，下一次请求直接 400。
            self.transcript.write()
            record = TurnRecord(turn=turn, action="final" if not resp.tool_calls else "tool",
                                context_tokens=context_tokens, cost_usd=self.total_cost)

            self._emit(
                type="assistant",
                turn=turn,
                text=resp.text or "",
                tool_calls=len(resp.tool_calls),
                context_tokens=context_tokens,
                input_tokens=usage.input_tokens,
                cached_tokens=usage.cached_input_tokens,
                output_tokens=usage.output_tokens,
                cost_usd=round(self.total_cost, 6),
                elapsed_s=time.monotonic() - self.started,
                estimated=bool(getattr(usage, "estimated", False)),
            )

            # 模型已经答完，但用户在等待期间按了停止：别再去执行它要的命令了
            if self.stop_event.is_set():
                self._live_set_phase("idle")
                self.turns.append(record)
                self._emit(type="stopped", turn=turn)
                self._finish("stopped")
                return 4

            # 2. terminate: a reply without a tool call ends the task —
            #    除非开着目标模式：那时它可能只是汇报，得看有没有写 [GOAL: ...]
            if not resp.tool_calls:
                code = self._after_final(turn, resp.text or "", record)
                if code is not None:
                    return code
                continue

            # 3. execute
            self.no_progress = 0      # 动手了，就不是空转
            results = []
            try:
                for call in resp.tool_calls:
                    command = str(call.arguments.get("command", ""))
                    timeout = call.arguments.get("timeout_s", self.cfg.default_timeout_s)
                    self._emit(type="tool_call", turn=turn, name=call.name,
                               command=command, timeout_s=timeout)
                    output, code, dur, aborted = self._execute(call, turn)
                    record.commands.append(command)
                    record.exit_codes.append(code)
                    record.duration_s.append(dur)
                    results.append(self.provider.tool_result(call, output))
                    self._log(f"[turn {turn}] {self.tool}> {command.splitlines()[0][:120] if command else ''}"
                              f"  -> exit={code} {dur:.1f}s")
                    self._emit(type="tool_result", turn=turn, name=call.name, output=output,
                               exit_code=code, duration_s=round(dur, 2), stopped=aborted)
                    if aborted:
                        record.stopped = True
                        self.turns.append(record)
                        raise Stopped()
            except Stopped:
                self._live_set_phase("idle")
                self.transcript.append_tool_results(results, self._footer(turn, context_tokens))
                self.transcript.write()
                self._emit(type="stopped", turn=turn)
                self._finish("stopped")
                return 4

            # 4. memory: adopt the model's own version if it edited the file
            adopted, err = self.transcript.adopt()
            record.transcript_edited = adopted
            if err:
                self._log(f"[harness] transcript edit rejected (malformed): {err}")
                results[-1] = self._with_note(results[-1],
                                              f"[harness] your transcript edit was malformed and was reverted: {err}")
            if adopted or err:
                self._emit(type="transcript_edit", turn=turn, ok=not err, error=err,
                           repaired="；".join(self.transcript.last_repairs))

            # 模型改写记忆时可能把这一轮自己的 assistant 消息也删了；
            # 结果不能没有归属，补回这条（工具结果必须有同 id 的 tool_calls 在前面）。
            if resp.tool_calls:
                ids = {str(c.id) for c in resp.tool_calls}
                present = {
                    str(tc.get("id"))
                    for m in self.transcript.messages if m.get("role") == "assistant"
                    for tc in (m.get("tool_calls") or []) if isinstance(tc, dict)
                }
                if not ids <= present:
                    self.transcript.append_assistant(resp.assistant_message)
                    self.transcript.write()
                    self._emit(
                        type="notice",
                        message="模型改写记忆时把这一轮自己的 assistant 消息删掉了，已补回去（工具结果得有归属）。",
                    )

            # 5. append observations + the meter, then loop
            self.transcript.append_tool_results(results, self._footer(turn, context_tokens))
            extra = self.transcript.repair()   # 模型若在记忆里加了没结果的 tool_calls，这里补上
            if extra:
                self._emit(type="notice", message="写回记忆时修了一下配对：" + "；".join(extra))
            self.transcript.write()
            self.turns.append(record)

            self._emit(
                type="meter",
                turn=turn,
                context_tokens=context_tokens,
                total_in=self.total_input,
                cached=self.total_cached,
                total_out=self.total_output,
                cost_usd=round(self.total_cost, 6),
                elapsed_s=time.monotonic() - self.started,
                edited=adopted,
            )

            if self.cfg.max_cost_usd and self.cfg.max_cost_usd > 0 and self.total_cost > self.cfg.max_cost_usd:
                self._log(f"[harness] budget exhausted (${self.total_cost:.4f} > ${self.cfg.max_cost_usd:.2f}); stopping.")
                self._emit(type="budget_exhausted", cost_usd=self.total_cost, budget=self.cfg.max_cost_usd)
                self._finish("budget")
                return 3

        self._log(f"[harness] max_turns={self.cfg.max_turns} reached; stopping.")
        self._emit(type="max_turns", limit=self.cfg.max_turns)
        self._finish("max_turns")
        return 3

    # ------------------------------------------------------------------ #

    def _execute(self, call: ToolCall, turn: int) -> tuple[str, int | None, float, bool]:
        """返回 (输出, 退出码, 耗时, 是否被用户打断)。"""
        if call.name != self.tool:
            return (f"[harness] unknown tool {call.name!r}; the only tool is {self.tool!r}.", None, 0.0, False)
        command = call.arguments.get("command")
        if not isinstance(command, str) or not command.strip():
            return ("[harness] 'command' must be a non-empty string.", None, 0.0, False)
        timeout = call.arguments.get("timeout_s", self.cfg.default_timeout_s)
        try:
            timeout = int(timeout)
        except (TypeError, ValueError):
            timeout = self.cfg.default_timeout_s
        timeout = max(1, min(timeout, self.cfg.max_timeout_s))

        if self.stop_event.is_set():
            return ("[stopped] the user pressed stop before this command started.", None, 0.0, True)

        # 危险命令先问一句。不是沙箱，只是让"rm -rf /"这类不可逆操作过不了手。
        reason = risk.check(command) if self.cfg.confirm_risky else None
        if reason:
            allowed = self._ask_confirm(turn, command, reason)
            if not allowed:
                out = (
                    "[harness] 用户拒绝执行这条命令："
                    f"{reason}。换一种做法，或先用一条命令说明你想达到什么目的。"
                )
                return out, None, 0.0, False

        self._live_set_phase("tool")
        # KONGSHOU_PARENT：告诉命令"我是从哪条会话里跑出来的"。
        # 子代理用它把会话挂回父会话的 subs/，即使模型自己乱写 --session-dir 也不会跑偏。
        res = shellmod.run(command, self.workdir, self.shell, timeout,
                           self.cfg.max_output_chars, stop_event=self.stop_event,
                           extra_env={"KONGSHOU_PARENT": str(self.session_dir)})
        self._live_set_phase("model" if not res.stopped else "idle")
        out = res.output
        if res.exit_code is not None:
            out = f"{out}\n[exit code: {res.exit_code}]"
        return out, res.exit_code, res.duration_s, res.stopped

    def _ask_confirm(self, turn: int, command: str, reason: str) -> bool:
        payload = {"turn": turn, "command": command, "reason": reason}
        if self.confirm is None:
            self._log(f"[harness] risky command allowed (no confirmer attached): {reason}")
            return True
        try:
            return bool(self.confirm(payload))
        except Exception:  # noqa: BLE001  确认通道坏了就别卡住整轮
            return True

    @staticmethod
    def _with_note(result: dict, note: str) -> dict:
        r = dict(result)
        if "content" in r and isinstance(r["content"], str):
            r["content"] = f"{r['content']}\n{note}"
        else:
            r["content"] = note
        return r

    def _finish(self, status: str = "done") -> dict:
        report = {
            "session_id": self.session_id,
            "task": self.first_task,
            "last_message": self.task,
            "follow_ups": self.follow_ups,
            "status": status,
            "provider": self.cfg.provider,
            "model": self.cfg.model,
            "thinking": self.cfg.thinking,
            "reasoning_effort": self.cfg.reasoning_effort,
            "shell": self.shell,
            "shell_exe": shellmod.resolve_exe(self.shell),
            "turns": self.turn_offset + len(self.turns),
            "elapsed_s": round(time.monotonic() - self.started, 1),
            "total_input_tokens": self.total_input,
            "cached_input_tokens": self.total_cached,
            "total_output_tokens": self.total_output,
            "cost_usd": round(self.total_cost, 6),
            "transcript": str(self.transcript_path),
            "workdir": str(self.workdir),
            "resumed": self.resumed,
            "records": [r.__dict__ for r in self.turns],
        }
        if self.title:
            report["title"] = self.title
        if self.reasoning_echo_missing:
            report["reasoning_echo_missing"] = True
        (self.session_dir / "run_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._log(
            f"[harness] done: {len(self.turns)} turns, "
            f"{self.total_input} input ({self.total_cached} cached) / {self.total_output} output tokens, "
            f"${self.total_cost:.4f}, {(time.monotonic() - self.started) / 60:.1f} min"
        )
        self._emit(type="done", status=status, report=report)
        return report
