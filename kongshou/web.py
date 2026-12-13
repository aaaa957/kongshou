from __future__ import annotations

import base64
import json
import os
import re
import shutil
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import __version__
from . import shell
from .config import Config
from .dialogs import pick_folder
from .loop import Harness, Inbox
from .transcript import Transcript

STATIC = Path(__file__).parent / "static"
SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
THEME_FILE = "ui_theme.json"
CONFIRM_TIMEOUT_S = 300
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
               ".webp": "image/webp", ".gif": "image/gif"}
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGES = 4
MAX_ASSET_BYTES = 24 * 1024 * 1024


def read_theme(workdir: Path) -> str:
    """页面主题存在数据目录里，桌面壳启动时读同一个文件决定标题栏颜色。

    没选过就是浅色——这是默认值，跟界面上 <html class="light"> 保持一致。
    """
    try:
        data = json.loads((workdir / THEME_FILE).read_text(encoding="utf-8"))
        theme = str(data.get("theme") or "")
        return theme if theme in ("light", "dark") else "light"
    except Exception:  # noqa: BLE001
        return "light"


def write_theme(workdir: Path, theme: str) -> None:
    (workdir / THEME_FILE).write_text(json.dumps({"theme": theme}), encoding="utf-8")


class RunState:
    def __init__(self, run_id: str, log_path: Path | None = None,
                 append: bool = False, task: str = ""):
        self.run_id = run_id
        self.events: list[dict] = []
        self.done = False
        self.stop = threading.Event()
        self.cond = threading.Condition()
        self.harness: Harness | None = None
        self.started = time.time()
        self.task = task
        self.log_path = log_path
        self.confirms: dict[str, dict] = {}
        self._confirm_seq = 0
        self._confirm_lock = threading.Lock()
        # 运行中插话 / 目标模式的状态都挂在这一次运行上
        self.inbox = Inbox()
        self.auto_continue = False
        self.waiting = False
        self.auto_rounds = 0
        if log_path:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            if append and log_path.exists():
                # 续跑的会话：把上次的事件读回来，界面上仍然是完整的一条
                for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.strip():
                        try:
                            self.events.append(json.loads(line))
                        except json.JSONDecodeError:
                            pass
            else:
                log_path.write_text("", encoding="utf-8")

    def push(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "waiting":
            self.waiting = True
            self.auto_rounds = event.get("auto_rounds", self.auto_rounds)
        elif kind in ("user_message", "auto_continue", "final", "done", "stopped"):
            self.waiting = False
        with self.cond:
            self.events.append(event)
            if self.log_path:
                try:
                    with self.log_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(event, ensure_ascii=False) + "\n")
                except Exception:  # noqa: BLE001
                    pass
            self.cond.notify_all()

    def finish(self) -> None:
        with self.cond:
            self.done = True
            self.cond.notify_all()

    def wait_from(self, index: int, timeout: float = 20.0) -> tuple[list[dict], int, bool]:
        deadline = time.time() + timeout
        with self.cond:
            while len(self.events) <= index and not self.done:
                remaining = deadline - time.time()
                if remaining <= 0:
                    break
                self.cond.wait(remaining)
            return self.events[index:], len(self.events), self.done

    # ---------------- 危险命令确认 ----------------

    def ask(self, payload: dict, timeout: float = CONFIRM_TIMEOUT_S) -> bool:
        """把命令摆到用户面前，等他点「允许」或「跳过」。超时按跳过算（宁可不动）。"""
        with self._confirm_lock:
            self._confirm_seq += 1
            cid = f"c{self._confirm_seq}"
            gate = threading.Event()
            self.confirms[cid] = {"event": gate, "allow": False}
        self.push({"type": "confirm", "id": cid, **payload})
        answered = gate.wait(timeout)
        with self._confirm_lock:
            rec = self.confirms.pop(cid, None) or {}
        allow = bool(rec.get("allow"))
        if not answered:
            self.push({"type": "confirm_result", "id": cid, "allow": False, "timeout": True})
        return allow

    def answer(self, cid: str, allow: bool) -> bool:
        with self._confirm_lock:
            rec = self.confirms.get(cid)
            if not rec:
                return False
            rec["allow"] = bool(allow)
            rec["event"].set()
        self.push({"type": "confirm_result", "id": cid, "allow": bool(allow)})
        return True

    def live(self) -> dict:
        if self.harness is not None:
            state = self.harness.snapshot_live()
        else:
            state = {"turn": 0, "phase": "idle", "text": "", "reasoning": "", "since": 0.0}
        state["done"] = self.done
        state["run_id"] = self.run_id
        state["elapsed_s"] = round(time.time() - self.started, 1)
        return state


RUNS: dict[str, RunState] = {}
LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    workdir: Path = Path.cwd()

    # ---------------- plumbing ----------------

    def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def log_message(self, fmt, *args):  # keep the console readable
        pass

    # ---------------- routes ----------------

    def do_GET(self):  # noqa: N802
        parsed = urlparse(self.path)
        path, qs = parsed.path, parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            page = (STATIC / "index.html").read_bytes()
            return self._send(200, page, "text/html; charset=utf-8")

        if path == "/api/meta":
            return self._json({
                "version": __version__,
                "workdir": str(self.workdir),
                "default_cwd": str(self.workdir / "workspace"),
                "sessions_dir": str(self.workdir / "sessions"),
                "shell": shell.describe(),
                "active": [r.run_id for r in RUNS.values() if not r.done],
            })

        if path == "/api/active":
            # 侧栏「运行中」用：谁在跑、跑到第几轮、任务是什么
            runs = []
            for r in RUNS.values():
                if r.done:
                    continue
                turns = len(r.harness.turns) if r.harness else 0
                # 正在跑第几轮：还没答完的那一轮也算上，别显示"第 0 轮"
                current = turns + (getattr(r.harness, "turn_offset", 0) if r.harness else 0) + 1
                runs.append({"run_id": r.run_id, "task": (r.task or "")[:80],
                             "turn": current, "turns": turns,
                             "elapsed_s": round(time.time() - r.started, 1),
                             "waiting": r.waiting, "auto_continue": r.auto_continue,
                             "auto_rounds": r.auto_rounds, "queued": r.inbox.count()})
            return self._json({"runs": runs})

        if path == "/api/live":
            rid = (qs.get("run_id") or [""])[0]
            run = RUNS.get(rid)
            if not run:
                return self._json({"error": "未知的运行"}, 404)
            return self._json(run.live())

        if path == "/api/theme":
            return self._json({"theme": read_theme(self.workdir)})

        if path == "/api/asset":
            return self._asset(qs)

        if path == "/api/poll":
            run_id = (qs.get("run_id") or [""])[0]
            start = int((qs.get("from") or ["0"])[0] or 0)
            run = RUNS.get(run_id)
            if not run:
                return self._json({"error": "未知的运行"}, 404)
            events, nxt, done = run.wait_from(start)
            return self._json({"events": events, "next": nxt, "done": done})

        if path == "/api/sessions":
            sessions = list_sessions(self.workdir)
            # 顺手告诉前端谁在跑：历史卡片就地显示"运行中"，不再另起一张卡
            for s in sessions:
                r = RUNS.get(s["session_id"])
                if r and not r.done:
                    s["running"] = True
                    s["waiting"] = r.waiting
                    s["auto_continue"] = r.auto_continue
                    s["run_turns"] = len(r.harness.turns) if r.harness else 0
            return self._json({"sessions": sessions})

        if path == "/api/events":
            sid = (qs.get("session_id") or [""])[0]
            if not SAFE_ID.match(sid):
                return self._json({"error": "会话 ID 不合法"}, 400)
            run = RUNS.get(sid)
            if run and run.events:
                return self._json(run.events)
            parent = (qs.get("parent") or [""])[0]
            p = (session_dir_of(self.workdir, sid, parent) or (self.workdir / "sessions" / sid)) / "events.jsonl"
            if not p.exists():
                return self._json([], 200)
            events = []
            for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.strip():
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
            return self._json(events)

        if path == "/api/transcript":
            sid = (qs.get("session_id") or [""])[0]
            if not SAFE_ID.match(sid):
                return self._json({"error": "会话 ID 不合法"}, 400)
            parent = (qs.get("parent") or [""])[0]
            p = (session_dir_of(self.workdir, sid, parent) or (self.workdir / "sessions" / sid)) / "transcript.json"
            if not p.exists():
                return self._json({"error": "未找到"}, 404)
            return self._send(200, p.read_bytes(), "application/json; charset=utf-8")

        if path == "/api/report":
            sid = (qs.get("session_id") or [""])[0]
            if not SAFE_ID.match(sid):
                return self._json({"error": "会话 ID 不合法"}, 400)
            parent = (qs.get("parent") or [""])[0]
            p = (session_dir_of(self.workdir, sid, parent) or (self.workdir / "sessions" / sid)) / "run_report.json"
            if not p.exists():
                return self._json({"error": "未找到"}, 404)
            return self._send(200, p.read_bytes())

        return self._json({"error": "未找到"}, 404)

    def do_POST(self):  # noqa: N802
        path = urlparse(self.path).path
        if path == "/api/run":
            return self._start()
        if path == "/api/stop":
            body = self._body()
            run = RUNS.get(body.get("run_id", ""))
            if not run:
                return self._json({"error": "未知的运行"}, 404)
            run.stop.set()
            return self._json({"ok": True})

        if path == "/api/confirm":
            body = self._body()
            run = RUNS.get(body.get("run_id", ""))
            if not run:
                return self._json({"error": "未知的运行"}, 404)
            cid = str(body.get("id") or "")
            if not cid:
                return self._json({"error": "缺少确认 ID"}, 400)
            if not run.answer(cid, bool(body.get("allow"))):
                return self._json({"error": "这条确认已经失效"}, 409)
            return self._json({"ok": True})

        if path == "/api/resume":
            return self._resume()
        if path == "/api/follow":
            return self._follow()
        if path == "/api/upload":
            return self._upload()
        if path == "/api/transcript/save":
            return self._save_transcript()
        if path == "/api/prompt/save":
            return self._save_prompt()
        if path == "/api/rewind":
            return self._rewind()
        if path == "/api/theme":
            body = self._body()
            theme = str(body.get("theme") or "").strip().lower()
            if theme not in ("light", "dark"):
                return self._json({"error": "主题只能是 light 或 dark"}, 400)
            try:
                write_theme(self.workdir, theme)
            except Exception as exc:  # noqa: BLE001
                return self._json({"error": f"写入失败：{exc}"}, 500)
            return self._json({"ok": True, "theme": theme})

        if path == "/api/session/delete":
            return self._delete_session()
        if path == "/api/session/rename":
            return self._rename_session()
        if path == "/api/pick-folder":
            return self._pick_folder()
        return self._json({"error": "未找到"}, 404)

    def _pick_folder(self):
        """弹原生目录选择框。返回 {"path": 绝对路径} 或 {"path": null}（用户取消）。"""
        body = {}
        try:
            body = self._body()
        except Exception:  # noqa: BLE001
            pass
        try:
            chosen = pick_folder(title="选择工作目录", initial=str(body.get("initial") or ""))
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": f"打不开目录选择框：{exc}"}, 500)
        return self._json({"path": chosen})

    def _delete_session(self):
        try:
            body = self._body()
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": f"请求格式错误：{exc}"}, 400)
        sid = str(body.get("session_id") or "")
        if not SAFE_ID.match(sid):
            return self._json({"error": "会话 ID 不合法"}, 400)
        run = RUNS.get(sid)
        if run and not run.done:
            return self._json({"error": "这条会话正在运行，先停止再删"}, 409)

        sessions_root = (self.workdir / "sessions").resolve()
        ws_root = (self.workdir / "workspace").resolve()
        target = session_dir_of(self.workdir, sid, str(body.get("parent") or ""))
        if target is None:
            return self._json({"error": "这条会话已经不存在"}, 404)
        target = target.resolve()
        # 三种合法位置：主会话 sessions/<sid>；子代理 sessions/<父>/subs/<sid>；
        # 兜底落点 workspace/**/subs/<sid>（模型自己拼路径时留下的）。
        # 删主会话时 shutil.rmtree 会把 subs 一起带走——子代理不会留下来。
        as_main = target.parent == sessions_root and target.name == sid
        as_sub = (target.name == sid and target.parent.name == "subs"
                  and target.parent.parent.parent == sessions_root)
        as_legacy = (target.name == sid and target.parent.name == "subs"
                     and ws_root in target.parents)
        if not (as_main or as_sub or as_legacy):
            return self._json({"error": "路径不合法"}, 400)
        # 主会话删了，落在 workspace 兜底目录里、按时间推定属于它的子代理也一并清掉，
        # 不然这些子代理会一直挂在历史里，谁也认领不了。要在删主目录之前收集，
        # 否则主会话已不在列表里，推定关系就断了。
        doomed = []
        if as_main:
            for s in list_sessions(self.workdir):
                if not (s.get("sub") and s.get("parent") == sid):
                    continue
                d = session_dir_of(self.workdir, s["session_id"], sid)
                if d is None:
                    continue
                d = d.resolve()
                if d.name == s["session_id"] and ws_root in d.parents:
                    doomed.append(d)
        try:
            shutil.rmtree(target)
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": f"删除失败：{exc}"}, 500)
        for d in doomed:
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
        RUNS.pop(sid, None)
        return self._json({"ok": True})

    def _rename_session(self):
        """给一张历史卡片改名字。存在 run_report.json 里，重开、追问都还在。"""
        try:
            body = self._body()
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": f"请求格式错误：{exc}"}, 400)
        sid = str(body.get("session_id") or "")
        if not SAFE_ID.match(sid):
            return self._json({"error": "会话 ID 不合法"}, 400)
        title = " ".join(str(body.get("title") or "").split())[:80]
        parent = str(body.get("parent") or "")
        p = (session_dir_of(self.workdir, sid, parent) or (self.workdir / "sessions" / sid)) / "run_report.json"
        if not p.exists():
            return self._json({"error": "这条会话还没有报告，跑完再改名"}, 404)
        try:
            report = json.loads(p.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": f"读不出报告：{exc}"}, 500)
        if title:
            report["title"] = title
        else:
            report.pop("title", None)       # 空名字 = 恢复成最早的提问
        try:
            p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": f"写入失败：{exc}"}, 500)
        return self._json({"ok": True, "title": report.get("title") or "",
                           "task": report.get("task") or ""})

    # ---------------- run lifecycle ----------------

    @staticmethod
    def _parse_extra(body: dict) -> dict:
        raw = body.get("extra_body")
        if isinstance(raw, str) and raw.strip():
            extra = json.loads(raw)
        elif isinstance(raw, dict):
            extra = raw
        else:
            return {}
        if not isinstance(extra, dict):
            raise ValueError('额外参数必须是一个 JSON 对象，例如 {"thinking": {"type": "disabled"}}')
        return extra

    def _build_cfg(self, body: dict, provider: str, model: str, sess_dir: Path) -> Config:
        key_env = body.get("api_key_env") or {
            "deepseek": "DEEPSEEK_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
            "azure": "AZURE_OPENAI_API_KEY",
        }.get(provider, "OPENAI_API_KEY")
        thinking = str(body.get("thinking") or "auto").strip().lower()
        if thinking not in ("auto", "on", "off"):
            thinking = "auto"

        def num(key: str, default: float) -> float:
            try:
                return float(body.get(key) if body.get(key) not in (None, "") else default)
            except (TypeError, ValueError):
                return default

        cfg = Config(
            provider=provider,
            model=model,
            base_url=body.get("base_url") or None,
            api_key_env=key_env,
            api_version=body.get("api_version") or "2024-10-21",
            deployment=body.get("deployment") or None,
            thinking=thinking,
            reasoning_effort=(str(body.get("reasoning_effort") or "").strip() or None),
            thinking_budget=int(num("thinking_budget", 0)),
            extra_body=self._parse_extra(body),
            max_cost_usd=num("budget", 0),          # 0 = 不限
            max_turns=max(0, int(num("max_turns", 80))),   # 0 = 不限
            default_timeout_s=int(num("default_timeout", 120)),
            price_input=num("price_input", 0.0),
            price_cache_read=num("price_cache_read", 0.0),
            price_cache_write=num("price_cache_write", 0.0),
            price_output=num("price_output", 0.0),
            session_dir=str(sess_dir),
            confirm_risky=bool(body.get("confirm_risky", True)),
            verbose=False,
        )
        if provider == "mock" and cfg.price_input == 0.0:
            cfg.price_input, cfg.price_output = 2.0, 8.0
        return cfg

    @staticmethod
    def _write_agent_cfg(cfg: Config, workdir: Path) -> None:
        """给子代理留一份可用配置：模型在自己 shell 里起 `python -m kongshou` 就能用同一套模型和密钥。"""
        folder = workdir / ".kongshou"
        try:
            folder.mkdir(parents=True, exist_ok=True)
            keys = ("provider", "model", "base_url", "api_key_env", "deployment", "api_version",
                    "price_input", "price_cache_read", "price_cache_write", "price_output",
                    "max_turns", "max_cost_usd", "default_timeout_s", "shell")
            data = {k: getattr(cfg, k) for k in keys}
            data = {k: v for k, v in data.items() if v not in (None, "")}
            (folder / "agent.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError:
            pass

    def _launch(self, state: RunState, cfg: Config, task: str, workdir: Path,
                resume_from=None, follow_up=None, images=None,
                auto_continue: bool = False, goal: str | None = None) -> None:
        def worker():
            try:
                harness = Harness(cfg, task, workdir, on_event=state.push,
                                  stop_event=state.stop, session_id=state.run_id,
                                  resume_from=resume_from, confirm=state.ask,
                                  follow_up=follow_up, images=images,
                                  auto_continue=auto_continue, goal=goal, inbox=state.inbox,
                                  interactive=True)
                state.harness = harness
                state.auto_continue = auto_continue
                harness.run()
                state.auto_rounds = harness.auto_rounds
            except Exception as exc:  # noqa: BLE001
                state.push({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
                state.push({"type": "done", "status": "error", "report": {}})
            finally:
                state.waiting = False
                state.finish()

        threading.Thread(target=worker, daemon=True).start()

    def _start(self):
        try:
            body = self._body()
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": f"请求格式错误：{exc}"}, 400)

        task = (body.get("task") or "").strip()
        if not task:
            return self._json({"error": "任务不能为空"}, 400)

        provider = body.get("provider") or "mock"
        if provider not in {"mock", "openai", "deepseek", "anthropic", "azure", "responses"}:
            return self._json({"error": f"未知的服务商：{provider}"}, 400)

        workdir = Path(body.get("workdir") or self.workdir).expanduser()
        try:
            workdir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": f"无法使用该工作目录：{exc}"}, 400)

        # 允许并行：每个 run 有自己的线程、事件流和停止开关，侧栏能切着看。
        run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
        sess_dir = self.workdir / "sessions" / run_id
        try:
            cfg = self._build_cfg(body, provider,
                                 str(body.get("model") or ("mock-model" if provider == "mock" else "")),
                                 sess_dir)
        except ValueError as exc:
            return self._json({"error": str(exc)}, 400)

        state = RunState(run_id, sess_dir / "events.jsonl", task=task)
        with LOCK:
            RUNS[run_id] = state
        self._write_agent_cfg(cfg, workdir)
        auto = bool(body.get("auto_continue"))
        goal = str(body.get("goal") or "").strip() or None
        self._launch(state, cfg, task, workdir, images=self._load_images(body, workdir),
                     auto_continue=auto, goal=goal)
        return self._json({"run_id": run_id, "workdir": str(workdir), "auto_continue": auto})

    def _resume(self):
        """从一份没跑完的 transcript 接着跑：不重开会话，事件也追加在同一条上。"""
        try:
            body = self._body()
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": f"请求格式错误：{exc}"}, 400)

        sid = str(body.get("session_id") or "")
        if not SAFE_ID.match(sid):
            return self._json({"error": "会话 ID 不合法"}, 400)
        sess_dir = session_dir_of(self.workdir, sid) or (self.workdir / "sessions" / sid)
        transcript = sess_dir / "transcript.json"
        if not transcript.exists():
            return self._json({"error": "这份会话没有可续跑的 transcript"}, 404)

        with LOCK:
            live = RUNS.get(sid)
            if live and not live.done:
                return self._json({"error": "这条会话正在运行，直接切过去看就行"}, 409)

        report: dict = {}
        if (sess_dir / "run_report.json").exists():
            try:
                report = json.loads((sess_dir / "run_report.json").read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                report = {}

        provider = body.get("provider") or report.get("provider") or "mock"
        if provider not in {"mock", "openai", "deepseek", "anthropic", "azure", "responses"}:
            return self._json({"error": f"未知的服务商：{provider}"}, 400)
        model = str(body.get("model") or report.get("model") or ("mock-model" if provider == "mock" else ""))
        task = str(body.get("task") or report.get("task") or "").strip()
        workdir = Path(body.get("workdir") or self.workdir).expanduser()
        try:
            workdir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": f"无法使用该工作目录：{exc}"}, 400)

        try:
            cfg = self._build_cfg(body, provider, model, sess_dir)
        except ValueError as exc:
            return self._json({"error": str(exc)}, 400)
        cfg.session_dir = str(sess_dir)

        state = RunState(sid, sess_dir / "events.jsonl", append=True, task=task)
        with LOCK:
            RUNS[sid] = state
        auto = bool(body.get("auto_continue"))
        goal = str(body.get("goal") or "").strip() or None
        self._launch(state, cfg, task, workdir, resume_from=transcript,
                     auto_continue=auto, goal=goal)
        self._write_agent_cfg(cfg, workdir)
        return self._json({"run_id": sid, "resumed": True, "events": len(state.events)})

    def _follow(self):
        """在一条已有会话上接着聊：往同一份记忆里追加用户消息，轮次接着编号。"""
        try:
            body = self._body()
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": f"请求格式错误：{exc}"}, 400)

        sid = str(body.get("session_id") or "")
        if not SAFE_ID.match(sid):
            return self._json({"error": "会话 ID 不合法"}, 400)
        message = str(body.get("task") or body.get("message") or "").strip()
        if not message:
            return self._json({"error": "追问内容不能为空"}, 400)

        sess_dir = session_dir_of(self.workdir, sid) or (self.workdir / "sessions" / sid)
        transcript = sess_dir / "transcript.json"

        with LOCK:
            live = RUNS.get(sid)
            if live and not live.done:
                # 它正在跑：这句话排进收件箱，等这一轮跑完并进下一轮。
                # 不打断正在执行的那条命令——想立刻停只有 /api/stop。
                live.inbox.push(message)
                return self._json({"queued": True, "session_id": sid,
                                   "queued_count": live.inbox.count(),
                                   "waiting": live.waiting})

        if not transcript.exists():
            return self._json({"error": "这份会话没有 transcript，没法接着聊"}, 404)

        report: dict = {}
        if (sess_dir / "run_report.json").exists():
            try:
                report = json.loads((sess_dir / "run_report.json").read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                report = {}

        provider = body.get("provider") or report.get("provider") or "mock"
        if provider not in {"mock", "openai", "deepseek", "anthropic", "azure", "responses"}:
            return self._json({"error": f"未知的服务商：{provider}"}, 400)
        model = str(body.get("model") or report.get("model") or ("mock-model" if provider == "mock" else ""))
        workdir = Path(body.get("workdir") or self.workdir).expanduser()
        try:
            workdir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": f"无法使用该工作目录：{exc}"}, 400)

        try:
            cfg = self._build_cfg(body, provider, model, sess_dir)
        except ValueError as exc:
            return self._json({"error": str(exc)}, 400)
        cfg.session_dir = str(sess_dir)

        state = RunState(sid, sess_dir / "events.jsonl", append=True, task=message)
        with LOCK:
            RUNS[sid] = state
        auto = bool(body.get("auto_continue"))
        goal = str(body.get("goal") or "").strip() or None
        self._launch(state, cfg, message, workdir, resume_from=transcript, follow_up=message,
                     images=self._load_images(body, workdir), auto_continue=auto, goal=goal)
        self._write_agent_cfg(cfg, workdir)
        return self._json({"run_id": sid, "followed": True, "events": len(state.events)})

    # ---------------- 图片 / 记忆编辑 / 回退 ----------------

    def _asset(self, qs) -> None:
        """模型在回复里写的本地图片，界面拿它当 src 来取。

        能读的范围：数据目录、它的 workspace/，以及这条会话自己的 workdir（模型写的是
        相对自己工作目录的路径）。除此之外一律不读——这接口不能变成读盘后门。
        """
        rel = (qs.get("p") or [""])[0].strip()
        if not rel:
            return self._json({"error": "缺少 p"}, 400)
        root = self.workdir.resolve()
        roots = [root, root / "workspace"]
        sid = (qs.get("s") or [""])[0].strip()
        if sid and SAFE_ID.match(sid):
            sess = session_dir_of(self.workdir, sid)
            try:
                rep = json.loads((sess / "run_report.json").read_text(encoding="utf-8")) if sess else {}
            except Exception:  # noqa: BLE001
                rep = {}
            wd = str(rep.get("workdir") or "").strip()
            if wd:
                try:
                    roots.append(Path(wd).expanduser().resolve())
                except (OSError, ValueError):
                    pass

        raw = Path(os.path.expanduser(rel))
        cands = [raw] if raw.is_absolute() else [r / raw for r in roots]
        outside = True
        for cand in cands:
            try:
                target = cand.resolve()
            except (OSError, ValueError):
                continue
            if not any(target == r or r in target.parents for r in roots):
                continue
            outside = False
            if target.suffix.lower() not in IMAGE_TYPES or not target.is_file():
                continue
            try:
                data = target.read_bytes()
            except OSError:
                continue
            if len(data) > MAX_ASSET_BYTES:
                return self._json({"error": "图片太大（上限 24MB）"}, 413)
            return self._send(200, data, IMAGE_TYPES[target.suffix.lower()])
        if outside:
            return self._json({"error": "只能读工作目录里的图片"}, 403)
        return self._json({"error": "找不到这张图（只认 png/jpg/webp/gif）"}, 404)

    def _load_images(self, body: dict, workdir: Path | None = None) -> list[dict]:
        """把界面上贴的图片读成 base64 parts；太大或格式不认识的就跳过。"""
        raw = body.get("images") or []
        if not isinstance(raw, list):
            return []
        base = workdir or self.workdir
        out: list[dict] = []
        for item in raw[:MAX_IMAGES]:
            path = Path(str(item)).expanduser()
            if not path.is_absolute():
                path = base / path
            if not path.exists() or path.suffix.lower() not in IMAGE_TYPES:
                continue
            try:
                data = path.read_bytes()
            except OSError:
                continue
            if len(data) > MAX_IMAGE_BYTES:
                continue
            out.append({"media_type": IMAGE_TYPES[path.suffix.lower()],
                        "b64": base64.b64encode(data).decode("ascii"),
                        "name": path.name, "path": str(path)})
        return out

    def _upload(self):
        """界面粘贴/选择图片先进这里：落盘到 <数据目录>/uploads，再把路径还给前端。"""
        try:
            body = self._body()
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": f"请求格式错误：{exc}"}, 400)
        name = str(body.get("name") or "image.png")
        raw = str(body.get("data") or "")
        if "," in raw[:80] and raw.lstrip().startswith("data:"):
            raw = raw.split(",", 1)[1]
        try:
            data = base64.b64decode(raw, validate=True)
        except Exception:  # noqa: BLE001
            return self._json({"error": "图片数据不是合法 base64"}, 400)
        if len(data) > MAX_IMAGE_BYTES:
            return self._json({"error": "图片超过 8 MB"}, 400)
        suffix = Path(name).suffix.lower()
        if suffix not in IMAGE_TYPES:
            suffix = ".png"
        folder = self.workdir / "uploads"
        folder.mkdir(parents=True, exist_ok=True)
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem)[:40] or "image"
        target = folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{stem}{suffix}"
        target.write_bytes(data)
        return self._json({"path": str(target), "name": target.name, "bytes": len(data)})

    def _session_file(self, sid: str) -> Path:
        return self.workdir / "sessions" / sid / "transcript.json"

    def _read_report(self, sess_dir: Path) -> dict:
        try:
            return json.loads((sess_dir / "run_report.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}

    def _save_transcript(self):
        """右栏「记忆文件」直接改：校验通过就落盘，下一轮模型看到的就是这份。"""
        try:
            body = self._body()
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": f"请求格式错误：{exc}"}, 400)
        sid = str(body.get("session_id") or "")
        if not SAFE_ID.match(sid):
            return self._json({"error": "会话 ID 不合法"}, 400)
        sess_dir = session_dir_of(self.workdir, sid) or (self.workdir / "sessions" / sid)
        path = sess_dir / "transcript.json"
        if not path.exists():
            return self._json({"error": "这条会话还没有记忆文件"}, 404)
        with LOCK:
            live = RUNS.get(sid)
            if live and not live.done:
                return self._json({"error": "这条会话正在跑，等它停下再改记忆"}, 409)
        text = str(body.get("text") or "")
        report = self._read_report(sess_dir)
        provider = str(report.get("provider") or "openai")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            return self._json({"error": f"不是合法 JSON：{exc}"}, 400)
        tr = Transcript(path, provider)
        try:
            tr._validate(data)
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": f"结构不对：{exc}"}, 400)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        return self._json({"ok": True, "messages": len(data.get("messages") or [])})

    def _save_prompt(self):
        """「系统提示」也能改：写回记忆里的那一条 system，下一轮生效。"""
        try:
            body = self._body()
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": f"请求格式错误：{exc}"}, 400)
        sid = str(body.get("session_id") or "")
        if not SAFE_ID.match(sid):
            return self._json({"error": "会话 ID 不合法"}, 400)
        sess_dir = session_dir_of(self.workdir, sid) or (self.workdir / "sessions" / sid)
        path = sess_dir / "transcript.json"
        if not path.exists():
            return self._json({"error": "这条会话还没有记忆文件"}, 404)
        with LOCK:
            live = RUNS.get(sid)
            if live and not live.done:
                return self._json({"error": "这条会话正在跑，等它停下再改提示"}, 409)
        text = str(body.get("text") or "").strip()
        if not text:
            return self._json({"error": "系统提示不能为空"}, 400)
        report = self._read_report(sess_dir)
        provider = str(report.get("provider") or "openai")
        data = json.loads(path.read_text(encoding="utf-8"))
        if provider == "anthropic":
            data["system"] = text
        else:
            msgs = data.get("messages") or []
            if msgs and msgs[0].get("role") == "system":
                msgs[0]["content"] = text
            else:
                msgs.insert(0, {"role": "system", "content": text})
                data["messages"] = msgs
        tr = Transcript(path, provider)
        try:
            tr._validate(data)
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": f"写不进去：{exc}"}, 400)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        return self._json({"ok": True})

    @staticmethod
    def _is_task_message(m: dict) -> bool:
        """用户真正"说"的话。带图的 content 是 parts 列表，也算；工具结果是 user 角色但不算。"""
        if m.get("role") != "user":
            return False
        content = m.get("content")
        if isinstance(content, str):
            return True
        if isinstance(content, list):
            kinds = {p.get("type") for p in content if isinstance(p, dict)}
            if "tool_result" in kinds:
                return False
            return bool(kinds & {"text", "image", "image_url"})
        return False

    @classmethod
    def _task_indexes(cls, messages: list[dict]) -> list[int]:
        return [i for i, m in enumerate(messages) if cls._is_task_message(m)]

    def _trim_events(self, log_path: Path, user_index: int) -> int:
        """把事件流截到第 user_index 个"新问题"之前，返回留下的最后一轮的轮次号。"""
        if not log_path.exists():
            return 0
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        keep = len(lines)
        seen = 0
        for n, line in enumerate(lines):
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") != "run_start":
                continue
            # 每次"新问题"才会多一条 run_start；↻ 续跑是同一句，不算
            if ev.get("follow_up") or not ev.get("resumed"):
                if seen == user_index:
                    keep = n
                    break
                seen += 1
        last_turn = 0
        for line in lines[:keep]:
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") in ("assistant", "meter") and isinstance(ev.get("turn"), int):
                last_turn = max(last_turn, int(ev["turn"]))
        log_path.write_text("".join(l + "\n" for l in lines[:keep]), encoding="utf-8")
        return last_turn

    def _rewind(self):
        """改/删已经说过的一句：截断记忆与事件流；改的时候顺手从这儿重跑。"""
        try:
            body = self._body()
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": f"请求格式错误：{exc}"}, 400)
        sid = str(body.get("session_id") or "")
        if not SAFE_ID.match(sid):
            return self._json({"error": "会话 ID 不合法"}, 400)
        try:
            which = int(body.get("user_index"))
        except (TypeError, ValueError):
            return self._json({"error": "缺少要改的是第几句话"}, 400)
        sess_dir = session_dir_of(self.workdir, sid) or (self.workdir / "sessions" / sid)
        path = sess_dir / "transcript.json"
        if not path.exists():
            return self._json({"error": "这条会话还没有记忆文件"}, 404)
        with LOCK:
            live = RUNS.get(sid)
            if live and not live.done:
                return self._json({"error": "这条会话正在跑，等它停下再改"}, 409)

        report = self._read_report(sess_dir)
        provider = str(report.get("provider") or "openai")
        data = json.loads(path.read_text(encoding="utf-8"))
        msgs = data.get("messages") or []
        idxs = self._task_indexes(msgs)
        if which < 0 or which >= len(idxs):
            return self._json({"error": "没有这一句话"}, 400)
        cut = idxs[which]
        raw_text = body.get("text")
        rerun = raw_text is not None
        if rerun:
            text = str(raw_text).strip()
            if not text:
                return self._json({"error": "改完的话不能是空的；想删就用删除"}, 400)
            images = self._load_images(body)
            parts = None
            if images:
                from .providers import user_content

                parts = user_content(provider, text, images)
            msgs[cut]["content"] = parts if parts is not None else text
            del msgs[cut + 1:]
        else:
            del msgs[cut:]

        data["messages"] = msgs
        try:
            Transcript(path, provider)._validate(data)
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": f"改完的结构不对：{exc}"}, 400)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        last_turn = self._trim_events(sess_dir / "events.jsonl", which)

        # 报告跟着记忆一起退回去，否则轮次和追问数会虚高
        remaining_tasks = self._task_indexes(msgs)
        report["follow_ups"] = max(0, len(remaining_tasks) - 1)
        if remaining_tasks:
            first = msgs[remaining_tasks[0]].get("content")
            if isinstance(first, str):
                report["task"] = first
        report["turns"] = last_turn
        (sess_dir / "run_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        if not rerun:
            RUNS.pop(sid, None)
            return self._json({"ok": True, "deleted": True, "events": 0})

        workdir = Path(body.get("workdir") or self.workdir).expanduser()
        try:
            workdir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": f"无法使用该工作目录：{exc}"}, 400)
        model = str(body.get("model") or report.get("model") or ("mock-model" if provider == "mock" else ""))
        cfg = self._build_cfg(body, provider, model, sess_dir)
        cfg.session_dir = str(sess_dir)
        state = RunState(sid, sess_dir / "events.jsonl", append=True, task=str(raw_text).strip())
        with LOCK:
            RUNS[sid] = state
        self._launch(state, cfg, str(raw_text).strip(), workdir, resume_from=path)
        return self._json({"run_id": sid, "rewound": True, "events": len(state.events)})


def session_dir_of(workdir: Path, sid: str, parent: str | None = None) -> Path | None:
    """一个会话可能在三个地方，按顺序找：

    1. `sessions/<sid>`              —— 主会话
    2. `sessions/<父>/subs/<sid>`    —— 子代理（挂在父会话下面，历史里成组）
    3. `<某个工作目录>/.kongshou/subs/<sid>` —— 0.9.9 及更早的子代理落点

    子代理的名字是模型起的（a1、a2），不同父会话下会重名，所以带上 parent 才能找对。
    """
    if not SAFE_ID.match(sid):
        return None
    if parent and SAFE_ID.match(parent):
        exact = workdir / "sessions" / parent / "subs" / sid
        if exact.is_dir():
            return exact
    direct = workdir / "sessions" / sid
    if direct.is_dir() and ((direct / "run_report.json").exists() or (direct / "transcript.json").exists()):
        return direct
    subs = workdir / "sessions"
    if subs.is_dir():
        for cand in sorted(subs.glob(f"*/subs/{sid}")):
            if cand.is_dir():
                return cand
    ws = workdir / "workspace"
    if ws.is_dir():
        for cand in sorted(ws.rglob(f".kongshou/subs/{sid}")):
            if cand.is_dir():
                return cand
        # 模型自己拼的落点：workspace\subs\sub1
        for cand in sorted(ws.rglob(f"subs/{sid}")):
            if cand.is_dir():
                return cand
    return None


def list_sessions(workdir: Path) -> list[dict]:
    root = workdir / "sessions"
    if not root.exists():
        return []
    out = []
    for d in sorted(root.iterdir(), reverse=True):
        report = d / "run_report.json"
        if not report.exists():
            continue
        try:
            r = json.loads(report.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        out.append({
            "session_id": d.name,
            "task": (r.get("task") or "")[:160],
            "title": (r.get("title") or "")[:80],
            "model": r.get("model"),
            "provider": r.get("provider"),
            "status": r.get("status"),
            "turns": r.get("turns"),
            "follow_ups": r.get("follow_ups") or 0,
            "cost_usd": r.get("cost_usd"),
            "elapsed_s": r.get("elapsed_s"),
            # 没跑完的（停过、报错、预算/轮次用尽）可以接着跑
            "resumable": r.get("status") != "done" and (d / "transcript.json").exists(),
        })

    # 子代理：挂在 sessions/<父>/subs/<名字> 下，也当一条历史列出来，
    # 让人能点进去看它到底跑了什么，而不是"只能等它汇总给主代理"。
    for d in sorted(root.glob("*/subs/*"), reverse=True):
        row = sub_entry(d, d.parent.parent.name)
        if row:
            out.append(row)

    # 兜底：模型不一定照 --session-dir 走，子代理会落在 <workdir>/workspace 下面的 subs/
    # （比如 workspace\subs\sub1）。不扫这些，界面上就永远看不到它们。
    ws = workdir / "workspace"
    known = {s["session_id"] for s in out}
    if ws.is_dir():
        for d in sorted(ws.rglob("subs/*"), reverse=True):
            if not d.is_dir() or d.name in known:
                continue
            row = sub_entry(d, guess_parent(d, out))
            if row:
                out.append(row)
                known.add(d.name)

    out.sort(key=lambda s: s["session_id"], reverse=True)
    return out[:80]


def _sid_start(sid: str) -> float | None:
    try:
        return time.mktime(time.strptime(sid[:15], "%Y%m%d-%H%M%S"))
    except Exception:  # noqa: BLE001
        return None


def guess_parent(d: Path, rows: list[dict]) -> str:
    """模型自己拼路径留下的子代理目录没记父会话，按时间推定它属于哪条主会话。

    子代理都是在主会话跑命令时现开的，开始时间落在主会话的时间窗内；
    取"最近开始且不晚于它"的那条。推不出来就留空（当独立子代理显示）。
    """
    try:
        t = d.stat().st_mtime
    except OSError:
        return ""
    best, best_gap = "", 3600.0
    for m in rows:
        if m.get("sub"):
            continue
        start = _sid_start(m["session_id"])
        if start is None or t < start - 5:
            continue
        gap = t - start
        if gap < best_gap:
            best, best_gap = m["session_id"], gap
    return best


def sub_entry(d: Path, parent: str) -> dict | None:
    report = d / "run_report.json"
    tr = d / "transcript.json"
    if not report.exists() and not tr.exists():
        return None
    try:
        r = json.loads(report.read_text(encoding="utf-8")) if report.exists() else {}
    except Exception:  # noqa: BLE001
        r = {}
    # 还在跑的子代理没有 run_report：看最近有没有在动
    live = False
    if not report.exists():
        stamps = []
        for p in (d / "events.jsonl", d / "transcript.json", d):
            try:
                if p.exists():
                    stamps.append(p.stat().st_mtime)
            except OSError:
                pass
        live = bool(stamps) and (time.time() - max(stamps)) < 300
    turns = r.get("turns") if r.get("turns") is not None else (count_turns(d) + (1 if live else 0))
    return {
        "session_id": d.name,
        "task": (r.get("task") or first_user_text(d) or "")[:160],
        "title": (r.get("title") or "")[:80],
        "model": r.get("model"),
        "provider": r.get("provider"),
        "status": r.get("status") or ("running" if live else "stopped"),
        "turns": turns,
        "follow_ups": 0,
        "cost_usd": r.get("cost_usd"),
        "elapsed_s": r.get("elapsed_s"),
        "resumable": False,       # 子代理的活儿由主代理去重开，不在这里续
        "sub": True,              # 前端标一条"↳ 子代理"
        "parent": parent,
        "running": live,
    }


def first_user_text(sess_dir: Path) -> str:
    """会话里第一条用户消息，拿来当标题（正在跑、还没 run_report 时用）。"""
    p = sess_dir / "transcript.json"
    if not p.exists():
        return ""
    try:
        data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
    except Exception:  # noqa: BLE001
        return ""
    for m in data.get("messages", []):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "text":
                        return str(part.get("text") or "")
    return ""


def count_turns(sess_dir: Path) -> int:
    p = sess_dir / "events.jsonl"
    if not p.exists():
        return 0
    n = 0
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if '"type": "meter"' in line:
            n += 1
    return n


def build_server(workdir: str | Path, port: int = 8765) -> tuple[ThreadingHTTPServer, str]:
    """Bind the UI server (127.0.0.1 only) and return it with its URL."""
    Handler.workdir = Path(workdir).resolve()
    Handler.workdir.mkdir(parents=True, exist_ok=True)
    (Handler.workdir / "sessions").mkdir(exist_ok=True)
    (Handler.workdir / "workspace").mkdir(exist_ok=True)

    httpd = None
    start = port
    for candidate in range(start, start + 20):
        try:
            httpd = ThreadingHTTPServer(("127.0.0.1", candidate), Handler)
            port = candidate
            break
        except OSError:
            continue
    if httpd is None:
        raise SystemExit(f"没有可用端口（试过 {start}-{start + 19}）")
    return httpd, f"http://127.0.0.1:{port}/"


def serve(workdir: str | Path, port: int = 8765, open_browser: bool = True) -> None:
    httpd, url = build_server(workdir, port)
    print(f"空手界面  ->  {url}")
    print(f"数据目录  ->  {Handler.workdir}")
    print("按 Ctrl+C 停止。")
    if open_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止。")
        httpd.shutdown()
