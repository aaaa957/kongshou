from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Config
from .loop import Harness


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="kongshou",
        description="A FREEHAND-style minimal harness: one shell, an editable transcript, a meter.",
    )
    p.add_argument("task", nargs="*",
                   help="the task, in natural language (several words are joined back together)")
    p.add_argument("--task-file", help="read the task from a file instead")
    p.add_argument("--config", help="path to config.json")
    p.add_argument("--provider", choices=["mock", "openai", "anthropic", "azure", "responses"])
    p.add_argument("--model")
    p.add_argument("--base-url")
    p.add_argument("--api-key-env", help="env var holding the API key")
    p.add_argument("--deployment", help="Azure OpenAI deployment name (defaults to --model)")
    p.add_argument("--api-version", help="Azure OpenAI api-version, e.g. 2024-10-21")
    p.add_argument("--mock", action="store_true", help="run the scripted mock policy (no API key)")
    p.add_argument("--cwd", default=".", help="working directory the model operates in")
    p.add_argument("--session-dir", help="where transcript.json and run_report.json go")
    p.add_argument("--max-turns", type=int)
    p.add_argument("--budget", type=float, help="hard stop, USD; 0 or omitted = unlimited")
    p.add_argument("--timeout", type=int, help="default timeout_s when the model omits it")
    p.add_argument("--shell", choices=["auto", "bash", "pwsh"])
    p.add_argument("--price-in", type=float, help="USD per 1M uncached input tokens")
    p.add_argument("--price-cache-read", type=float)
    p.add_argument("--price-cache-write", type=float)
    p.add_argument("--price-out", type=float, help="USD per 1M output tokens")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--audit", action="store_true", help="print the model-facing prompt and exit")
    p.add_argument("--web", action="store_true", help="start the graphical UI")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    p.add_argument("--answer-only", action="store_true",
                   help="print only the final answer (for sub-agents started from a shell)")
    p.add_argument("--answer-file",
                   help="with --answer-only: write the final answer to this file instead of stdout "
                        "(needed when there is no console, e.g. a windowed exe)")
    return p


def _fail_early(args, msg: str, code: int = 1) -> int:
    """子代理连"跑起来"都没做到时，也要把原因写进答复文件。

    否则父代理只会看到"文件迟迟不出现"，一直等下去——2026-12-13 那次
    a2 因为任务文本里的双引号被拆成多段、进程直接退出，就是这么卡住的。
    """
    if getattr(args, "answer_file", None):
        try:
            out = Path(args.answer_file)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(msg, encoding="utf-8")
        except OSError:
            pass
    if sys.stderr:
        print(msg, file=sys.stderr)
    return code


def main(argv: list[str] | None = None) -> int:
    # 子代理是被父代理用 Start-Process 拉起来的，任务文本里只要有一个半角双引号，
    # 命令行就会被拆成好几段。这里不把它们当成"多余的参数"报错退出，而是拼回一整句：
    # 少一对引号无所谓，起不来才是最糟的（父代理会一直等它的答复文件）。
    parser = build_parser()
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        args.task = (args.task or []) + unknown
    try:
        cfg = Config.load(args.config).merge(
            provider="mock" if args.mock else args.provider,
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env,
            deployment=args.deployment,
            api_version=args.api_version,
            shell=args.shell,
            session_dir=args.session_dir,
            max_turns=args.max_turns,
            max_cost_usd=args.budget,
            default_timeout_s=args.timeout,
            price_input=args.price_in,
            price_cache_read=args.price_cache_read,
            price_cache_write=args.price_cache_write,
            price_output=args.price_out,
        )
    except Exception as exc:  # noqa: BLE001
        if args.answer_only:
            return _fail_early(args, f"[kongshou] 子代理读不进配置：{exc}")
        raise
    cfg.verbose = not args.quiet and not args.answer_only

    if args.web:
        from .web import serve

        serve(Path(args.cwd).resolve(), port=args.port, open_browser=not args.no_browser)
        return 0

    if args.audit:
        from .prompt import build_system_prompt

        prompt = build_system_prompt("bash", "/freehand/transcript.json", cfg.max_timeout_s,
                                     cfg.default_timeout_s, "<image part>")
        if sys.stdout:
            print(prompt)
            print(f"\n--- {len(prompt.split())} words, ~{len(prompt) // 4} tokens ---")
        return 0

    task = Path(args.task_file).read_text(encoding="utf-8") if args.task_file else " ".join(args.task or [])
    if not task:
        if args.answer_only:
            return _fail_early(args, "[kongshou] 子代理没拿到任务（命令行里的任务为空或被拆坏了）")
        if sys.stderr:
            print("error: provide a task, or --task-file", file=sys.stderr)
        return 1

    if cfg.provider == "mock" and cfg.price_input == 0.0:
        # make the meter visible in the demo
        cfg.price_input, cfg.price_output = 2.0, 8.0

    if args.answer_only:
        # 子代理：自己的会话目录，只把最终答复交出去（父代理读文件或读 stdout）
        import os
        import re
        import time

        stamp = time.strftime("%Y%m%d-%H%M%S") + "-" + str(abs(hash(task)) % 10000)
        parent = (os.environ.get("KONGSHOU_PARENT") or "").strip()
        if parent:
            # 父会话在环境里自报家门：子代理一律挂到 <父>/subs/<名字> 下。
            # 模型常常不照提示走，把 --session-dir 写成别的路径（比如 workspace\subs\sub1），
            # 这里只认它给的"名字"，路径由父会话决定——不然界面上根本找不到这些子代理。
            want = Path(args.session_dir).name if args.session_dir else ""
            name = re.sub(r"[^A-Za-z0-9._-]+", "", want) or stamp
            cfg.session_dir = str(Path(parent).resolve() / "subs" / name)
        elif args.session_dir:
            cfg.session_dir = args.session_dir
        else:
            cfg.session_dir = str(Path(args.cwd).resolve() / ".kongshou" / "subs" / stamp)
        final = {"text": ""}
        # 事件也落一份，跟网页端运行时一样——这样界面历史栏里的子代理卡片
        # 能展开看它每一轮跑了什么，而不是只有一句结论。
        ev_path = Path(cfg.session_dir) / "events.jsonl"

        def on_event(ev: dict) -> None:
            if ev.get("type") == "final":
                final["text"] = ev.get("text") or ""
            try:
                ev_path.parent.mkdir(parents=True, exist_ok=True)
                with ev_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(ev, ensure_ascii=False) + "\n")
            except OSError:
                pass

        code = 1
        err = ""
        try:
            code = Harness(cfg, task, args.cwd, on_event=on_event).run()
        except Exception as exc:  # noqa: BLE001
            err = f"[kongshou] 子代理出错：{type(exc).__name__}: {exc}"

        text = final["text"] or err or f"[kongshou] 子代理没有给出答复（status={code}）"
        if args.answer_file:
            # exe 是 --windowed，没有 stdout；写文件给父代理读。
            out = Path(args.answer_file)
            try:
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(text, encoding="utf-8")
            except OSError as exc:
                if sys.stdout:
                    print(f"[kongshou] 写不进 {out}：{exc}", flush=True)
                return 1
            if sys.stdout:
                print(text, flush=True)      # 有终端时也打一份，方便调试
            return code
        if sys.stdout:
            print(text, flush=True)
        return code

    return Harness(cfg, task, args.cwd).run()


if __name__ == "__main__":
    raise SystemExit(main())
