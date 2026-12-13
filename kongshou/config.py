from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


@dataclass
class Config:
    # --- provider ---
    provider: str = "mock"              # mock | openai | anthropic | azure | responses
    model: str = "mock-model"
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float | None = None
    max_output_tokens: int = 8192
    # 思考开关：auto = 什么都不传，跟随模型默认；on / off = 尽量表达出来。
    # 每家字段不一样（reasoning_effort / thinking / thinking_config），由适配器翻译；
    # 模型不吃这个参数时会被 400 拒绝，自动丢掉重发一次（见 providers）。
    thinking: str = "auto"              # auto | on | off
    reasoning_effort: str | None = None  # low | medium | high | max（不填就走模型默认）
    thinking_budget: int = 0            # Anthropic 专用：budget_tokens，0 = 自动
    # 任意厂商私有字段，原样并入请求体。想精确控制就写这里，例如
    # {"thinking": {"type": "disabled"}} 或 {"enable_thinking": false}
    extra_body: dict[str, Any] = field(default_factory=dict)
    timeout_s: int = 600                # HTTP timeout for the API call itself
    # 老接口叫 max_tokens，o 系列 / GPT-5 这类只认 max_completion_tokens。
    # auto = 先用 max_tokens，被 400 拒绝就自动换名重发一次。
    max_tokens_field: str = "auto"      # auto | max_tokens | max_completion_tokens
    # 默认丢掉 assistant 消息里的 reasoning_content：deepseek-reasoner 等
    # 明确拒收上一轮的思维链，带回去会 400。
    keep_reasoning: bool = False
    # Azure OpenAI：接口地址只填资源根路径时，用这两个字段拼出请求地址。
    deployment: str | None = None
    api_version: str = "2024-10-21"

    # --- host-level boundaries (NOT written into the prompt) ---
    max_turns: int = 80              # 0 = 不限（和预算一样，0 表示不设上限）
    max_cost_usd: float = 0.0         # 0（或负数）= 不限预算，默认就是不限
    default_timeout_s: int = 120        # used when the model omits timeout_s
    max_timeout_s: int = 86400
    max_output_chars: int = 64000       # 0 = unlimited (see README: deliberate deviation)
    shell: str = "auto"                 # auto | bash | pwsh
    # 危险命令（删根、格式化、改引导、下载即执行）先弹确认，再决定跑不跑。
    # 这不是沙箱，只是一道不可逆操作的手刹；关掉它就是完全放任。
    confirm_risky: bool = True

    # --- meter: USD per 1M tokens ---
    price_input: float = 0.0
    price_cache_read: float = 0.0
    price_cache_write: float = 0.0
    price_output: float = 0.0

    # --- session ---
    session_dir: str | None = None
    verbose: bool = True

    @classmethod
    def load(cls, path: str | Path | None) -> "Config":
        cfg = cls()
        if path and Path(path).exists():
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            for k, v in data.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
        return cfg

    def merge(self, **overrides: Any) -> "Config":
        for k, v in overrides.items():
            if v is not None and hasattr(self, k):
                setattr(self, k, v)
        return self

    def to_dict(self) -> dict:
        return asdict(self)
