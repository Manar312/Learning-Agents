"""
config.py — كل الإعدادات من environment variables (مبدأ 12-factor).

مفيش قيم hard-coded جوه الكود. تقدر تحط القيم في ملف .env (بنقراه بنفسنا من غير مكتبات).
"""
from __future__ import annotations

import os
from dataclasses import dataclass


def load_dotenv(path: str = ".env") -> None:
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def _f(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def _i(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


@dataclass(frozen=True)
class Config:
    api_key: str | None = None
    model_smart: str = "claude-sonnet-5-5"   # للشغل التقيل (reasoning / agents)
    model_fast: str = "claude-haiku-5-5"     # للشغل الخفيف (router / judge / classify)
    max_tokens: int = 1024
    timeout_s: float = 60.0
    max_retries: int = 3
    budget_tokens: int = 0                   # 0 = من غير حد
    budget_calls: int = 0
    cache: bool = True
    trace_file: str | None = None
    log_level: str = "WARNING"
    price_in_per_mtok: float = 0.0           # حط الأسعار الحقيقية من عندك علشان الـ cost report
    price_out_per_mtok: float = 0.0
    kb_dir: str = "data/kb"

    @classmethod
    def from_env(cls) -> "Config":
        load_dotenv()
        e = os.environ.get
        return cls(
            api_key=e("ANTHROPIC_API_KEY"),
            model_smart=e("AGENTLAB_MODEL_SMART", cls.model_smart),
            model_fast=e("AGENTLAB_MODEL_FAST", cls.model_fast),
            max_tokens=_i("AGENTLAB_MAX_TOKENS", cls.max_tokens),
            timeout_s=_f("AGENTLAB_TIMEOUT_S", cls.timeout_s),
            max_retries=_i("AGENTLAB_MAX_RETRIES", cls.max_retries),
            budget_tokens=_i("AGENTLAB_BUDGET_TOKENS", 0),
            budget_calls=_i("AGENTLAB_BUDGET_CALLS", 0),
            cache=e("AGENTLAB_CACHE", "1") == "1",
            trace_file=e("AGENTLAB_TRACE_FILE"),
            log_level=e("AGENTLAB_LOG_LEVEL", "WARNING"),
            price_in_per_mtok=_f("AGENTLAB_PRICE_IN", 0.0),
            price_out_per_mtok=_f("AGENTLAB_PRICE_OUT", 0.0),
            kb_dir=e("AGENTLAB_KB_DIR", "data/kb"),
        )
