"""
parallel.py — تشغيل متوازي آمن (أساس الـ Parallelization pattern).

- بيحافظ على ترتيب النتايج.
- بيعزل الأخطاء: فشل task واحد ما بيوقعش الباقي (Outcome.ok=False).
- بينقل contextvars (علشان الـ tracing يفضل شغال جوه الـ threads).
- max_workers = concurrency limit علشان ما تضربش rate limit.
"""
from __future__ import annotations

import contextvars
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FTimeout
from dataclasses import dataclass
from typing import Any, Callable, Sequence


@dataclass
class Outcome:
    ok: bool
    value: Any = None
    error: str | None = None


def parallel_map(fn: Callable[[Any], Any], items: Sequence[Any], max_workers: int = 4,
                 timeout: float | None = None) -> list[Outcome]:
    if not items:
        return []
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(items)))) as pool:
        futures = [pool.submit(contextvars.copy_context().run, fn, it) for it in items]
        out: list[Outcome] = []
        for f in futures:
            try:
                out.append(Outcome(True, f.result(timeout=timeout)))
            except FTimeout:
                out.append(Outcome(False, error="timeout"))
            except Exception as e:  # noqa: BLE001 — عزل الأخطاء مقصود هنا
                out.append(Outcome(False, error=f"{type(e).__name__}: {e}"))
        return out
