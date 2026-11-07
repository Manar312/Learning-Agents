"""
llm/middleware.py — طبقات الـ production حوالين أي LLM client (Decorator pattern).

كل طبقة بتلفّ client تاني وليها مسؤولية واحدة:
  Resilient : retry + exponential backoff + jitter + احترام Retry-After + circuit breaker
  Budgeted  : حد أقصى للتوكنز / عدد الـ calls (حماية من الـ runaway loops ومن فاتورة مفاجئة)
  Cached    : cache للـ requests المتطابقة (temperature=0 بس) — بيوفّر فلوس ووقت
  Observed  : tracing span + metrics لكل call

الترتيب في build_client: Observed(Cached(Budgeted(Resilient(base))))
  - Observed برّه علشان تشوف حتى الـ cache hits
  - Budgeted جوه Cached علشان الـ cache hit ما يتحسبش من الميزانية
  - Resilient أقرب حاجة للشبكة
"""
from __future__ import annotations

import dataclasses
import random
import threading
import time
from collections import OrderedDict
from typing import Callable

from ..errors import BudgetExceeded, LLMError, RetryableLLMError
from ..observability import log, metrics, tracer
from ..types import LLMRequest, LLMResponse, Usage
from .base import LLMClient


class Resilient:
    def __init__(self, inner: LLMClient, max_retries: int = 3, base_delay: float = 0.5, max_delay: float = 8.0,
                 breaker_threshold: int = 5, breaker_cooldown: float = 30.0,
                 sleep: Callable[[float], None] = time.sleep):
        self.inner, self.max_retries = inner, max_retries
        self.base_delay, self.max_delay = base_delay, max_delay
        self.breaker_threshold, self.breaker_cooldown = breaker_threshold, breaker_cooldown
        self._sleep = sleep
        self._failures = 0
        self._open_until = 0.0
        self._lock = threading.Lock()

    def complete(self, req: LLMRequest) -> LLMResponse:
        if time.monotonic() < self._open_until:
            raise LLMError("circuit breaker open: provider is failing, backing off")
        last: RetryableLLMError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.inner.complete(req)
                with self._lock:
                    self._failures = 0
                return resp
            except RetryableLLMError as e:
                last = e
                with self._lock:
                    self._failures += 1
                    if self._failures >= self.breaker_threshold:
                        self._open_until = time.monotonic() + self.breaker_cooldown
                        break
                if attempt == self.max_retries:
                    break
                delay = e.retry_after or min(self.max_delay, self.base_delay * 2 ** attempt) * (0.5 + random.random() / 2)
                log.warning("llm retry", extra={"extra_fields": {"attempt": attempt + 1, "delay": round(delay, 2),
                                                                  "purpose": req.purpose}})
                self._sleep(delay)
        assert last is not None
        raise last


class Budgeted:
    def __init__(self, inner: LLMClient, max_tokens: int = 0, max_calls: int = 0):
        self.inner, self.max_tokens, self.max_calls = inner, max_tokens, max_calls
        self.used_tokens = 0
        self.calls = 0
        self._lock = threading.Lock()

    def complete(self, req: LLMRequest) -> LLMResponse:
        with self._lock:
            if self.max_calls and self.calls >= self.max_calls:
                raise BudgetExceeded(f"call budget exhausted ({self.max_calls})")
            if self.max_tokens and self.used_tokens >= self.max_tokens:
                raise BudgetExceeded(f"token budget exhausted ({self.max_tokens})")
            self.calls += 1
        resp = self.inner.complete(req)
        with self._lock:
            self.used_tokens += resp.usage.total
        return resp


class Cached:
    def __init__(self, inner: LLMClient, max_entries: int = 512):
        self.inner, self.max_entries = inner, max_entries
        self._store: OrderedDict[str, LLMResponse] = OrderedDict()
        self._lock = threading.Lock()

    def complete(self, req: LLMRequest) -> LLMResponse:
        if req.temperature > 0:                      # مفيش cache لو فيه عشوائية (voting مثلا)
            return self.inner.complete(req)
        key = req.cache_key()
        with self._lock:
            hit = self._store.get(key)
            if hit:
                self._store.move_to_end(key)
        if hit:
            return dataclasses.replace(hit, cached=True, usage=Usage())
        resp = self.inner.complete(req)
        with self._lock:
            self._store[key] = resp
            while len(self._store) > self.max_entries:
                self._store.popitem(last=False)
        return resp


class Observed:
    def __init__(self, inner: LLMClient):
        self.inner = inner

    def complete(self, req: LLMRequest) -> LLMResponse:
        t0 = time.perf_counter()
        with tracer.span(f"llm:{req.purpose}") as sp:
            resp = self.inner.complete(req)
            sp.attrs.update(model=resp.model, tokens_in=resp.usage.input_tokens,
                            tokens_out=resp.usage.output_tokens, cached=resp.cached)
        metrics.record_llm(req.purpose, resp.usage.input_tokens, resp.usage.output_tokens,
                           (time.perf_counter() - t0) * 1000, resp.cached)
        return resp


def build_client(base: LLMClient, *, max_retries: int = 3, budget_tokens: int = 0, budget_calls: int = 0,
                 cache: bool = True) -> LLMClient:
    c: LLMClient = Resilient(base, max_retries=max_retries)
    c = Budgeted(c, budget_tokens, budget_calls)
    if cache:
        c = Cached(c)
    return Observed(c)
