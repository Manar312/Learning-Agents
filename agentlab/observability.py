"""
observability.py — الـ logging + الـ tracing + الـ metrics.

أهم حاجة في الـ production agents: تعرف الـ agent عمل إيه بالظبط، وكلّفك كام.
- Tracer : شجرة spans (agent > step > llm / tool) — زي OpenTelemetry بس مبسطة. بتتطبع كشجرة وتتكتب JSONL.
- Metrics: عدد الـ calls والتوكنز والـ latency لكل purpose + استخدام الأدوات.
- JSON logging: log سطر واحد JSON مناسب لأي log aggregator.

ملاحظة threads: contextvars مش بتعدّي لوحدها للـ ThreadPool، فـ parallel.py بيعمل copy_context.
"""
from __future__ import annotations

import contextvars
import json
import logging
import sys
import threading
import time
import uuid
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field

_current_span: contextvars.ContextVar[str | None] = contextvars.ContextVar("span", default=None)


# ---------------------------------------------------------------- logging
class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        d = {"ts": round(record.created, 3), "level": record.levelname,
             "logger": record.name, "msg": record.getMessage(), "span": _current_span.get()}
        d.update(getattr(record, "extra_fields", {}))
        if record.exc_info:
            d["exc"] = self.formatException(record.exc_info)
        return json.dumps(d, ensure_ascii=False)


def setup_logging(level: str = "WARNING") -> logging.Logger:
    lg = logging.getLogger("agentlab")
    lg.setLevel(level.upper())
    if not lg.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(JsonFormatter())
        lg.addHandler(h)
    return lg


log = logging.getLogger("agentlab")


# ---------------------------------------------------------------- tracing
@dataclass
class Span:
    id: str
    parent_id: str | None
    name: str
    start: float
    end: float | None = None
    attrs: dict = field(default_factory=dict)
    status: str = "ok"
    error: str | None = None

    @property
    def ms(self) -> float:
        return ((self.end or time.perf_counter()) - self.start) * 1000


class Tracer:
    def __init__(self) -> None:
        self.spans: list[Span] = []
        self._lock = threading.Lock()
        self.sink_path: str | None = None

    @contextmanager
    def span(self, name: str, **attrs):
        sp = Span(uuid.uuid4().hex[:8], _current_span.get(), name, time.perf_counter(), attrs=dict(attrs))
        with self._lock:
            self.spans.append(sp)
        token = _current_span.set(sp.id)
        try:
            yield sp
        except BaseException as e:
            sp.status, sp.error = "error", f"{type(e).__name__}: {e}"
            raise
        finally:
            sp.end = time.perf_counter()
            _current_span.reset(token)
            self._write(sp)

    def _write(self, sp: Span) -> None:
        if not self.sink_path:
            return
        row = {"id": sp.id, "parent": sp.parent_id, "name": sp.name, "ms": round(sp.ms, 2),
               "status": sp.status, "error": sp.error, "attrs": sp.attrs}
        with self._lock, open(self.sink_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    def tree(self) -> str:
        kids: dict[str | None, list[Span]] = defaultdict(list)
        with self._lock:
            spans = list(self.spans)
        ids = {s.id for s in spans}
        for s in spans:
            kids[s.parent_id if s.parent_id in ids else None].append(s)
        out: list[str] = []

        def walk(pid: str | None, depth: int) -> None:
            for s in kids[pid]:
                extra = " ".join(f"{k}={v}" for k, v in s.attrs.items() if k in
                                 ("tokens_in", "tokens_out", "cached", "n", "route", "iteration", "score"))
                mark = "✗" if s.status == "error" else "•"
                out.append(f"{'  ' * depth}{mark} {s.name}  [{s.ms:.0f}ms] {extra}".rstrip())
                walk(s.id, depth + 1)

        walk(None, 0)
        return "\n".join(out)


# ---------------------------------------------------------------- metrics
class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.by_purpose: dict[str, dict] = defaultdict(
            lambda: {"calls": 0, "cached": 0, "in": 0, "out": 0, "latency_ms": 0.0})
        self.tools: Counter = Counter()
        self.tool_errors: Counter = Counter()

    def record_llm(self, purpose: str, tokens_in: int, tokens_out: int, latency_ms: float, cached: bool) -> None:
        with self._lock:
            m = self.by_purpose[purpose]
            m["calls"] += 1
            m["cached"] += int(cached)
            m["in"] += tokens_in
            m["out"] += tokens_out
            m["latency_ms"] += latency_ms

    def record_tool(self, name: str, ok: bool) -> None:
        with self._lock:
            self.tools[name] += 1
            if not ok:
                self.tool_errors[name] += 1

    def totals(self) -> dict:
        with self._lock:
            return {"calls": sum(m["calls"] for m in self.by_purpose.values()),
                    "cached": sum(m["cached"] for m in self.by_purpose.values()),
                    "in": sum(m["in"] for m in self.by_purpose.values()),
                    "out": sum(m["out"] for m in self.by_purpose.values())}

    def report(self, price_in: float = 0.0, price_out: float = 0.0) -> str:
        t = self.totals()
        lines = [f"LLM calls={t['calls']} (cached={t['cached']})  tokens in={t['in']} out={t['out']}"]
        if price_in or price_out:
            cost = t["in"] / 1e6 * price_in + t["out"] / 1e6 * price_out
            lines[0] += f"  est.cost=${cost:.4f}"
        with self._lock:
            for p, m in sorted(self.by_purpose.items()):
                lines.append(f"  {p:<28} calls={m['calls']:<3} in={m['in']:<6} out={m['out']:<6} {m['latency_ms']:.0f}ms")
            if self.tools:
                lines.append("tools: " + ", ".join(
                    f"{k}×{v}" + (f"(err {self.tool_errors[k]})" if self.tool_errors[k] else "")
                    for k, v in self.tools.items()))
        return "\n".join(lines)


tracer = Tracer()
metrics = Metrics()


def reset_observability(trace_file: str | None = None) -> None:
    tracer.spans.clear()
    metrics.__init__()
    tracer.sink_path = trace_file
