"""
Pattern 3 — PARALLELIZATION (workflow)  |  تنفيذ متوازي، وليه نوعين

إيه هو؟  بنشغّل أكتر من LLM call في نفس الوقت:
  (أ) SECTIONING : مهام مستقلة مختلفة بالتوازي (مراجعة أمان + أداء + ستايل) ثم دمج النتايج.
  (ب) VOTING     : نفس المهمة N مرة بـ temperature>0 ونأخد الأغلبية (self-consistency).
                   لو الاتفاق ضعيف → مش بنخمّن، بنصعّد لإنسان / موديل أقوى.
امتى؟    (أ) لما المهام مستقلة وعايز تقلل الـ latency أو تركّز كل call على جانب واحد.
         (ب) لما القرار حساس (moderation / classification) وعايز ثقة أعلى.
عيبه؟    بيزوّد التكلفة (N مرة). والـ rate limits → لازم concurrency limit. والـ voting ملوش معنى لو الإجابات مش قابلة للمقارنة.
الفرق عن Orchestrator-Workers: هنا المهام معروفة مسبقا، هناك الموديل هو اللي بيحدد المهام ديناميكيا.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable

from ..llm.base import LLMClient, ask
from ..observability import tracer
from ..parallel import Outcome, parallel_map


def sectioning(llm: LLMClient, tasks: dict[str, str], *, system: str = "", max_workers: int = 4,
               timeout: float | None = 60, model: str | None = None) -> dict[str, Outcome]:
    names = list(tasks)
    with tracer.span("pattern:parallel_sectioning", n=len(names)):
        outs = parallel_map(lambda n: ask(llm, f"parallel.section.{n}", tasks[n], system=system, model=model),
                            names, max_workers=max_workers, timeout=timeout)
    return dict(zip(names, outs))


@dataclass
class VoteResult:
    winner: str | None
    counts: dict[str, int]
    agreement: float
    needs_escalation: bool


def voting(llm: LLMClient, prompt: str, *, n: int = 5, parse: Callable[[str], str] = lambda s: s.strip().lower(),
           temperature: float = 0.8, min_agreement: float = 0.6, system: str = "", model: str | None = None,
           max_workers: int = 5) -> VoteResult:
    with tracer.span("pattern:parallel_voting", n=n):
        outs = parallel_map(lambda _: parse(ask(llm, "parallel.vote", prompt, system=system, model=model,
                                                temperature=temperature, max_tokens=50)),
                            list(range(n)), max_workers=max_workers)
    votes = [o.value for o in outs if o.ok]
    if not votes:
        return VoteResult(None, {}, 0.0, True)
    counts = Counter(votes)
    winner, top = counts.most_common(1)[0]
    agreement = top / len(votes)
    esc = agreement < min_agreement or len(votes) < (n + 1) // 2      # كفاية votes نجحت؟
    return VoteResult(None if esc else winner, dict(counts), agreement, esc)


def parallel_code_review(llm: LLMClient, code: str, fast_model: str | None = None) -> str:
    aspects = {"security": "security vulnerabilities", "performance": "performance problems",
               "style": "readability and style issues"}
    tasks = {a: f"Review this code ONLY for {d}. Be concise.\n\n{code}" for a, d in aspects.items()}
    results = sectioning(llm, tasks, model=fast_model)
    parts = [f"## {a}\n{o.value if o.ok else f'(failed: {o.error})'}" for a, o in results.items()]
    return ask(llm, "parallel.aggregate", "Merge these reviews into one prioritized list:\n\n" + "\n\n".join(parts))
