"""
Pattern 5 — EVALUATOR-OPTIMIZER (workflow)  |  مولّد + حكم في loop

إيه هو؟  موديل "generator" بيكتب، وموديل (أو prompt) "evaluator" بيقيّم بحسب rubric ويرجّع score + feedback
         قابل للتنفيذ، والـ generator بيحسّن. بنكرر لحد ما الـ score يعدّي الـ threshold أو نوصل max_iterations.
امتى؟    فيه معيار جودة واضح ومقدور تقيّمه (ترجمة أدبية، كود، نص تسويقي بشروط)، والتحسين المتكرر بيفرق.
عيبه؟    تكلفة × عدد الدورات. الـ judge ممكن يكون متحيّز أو متساهل → اختبره على أمثلة. ولازم نحتفظ بأحسن نسخة
         (مش آخر نسخة) لأن التحسين مش دايما بيزيد.
الفرق عن Reflection/Reflexion: هنا الحكم منفصل ومعاه rubric؛ الـ Reflexion بياخد feedback من البيئة (tests).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..llm.base import LLMClient, ask
from ..observability import tracer
from ..structured import structured_call
from ..types import LLMRequest

EVAL_SCHEMA = {"type": "object", "required": ["score", "feedback"],
               "properties": {"score": {"type": "number", "minimum": 0, "maximum": 10},
                              "feedback": {"type": "string"}}}


@dataclass
class Iteration:
    draft: str
    score: float
    feedback: str


@dataclass
class EvalOptResult:
    best: str
    best_score: float
    passed: bool
    history: list[Iteration] = field(default_factory=list)


class EvaluatorOptimizer:
    def __init__(self, llm: LLMClient, rubric: str, threshold: float = 8.0, max_iterations: int = 3,
                 gen_model: str | None = None, judge_model: str | None = None):
        self.llm, self.rubric, self.threshold, self.max_iterations = llm, rubric, threshold, max_iterations
        self.gen_model, self.judge_model = gen_model, judge_model

    def _evaluate(self, task: str, draft: str) -> tuple[float, str]:
        d = structured_call(self.llm, LLMRequest(
            system='You are a strict evaluator. Reply ONLY JSON: {"score": 0-10, "feedback": "specific, actionable"}.',
            messages=[{"role": "user", "content": f"Task: {task}\nRubric: {self.rubric}\n\nCandidate:\n{draft}"}],
            purpose="evalopt.evaluate", model=self.judge_model, max_tokens=300), EVAL_SCHEMA)
        return float(d["score"]), d["feedback"]

    def run(self, task: str) -> EvalOptResult:
        hist: list[Iteration] = []
        feedback = ""
        with tracer.span("pattern:evaluator_optimizer"):
            for i in range(1, self.max_iterations + 1):
                with tracer.span("iteration", iteration=i) as sp:
                    prompt = task if not hist else (f"{task}\n\nPrevious attempt:\n{hist[-1].draft}\n\n"
                                                    f"FEEDBACK to address:\n{feedback}\nWrite an improved version.")
                    draft = ask(self.llm, "evalopt.generate", prompt, model=self.gen_model)
                    score, feedback = self._evaluate(task, draft)
                    sp.attrs["score"] = score
                hist.append(Iteration(draft, score, feedback))
                if score >= self.threshold:
                    break
        best = max(hist, key=lambda h: h.score)
        return EvalOptResult(best.draft, best.score, best.score >= self.threshold, hist)
