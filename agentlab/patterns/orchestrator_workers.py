"""
Pattern 4 — ORCHESTRATOR-WORKERS (workflow)  |  منسّق + عمّال

إيه هو؟  موديل "orchestrator" بيحلل المهمة ويقرر ديناميكيا إيه المهام الفرعية (عددها وشكلها مش معروف مسبقا)،
         "workers" بينفذوها (بالتوازي)، وبعدين "synthesizer" بيدمج النتايج في إجابة واحدة.
امتى؟    المهمة معقدة ومش قادر تتنبأ بالخطوات (تعديل كود في ملفات كتير، بحث متعدد المصادر، تقرير عن موضوع واسع).
عيبه؟    أغلى وأبطأ. الـ orchestrator ممكن يعمل تقسيم وحش أو يطلّع مهام كتير → لازم سقف (max_subtasks) وتحقق.
الفرق عن Sectioning: التقسيم هنا ناتج الموديل (ديناميكي) مش مكتوب في الكود.
الفرق عن Plan-and-Execute: هنا المهام مستقلة ومتوازية؛ الـ plan-execute خطوات متتابعة كل واحدة بتعتمد على اللي قبلها.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..llm.base import LLMClient, ask
from ..observability import tracer
from ..parallel import parallel_map
from ..structured import structured_call
from ..types import LLMRequest

SUBTASK_SCHEMA = {
    "type": "object", "required": ["subtasks"],
    "properties": {"subtasks": {"type": "array", "minItems": 1, "maxItems": 6, "items": {
        "type": "object", "required": ["title", "instruction"],
        "properties": {"title": {"type": "string", "maxLength": 80}, "instruction": {"type": "string"}}}}}}


@dataclass
class OrchestratorResult:
    answer: str
    subtasks: list[dict]
    failed: list[str]


class OrchestratorWorkers:
    def __init__(self, llm: LLMClient, max_subtasks: int = 4, max_workers: int = 4,
                 smart_model: str | None = None, fast_model: str | None = None):
        self.llm, self.max_subtasks, self.max_workers = llm, max_subtasks, max_workers
        self.smart, self.fast = smart_model, fast_model

    def run(self, task: str) -> OrchestratorResult:
        with tracer.span("pattern:orchestrator_workers"):
            plan = structured_call(self.llm, LLMRequest(
                system=f"You are an orchestrator. Break the task into at most {self.max_subtasks} INDEPENDENT subtasks. "
                       'Reply ONLY JSON: {"subtasks":[{"title":..., "instruction":...}]}',
                messages=[{"role": "user", "content": task}], purpose="orch.plan", model=self.smart), SUBTASK_SCHEMA)
            subtasks = plan["subtasks"][: self.max_subtasks]
            outs = parallel_map(
                lambda st: ask(self.llm, "orch.worker", f"Overall goal: {task}\nYour subtask: {st['title']}\n"
                                                         f"{st['instruction']}", model=self.fast),
                subtasks, max_workers=self.max_workers, timeout=120)
            ok = [(s, o.value) for s, o in zip(subtasks, outs) if o.ok]
            failed = [s["title"] for s, o in zip(subtasks, outs) if not o.ok]
            if not ok:
                return OrchestratorResult("All workers failed.", subtasks, failed)
            material = "\n\n".join(f"### {s['title']}\n{v}" for s, v in ok)
            note = f"\n(Note: these subtasks failed and are missing: {failed})" if failed else ""
            answer = ask(self.llm, "orch.synth", f"Task: {task}\n\nWorker results:\n{material}{note}\n\n"
                                                 "Synthesize one coherent answer.", model=self.smart)
        return OrchestratorResult(answer, subtasks, failed)
