"""
Pattern 7 — PLAN-AND-EXECUTE (agent)  |  خطّط الأول وبعدين نفّذ

إيه هو؟  "planner" بيكتب خطة بخطوات مرتبة مرة واحدة، و"executor" (ReAct صغير) بينفذ كل خطوة بالأدوات،
         ولو خطوة فشلت بنعمل "replan" للخطوات المتبقية. في الآخر synthesizer بيجمّع.
امتى؟    مهام طويلة متعددة الخطوات ومعتمدة على بعض؛ التخطيط المسبق بيقلل التخبّط ويخلّي الـ executor ياخد
         context صغير (خطوة واحدة بس) فيبقى أرخص وأدق من ReAct واحد طويل.
عيبه؟    الخطة ممكن تبقى غلط من البداية؛ علشان كده الـ replan ضروري. وفيه overhead للتخطيط في المهام البسيطة.
الفرق عن ReAct: ReAct بيقرر الخطوة الجاية وهو ماشي؛ هنا الخطة معروفة قدام وبتتراجع عند الفشل بس.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..errors import AgentLabError
from ..llm.base import LLMClient, ask
from ..observability import tracer
from ..structured import structured_call
from ..tools import Approver, ToolRegistry
from ..types import LLMRequest
from .react import ReActAgent

PLAN_SCHEMA = {"type": "object", "required": ["steps"], "properties": {"steps": {
    "type": "array", "minItems": 1, "maxItems": 8,
    "items": {"type": "object", "required": ["goal"], "properties": {"goal": {"type": "string"}}}}}}


@dataclass
class PlanStep:
    id: int
    goal: str
    result: str = ""
    status: str = "pending"            # pending | done | failed


@dataclass
class PlanResult:
    answer: str
    steps: list[PlanStep]
    replans: int = 0
    ok: bool = True


class PlanAndExecute:
    def __init__(self, llm: LLMClient, tools: ToolRegistry, max_replans: int = 1, executor_steps: int = 5,
                 approver: Approver | None = None, smart_model: str | None = None, fast_model: str | None = None):
        self.llm, self.tools, self.max_replans = llm, tools, max_replans
        self.executor_steps, self.approver = executor_steps, approver
        self.smart, self.fast = smart_model, fast_model

    def _plan(self, purpose: str, content: str) -> list[str]:
        d = structured_call(self.llm, LLMRequest(
            system="You are a planner. Produce a short ordered plan of concrete steps, each doable with the tools: "
                   f"{self.tools.names()}. Reply ONLY JSON: " + '{"steps":[{"goal":"..."}]}',
            messages=[{"role": "user", "content": content}], purpose=purpose, model=self.smart), PLAN_SCHEMA)
        return [s["goal"] for s in d["steps"]]

    def run(self, task: str) -> PlanResult:
        with tracer.span("pattern:plan_and_execute"):
            goals = self._plan("plan.make", f"Task: {task}")
            steps = [PlanStep(i + 1, g) for i, g in enumerate(goals)]
            replans, i = 0, 0
            while i < len(steps):
                st = steps[i]
                with tracer.span(f"plan_step:{st.id}"):
                    ctx = "\n".join(f"Step {s.id} ({s.goal}) result: {s.result}" for s in steps[:i])
                    agent = ReActAgent(self.llm, self.tools, name="plan.exec", max_steps=self.executor_steps,
                                       approver=self.approver, model=self.smart)
                    try:
                        r = agent.run(f"Overall task: {task}\nResults so far:\n{ctx or '(none)'}\n\n"
                                      f"Do ONLY this step: {st.goal}")
                        err = None if r.stop_reason == "final" else "step limit reached"
                        st.result = r.answer
                    except AgentLabError as e:
                        err = f"{type(e).__name__}: {e}"
                if err is None:
                    st.status, i = "done", i + 1
                    continue
                st.status, st.result = "failed", err
                if replans >= self.max_replans:
                    return PlanResult(f"Plan failed at step {st.id}: {err}", steps, replans, ok=False)
                replans += 1
                done = steps[:i]
                new = self._plan("plan.replan", f"Task: {task}\nCompleted:\n" +
                                 "\n".join(f"- {s.goal}: {s.result}" for s in done) +
                                 f"\nFailed step: {st.goal}\nError: {err}\nPlan the REMAINING steps differently.")
                steps = done + [PlanStep(len(done) + k + 1, g) for k, g in enumerate(new)]
            material = "\n".join(f"{s.id}. {s.goal} -> {s.result}" for s in steps)
            answer = ask(self.llm, "plan.synth", f"Task: {task}\nExecuted steps:\n{material}\n\nWrite the final answer.",
                         model=self.smart)
        return PlanResult(answer, steps, replans)
