"""
Pattern 9 — MULTI-AGENT (Supervisor)  |  مشرف + متخصصين

إيه هو؟  "supervisor" بيشوف المهمة + اللوحة المشتركة (blackboard = نواتج الكل لحد دلوقتي) ويقرر مين المتخصص
         الجاي (researcher / writer / reviewer ...) وبيدّيله تعليمة، لحد ما يقول FINISH.
         كل متخصص عنده system prompt وأدواته الخاصة (least privilege).
امتى؟    لما الأدوار مختلفة جدا (أدوات + تعليمات + أحيانا موديلات مختلفة) وعايز تعزل الـ context لكل دور.
عيبه؟    أغلى وأصعب في الـ debug (مين غلط؟). الـ supervisor ممكن يلف في دايرة → max_turns + منع اختيار agent غير موجود.
         قاعدة عملية: ابدأ بـ agent واحد بأدوات كتير؛ اقسم لـ multi-agent لما تثبت إن ده بيفرق بالقياس.
أنماط تانية قريبة (مش هنا): Handoff/Swarm (الـ agent بيسلّم لـ agent تاني مباشرة)، Debate (agents بيتناقشوا)، Hierarchical (supervisors متداخلين).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..llm.base import LLMClient, ask
from ..observability import tracer
from ..structured import structured_call
from ..tools import ToolRegistry
from ..types import LLMRequest
from .react import ReActAgent


@dataclass
class Specialist:
    name: str
    description: str
    system: str
    tools: ToolRegistry | None = None
    model: str | None = None


@dataclass
class SupervisorResult:
    answer: str
    board: list[tuple[str, str]] = field(default_factory=list)
    turns: int = 0
    finished: bool = True


class Supervisor:
    def __init__(self, llm: LLMClient, specialists: list[Specialist], max_turns: int = 6, model: str | None = None):
        self.llm, self.specs = llm, {s.name: s for s in specialists}
        self.max_turns, self.model = max_turns, model

    def _decide(self, task: str, board: list[tuple[str, str]]) -> dict:
        team = "\n".join(f"- {s.name}: {s.description}" for s in self.specs.values())
        work = "\n\n".join(f"### {a} output\n{o}" for a, o in board) or "(nothing yet)"
        schema = {"type": "object", "required": ["next"], "properties": {
            "next": {"type": "string", "enum": list(self.specs) + ["FINISH"]},
            "instruction": {"type": "string"}, "answer": {"type": "string"}}}
        return structured_call(self.llm, LLMRequest(
            system="You are a supervisor coordinating specialists. Pick the next specialist and give a precise "
                   'instruction, or FINISH with the final answer. Reply ONLY JSON: {"next":..., "instruction":..., "answer":...}',
            messages=[{"role": "user", "content": f"Team:\n{team}\n\nTask: {task}\n\nWork so far:\n{work}"}],
            purpose="multi.supervisor", model=self.model, max_tokens=400), schema)

    def _run_specialist(self, spec: Specialist, task: str, instruction: str, board: list[tuple[str, str]]) -> str:
        ctx = "\n\n".join(f"[{a}]\n{o}" for a, o in board)
        prompt = f"Overall task: {task}\n\nShared work so far:\n{ctx or '(none)'}\n\nYour instruction: {instruction}"
        if spec.tools:
            return ReActAgent(self.llm, spec.tools, system=spec.system, name=f"agent.{spec.name}",
                              model=spec.model).run(prompt).answer
        return ask(self.llm, f"multi.agent.{spec.name}", prompt, system=spec.system, model=spec.model)

    def run(self, task: str) -> SupervisorResult:
        board: list[tuple[str, str]] = []
        with tracer.span("pattern:multi_agent_supervisor"):
            for turn in range(1, self.max_turns + 1):
                d = self._decide(task, board)
                if d["next"] == "FINISH":
                    return SupervisorResult(d.get("answer") or (board[-1][1] if board else ""), board, turn - 1)
                spec = self.specs[d["next"]]
                with tracer.span(f"specialist:{spec.name}", n=turn):
                    board.append((spec.name, self._run_specialist(spec, task, d.get("instruction", ""), board)))
        return SupervisorResult(board[-1][1] if board else "", board, self.max_turns, finished=False)
