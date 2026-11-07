"""
pipeline.py — "الـ Assistant" الكامل: كل الأنماط متركّبة زي نظام production حقيقي.

  طلب المستخدم
     ↓ RateLimiter           (حماية من الإغراق)
     ↓ InputGuard            (طول + injection + تنضيف)
     ↓ Router (موديل رخيص)    → اختيار المسار:
          ├─ tools    → ReActAgent                      (حسابات / وقت / أدوات)
          ├─ kb       → AgenticRAG                      (أسئلة على معرفة الشركة، بمصادر)
          ├─ complex  → PlanAndExecute                  (مهام متعددة الخطوات)
          └─ chat     → رد مباشر خفيف
     ↓ OutputGuard           (redact PII + حد طول)
     ↓ Tracing + Metrics + Budget (على مستوى الـ LLM client)
ده بيوضّح إن الأنماط مش بدائل لبعض: في الواقع بتتركّب (Router بيوزّع، وكل مسار بنمط مختلف).
"""
from __future__ import annotations

from dataclasses import dataclass

from .errors import AgentLabError, BudgetExceeded, GuardrailViolation
from .guardrails import InputGuard, OutputGuard, RateLimiter
from .llm.base import LLMClient, ask
from .observability import log, tracer
from .patterns.agentic_rag import AgenticRAG
from .patterns.plan_execute import PlanAndExecute
from .patterns.react import ReActAgent
from .patterns.routing import Route, Router
from .retrieval import TfidfIndex
from .tools import Approver, default_registry


@dataclass
class Reply:
    text: str
    route: str = ""
    ok: bool = True
    notes: dict | None = None


class Assistant:
    def __init__(self, llm: LLMClient, index: TfidfIndex, *, smart: str | None = None, fast: str | None = None,
                 notes_dir: str = "notes", approver: Approver | None = None, limiter: RateLimiter | None = None):
        self.in_guard, self.out_guard = InputGuard(), OutputGuard()
        self.limiter = limiter or RateLimiter(capacity=20, rate_per_s=1)
        tools = default_registry(index, notes_dir)
        react = ReActAgent(llm, tools, approver=approver, model=smart, name="react")
        rag = AgenticRAG(llm, index, smart_model=smart, fast_model=fast)
        plan = PlanAndExecute(llm, tools, approver=approver, smart_model=smart, fast_model=fast)
        self.router = Router(llm, [
            Route("tools", "math, current time, saving notes: needs tools", lambda q: react.run(q).answer),
            Route("kb", "questions about company policies, products, shipping, refunds, security",
                  lambda q: rag.run(q).answer),
            Route("complex", "multi-step tasks that combine several actions", lambda q: plan.run(q).answer),
            Route("chat", "greetings and casual conversation", lambda q: ask(llm, "pipeline.chat", q, model=fast)),
        ], fallback="chat", model=fast, purpose="pipeline.route")

    def handle(self, user_text: str, user_id: str = "anon") -> Reply:
        with tracer.span("assistant.handle"):
            if not self.limiter.allow(user_id):
                return Reply("Too many requests, please slow down.", ok=False)
            try:
                clean = self.in_guard.check(user_text)
                res = self.router.run(clean)
                text, report = self.out_guard.check(res.answer)
                return Reply(text, res.route, True, report or None)
            except GuardrailViolation as e:
                log.warning("input blocked: %s", e)
                return Reply(f"Request blocked: {e}", ok=False)
            except BudgetExceeded as e:
                return Reply(f"Budget limit reached: {e}", ok=False)
            except AgentLabError as e:
                log.error("assistant failure: %s", e)
                return Reply("Sorry, something went wrong on our side. Please try again.", ok=False)
