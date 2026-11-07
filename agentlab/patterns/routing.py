"""
Pattern 2 — ROUTING (workflow)  |  توجيه

إيه هو؟  classifier (غالبا موديل رخيص وسريع) بيقرر الطلب يروح لأنهي handler متخصص
         (prompt مختلف / موديل مختلف / agent مختلف).
امتى؟    فيه أنواع طلبات متميزة والمعالجة المناسبة لكل نوع مختلفة (دعم فني / فواتير / عام)،
         أو عايز توفّر فلوس: الطلبات السهلة للموديل الصغير والصعبة للكبير.
عيبه؟    غلطة الـ classifier بتودّي الطلب للمكان الغلط. علاجها: confidence threshold + fallback route
         + قياس دقة الـ router على dataset.
الفرق عن الـ chaining: الاختيار بين مسارات، مش خطوات ورا بعض.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ..errors import StructuredOutputError
from ..llm.base import LLMClient, ask
from ..observability import tracer
from ..structured import structured_call
from ..types import LLMRequest


@dataclass
class Route:
    name: str
    description: str
    handler: Callable[[str], str]


@dataclass
class RouteResult:
    route: str
    answer: str
    confidence: float
    fell_back: bool
    reason: str = ""


class Router:
    def __init__(self, llm: LLMClient, routes: list[Route], fallback: str, min_confidence: float = 0.6,
                 model: str | None = None, purpose: str = "route.classify"):
        self.llm, self.routes = llm, {r.name: r for r in routes}
        assert fallback in self.routes, "fallback must be one of the routes"
        self.fallback, self.min_confidence, self.model, self.purpose = fallback, min_confidence, model, purpose

    def classify(self, text: str) -> tuple[str, float, str]:
        menu = "\n".join(f"- {r.name}: {r.description}" for r in self.routes.values())
        schema = {"type": "object", "required": ["route", "confidence"],
                  "properties": {"route": {"type": "string", "enum": list(self.routes)},
                                 "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                                 "reason": {"type": "string"}}}
        req = LLMRequest(
            system="You are a request router. Reply with ONLY JSON: "
                   '{"route": <name>, "confidence": <0..1>, "reason": <short>}.',
            messages=[{"role": "user", "content": f"Routes:\n{menu}\n\nRequest:\n{text}"}],
            purpose=self.purpose, model=self.model, max_tokens=200)
        try:
            d = structured_call(self.llm, req, schema)
        except StructuredOutputError:
            return self.fallback, 0.0, "router output invalid"
        return d["route"], float(d["confidence"]), d.get("reason", "")

    def run(self, text: str) -> RouteResult:
        with tracer.span("pattern:routing") as sp:
            route, conf, reason = self.classify(text)
            fell = conf < self.min_confidence
            if fell:
                route = self.fallback
            sp.attrs.update(route=route, score=round(conf, 2))
            with tracer.span(f"route:{route}"):
                answer = self.routes[route].handler(text)
        return RouteResult(route, answer, conf, fell, reason)


def support_router(llm: LLMClient, smart: str | None = None, fast: str | None = None) -> Router:
    def mk(name: str, system: str, model: str | None) -> Callable[[str], str]:
        return lambda q: ask(llm, f"route.{name}", q, system=system, model=model)

    return Router(llm, [
        Route("billing", "payments, invoices, refunds, charges", mk("billing", "You are a careful billing specialist.", smart)),
        Route("technical", "bugs, errors, crashes, how-to for the product", mk("technical", "You are a senior support engineer.", smart)),
        Route("general", "everything else, greetings, small talk", mk("general", "You are a friendly assistant. Be brief.", fast)),
    ], fallback="general", model=fast)
