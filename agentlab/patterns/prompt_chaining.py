"""
Pattern 1 — PROMPT CHAINING (workflow)  |  سلسلة prompts

إيه هو؟  بنقسّم المهمة لخطوات ثابتة ورا بعض؛ ناتج كل خطوة هو input اللي بعدها.
         بين الخطوات بنحط "gate" = تحقق برمجي (مش LLM) يوقف السلسلة بدري لو الناتج وحش.
امتى؟    المهمة بتتقسم بسهولة لخطوات معروفة مسبقا، وعايز دقة أعلى مقابل latency أكتر
         (مثلا: outline → draft → polish، أو extract → validate → format).
عيبه؟    ثابت: مش بيتأقلم لو المهمة محتاجة مسار مختلف. ولو خطوة فشلت كل اللي بعدها يتأثر.
الفرق عن الـ agent: المسار هنا بيحدده الكود، مش الموديل.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from ..errors import ChainGateFailed
from ..llm.base import LLMClient, ask
from ..observability import tracer

Gate = Callable[[str], "str | None"]     # بيرجّع None لو تمام، أو رسالة الخطأ


def render(template: str, **vars: str) -> str:
    for k, v in vars.items():
        template = template.replace("{" + k + "}", v)
    return template


@dataclass
class ChainStep:
    name: str
    prompt: str                       # بيدعم {input} و {previous}
    system: str = ""
    gate: Gate | None = None
    model: str | None = None


@dataclass
class ChainResult:
    output: str
    outputs: dict[str, str] = field(default_factory=dict)


class PromptChain:
    def __init__(self, llm: LLMClient, steps: list[ChainStep], gate_retries: int = 1):
        self.llm, self.steps, self.gate_retries = llm, steps, gate_retries

    def run(self, user_input: str) -> ChainResult:
        prev, outputs = "", {}
        with tracer.span("pattern:prompt_chaining"):
            for step in self.steps:
                prompt = render(step.prompt, input=user_input, previous=prev)
                for attempt in range(self.gate_retries + 1):
                    with tracer.span(f"step:{step.name}", n=attempt + 1):
                        out = ask(self.llm, f"chain.{step.name}", prompt, system=step.system, model=step.model)
                    err = step.gate(out) if step.gate else None
                    if err is None:
                        break
                    prompt += f"\n\nYour previous answer failed validation: {err}. Fix it."
                else:
                    raise ChainGateFailed(f"step '{step.name}' failed gate: {err}")
                outputs[step.name], prev = out, out
        return ChainResult(prev, outputs)


def _outline_gate(text: str) -> str | None:
    n = sum(1 for ln in text.splitlines() if ln.strip()[:2].rstrip(".").isdigit())
    return None if n >= 3 else f"outline must have at least 3 numbered sections (found {n})"


def blog_chain(llm: LLMClient, fast_model: str | None = None) -> PromptChain:
    return PromptChain(llm, [
        ChainStep("outline", "Write a numbered outline (3-5 sections) for a short article about: {input}",
                  gate=_outline_gate, model=fast_model),
        ChainStep("draft", "Write the article following this outline. Topic: {input}\nOutline:\n{previous}"),
        ChainStep("polish", "Edit for clarity and concision. Keep the meaning. Return only the final text.\n\n{previous}",
                  model=fast_model),
    ])
