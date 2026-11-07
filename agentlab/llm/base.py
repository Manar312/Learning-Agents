"""
llm/base.py — الـ interface الوحيد اللي باقي المشروع بيعرفه عن الـ LLM.

أي حاجة عندها method اسمها complete(LLMRequest) -> LLMResponse تبقى LLM client.
ده بيخلّينا نبدّل بين: client حقيقي / mock / middleware (retry, cache...) من غير ما نلمس الـ patterns.
(Dependency Inversion: الـ patterns بتعتمد على الـ protocol مش على provider معين.)
"""
from __future__ import annotations

from typing import Protocol

from ..types import LLMRequest, LLMResponse


class LLMClient(Protocol):
    def complete(self, req: LLMRequest) -> LLMResponse: ...


def ask(llm: LLMClient, purpose: str, prompt: str, *, system: str = "", model: str | None = None,
        temperature: float = 0.0, max_tokens: int = 1024) -> str:
    """اختصار لأبسط حالة: prompt واحد → نص واحد."""
    return llm.complete(LLMRequest(messages=[{"role": "user", "content": prompt}], system=system,
                                   purpose=purpose, model=model, temperature=temperature,
                                   max_tokens=max_tokens)).text
