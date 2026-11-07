"""
llm/mock.py — LLM مزيّف deterministic للتجارب والاختبارات (من غير API key ولا فلوس).

MockLLM بيختار handler بالـ purpose (بيدعم wildcards زي "*.main"). كل handler بياخد LLMRequest
ويرجّع string أو LLMResponse. بنستخدمه في الاختبارات علشان نتأكد إن منطق الـ pattern نفسه سليم
(الـ loops، الـ gates، الـ parsing، الـ error handling) من غير ما نعتمد على سلوك موديل حقيقي.
"""
from __future__ import annotations

import fnmatch
import itertools
import threading
from typing import Callable

from ..types import LLMRequest, LLMResponse, ToolCall, Usage

Handler = Callable[[LLMRequest], "str | LLMResponse"]
_ids = itertools.count(1)


def tool_use(*calls: tuple[str, dict], text: str = "") -> LLMResponse:
    return LLMResponse(text=text, stop_reason="tool_use",
                       tool_calls=[ToolCall(f"toolu_{next(_ids)}", n, i) for n, i in calls])


class MockLLM:
    def __init__(self, handlers: dict[str, Handler], model: str = "mock-1"):
        self.handlers, self.model = handlers, model
        self.calls: list[LLMRequest] = []
        self._lock = threading.Lock()

    def complete(self, req: LLMRequest) -> LLMResponse:
        with self._lock:
            self.calls.append(req)
        for pattern, h in self.handlers.items():
            if fnmatch.fnmatch(req.purpose, pattern):
                out = h(req)
                break
        else:
            raise KeyError(f"MockLLM: no handler for purpose={req.purpose!r}")
        resp = out if isinstance(out, LLMResponse) else LLMResponse(text=out)
        if not resp.usage.total:
            n_in = sum(len(str(m["content"])) for m in req.messages) // 4 + len(req.system) // 4
            resp.usage = Usage(n_in, max(1, len(resp.text) // 4 + 10 * len(resp.tool_calls)))
        resp.model = self.model
        return resp

    def purposes(self) -> list[str]:
        return [c.purpose for c in self.calls]
