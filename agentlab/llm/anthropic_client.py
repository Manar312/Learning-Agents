"""
llm/anthropic_client.py — client حقيقي لـ Anthropic Messages API بـ urllib بس (من غير SDK / frameworks).

بيعمل: بناء الـ request، parse للـ content blocks (text / tool_use)، وتصنيف الأخطاء:
  429 / 408 / 409 / 5xx / network → RetryableLLMError (الـ retry middleware هيتعامل معاها)
  باقي 4xx → LLMError (غلطة عندنا، متتعيدش)
"""
from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request

from ..errors import LLMError, RetryableLLMError
from ..types import LLMRequest, LLMResponse, ToolCall, Usage

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"


class AnthropicClient:
    def __init__(self, api_key: str, default_model: str, timeout_s: float = 60.0, url: str = API_URL):
        if not api_key:
            raise LLMError("ANTHROPIC_API_KEY is not set")
        self.api_key, self.default_model, self.timeout_s, self.url = api_key, default_model, timeout_s, url

    def _body(self, req: LLMRequest) -> dict:
        body: dict = {"model": req.model or self.default_model, "max_tokens": req.max_tokens,
                      "messages": req.messages, "temperature": req.temperature}
        if req.system:
            body["system"] = req.system
        if req.tools:
            body["tools"] = req.tools
            if req.tool_choice:
                body["tool_choice"] = {"type": req.tool_choice}
        if req.stop_sequences:
            body["stop_sequences"] = req.stop_sequences
        return body

    def complete(self, req: LLMRequest) -> LLMResponse:
        http = urllib.request.Request(
            self.url, data=json.dumps(self._body(req)).encode(), method="POST",
            headers={"content-type": "application/json", "x-api-key": self.api_key,
                     "anthropic-version": API_VERSION})
        try:
            with urllib.request.urlopen(http, timeout=self.timeout_s) as r:
                payload = json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            retry_after = e.headers.get("retry-after") if e.headers else None
            if e.code in (408, 409, 429) or e.code >= 500:
                raise RetryableLLMError(f"HTTP {e.code}: {detail}",
                                        float(retry_after) if retry_after else None) from e
            raise LLMError(f"HTTP {e.code}: {detail}") from e
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as e:
            raise RetryableLLMError(f"network error: {e}") from e
        return self._parse(payload)

    @staticmethod
    def _parse(p: dict) -> LLMResponse:
        text, calls = [], []
        for b in p.get("content", []):
            if b["type"] == "text":
                text.append(b["text"])
            elif b["type"] == "tool_use":
                calls.append(ToolCall(b["id"], b["name"], b.get("input", {})))
        u = p.get("usage", {})
        return LLMResponse("".join(text), calls, p.get("stop_reason", ""),
                           Usage(u.get("input_tokens", 0), u.get("output_tokens", 0)), p.get("model", ""))
