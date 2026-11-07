"""
types.py — الأنواع الأساسية اللي كل المشروع بيتكلم بيها.

بنستخدم نفس شكل الرسايل بتاع Anthropic Messages API (blocks: text / tool_use / tool_result)
علشان مفيش طبقة ترجمة زيادة، ولو غيرت provider تكتب client جديد بس.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, o: "Usage") -> "Usage":
        return Usage(self.input_tokens + o.input_tokens, self.output_tokens + o.output_tokens)

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: dict


@dataclass
class LLMResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    cached: bool = False

    @property
    def content(self) -> list[dict]:
        """الـ blocks بالشكل اللي بيترجع للـ history كـ assistant message."""
        blocks: list[dict] = []
        if self.text:
            blocks.append({"type": "text", "text": self.text})
        for c in self.tool_calls:
            blocks.append({"type": "tool_use", "id": c.id, "name": c.name, "input": c.input})
        return blocks


@dataclass
class LLMRequest:
    messages: list[dict]
    system: str = ""
    tools: list[dict] | None = None
    tool_choice: str | None = None          # None=auto | "none" | "any"
    max_tokens: int = 1024
    temperature: float = 0.0
    purpose: str = "generic"                # اسم الغرض: للـ tracing + الـ metrics + الـ mock
    model: str | None = None
    stop_sequences: list[str] | None = None

    @property
    def last_user_text(self) -> str:
        for m in reversed(self.messages):
            if m["role"] != "user":
                continue
            return text_of(m["content"])
        return ""

    def cache_key(self) -> str:
        blob = json.dumps(
            [self.messages, self.system, self.tools, self.tool_choice, self.max_tokens,
             self.temperature, self.model, self.stop_sequences],
            sort_keys=True, default=str,
        )
        return hashlib.sha256(blob.encode()).hexdigest()


def text_of(content: Any) -> str:
    """بيطلّع النص من content سواء string أو list of blocks (من غير tool_result)."""
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") for b in content if b.get("type") == "text")
