"""
tools.py — نظام الأدوات (Tool registry) اللي الـ agents بتستخدمه.

الأداة = اسم + وصف + JSON schema للـ input + function. الـ registry مسؤول عن كل اللي حوالين التنفيذ:
  • validation للـ args بالـ schema قبل التنفيذ (الموديل ممكن يغلط)
  • approval gate للأدوات الخطيرة (secure default: من غير approver → ممنوع)
  • timeout + عزل الـ exceptions (الغلط يتحوّل لـ tool_result فيه is_error علشان الموديل يصلّح نفسه)
  • truncation للـ output الطويل (حماية الـ context window)
  • read_only=True → آمنة للتشغيل المتوازي، غير كده بتتنفذ ورا بعض
  • tracing + metrics لكل tool call
الرسالة الراجعة للموديل عند الخطأ لازم تكون مفيدة (مثلا: الأدوات المتاحة) علشان يقدر يتصرف.
"""
from __future__ import annotations

import ast
import contextvars
import datetime as dt
import json
import operator as op
import os
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FTimeout
from dataclasses import dataclass
from typing import Any, Callable

from .errors import ToolError
from .guardrails import wrap_untrusted
from .observability import log, metrics, tracer
from .parallel import parallel_map
from .retrieval import TfidfIndex
from .schema import SchemaError, validate
from .types import ToolCall

Approver = Callable[["Tool", dict], bool]
_POOL = ThreadPoolExecutor(max_workers=16, thread_name_prefix="tool")


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    func: Callable[..., Any]
    read_only: bool = True
    requires_approval: bool = False
    timeout_s: float = 10.0
    max_output_chars: int = 4000

    def schema(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}


@dataclass
class ToolResult:
    tool_use_id: str
    content: str
    is_error: bool = False

    def to_block(self) -> dict:
        b = {"type": "tool_result", "tool_use_id": self.tool_use_id, "content": self.content}
        if self.is_error:
            b["is_error"] = True
        return b


class ToolRegistry:
    def __init__(self, tools: list[Tool] | None = None):
        self._tools: dict[str, Tool] = {}
        for t in tools or []:
            self.register(t)

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self._tools.values()]

    def subset(self, names: list[str]) -> "ToolRegistry":
        """least privilege: كل agent ياخد الأدوات اللي محتاجها بس."""
        return ToolRegistry([self._tools[n] for n in names])

    # ------------------------------------------------------------ execution
    def execute(self, call: ToolCall, approver: Approver | None = None) -> ToolResult:
        with tracer.span(f"tool:{call.name}") as sp:
            res = self._execute(call, approver)
            sp.attrs["error"] = res.is_error
            if res.is_error:
                sp.status = "error"
        metrics.record_tool(call.name, not res.is_error)
        return res

    def _execute(self, call: ToolCall, approver: Approver | None) -> ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolResult(call.id, f"Unknown tool '{call.name}'. Available tools: {self.names()}", True)
        try:
            validate(call.input, tool.input_schema, "input")
        except SchemaError as e:
            return ToolResult(call.id, f"Invalid arguments: {e}", True)
        if tool.requires_approval:
            if approver is None or not approver(tool, call.input):
                log.warning("tool denied: %s", tool.name)
                return ToolResult(call.id, f"DENIED: '{tool.name}' requires human approval and it was not granted. "
                                           "Do not retry; tell the user what you could not do.", True)
        ctx = contextvars.copy_context()
        fut = _POOL.submit(ctx.run, lambda: tool.func(**call.input))
        try:
            out = fut.result(timeout=tool.timeout_s)
        except FTimeout:
            return ToolResult(call.id, f"Tool '{tool.name}' timed out after {tool.timeout_s}s", True)
        except Exception as e:  # noqa: BLE001 — أي خطأ في الأداة لازم يرجع للموديل مش يوقع الـ agent
            return ToolResult(call.id, f"{type(e).__name__}: {e}", True)
        text = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False, default=str)
        if len(text) > tool.max_output_chars:
            text = text[: tool.max_output_chars] + f"\n…[truncated {len(text) - tool.max_output_chars} chars]"
        return ToolResult(call.id, text)

    def execute_many(self, calls: list[ToolCall], approver: Approver | None = None) -> list[ToolResult]:
        """الأدوات read-only بتتنفذ بالتوازي؛ لو فيه أداة بتغيّر حاجة بنمشي بالترتيب."""
        if len(calls) > 1 and all((self._tools.get(c.name) or Tool("", "", {}, print)).read_only for c in calls):
            outs = parallel_map(lambda c: self.execute(c, approver), calls, max_workers=len(calls))
            return [o.value if o.ok else ToolResult(c.id, o.error or "error", True) for c, o in zip(calls, outs)]
        return [self.execute(c, approver) for c in calls]


# ====================================================================== built-in tools
_BIN = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv,
        ast.FloorDiv: op.floordiv, ast.Mod: op.mod, ast.Pow: op.pow}
_UN = {ast.USub: op.neg, ast.UAdd: op.pos}


def safe_eval(expr: str) -> float | int:
    """calculator آمن: AST بس (أرقام + عمليات حسابية)، مفيش eval() أبدا."""
    def ev(n: ast.AST):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and (abs(b) > 100 or abs(a) > 1e6):
                raise ToolError("exponent too large")
            return _BIN[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UN:
            return _UN[type(n.op)](ev(n.operand))
        raise ToolError(f"unsupported expression element: {type(n).__name__}")

    if len(expr) > 200:
        raise ToolError("expression too long")
    return ev(ast.parse(expr.replace("^", "**").strip(), mode="eval"))


def calculator_tool() -> Tool:
    return Tool("calculator", "Evaluate an arithmetic expression, e.g. '(12+3)*4'. Supports + - * / // % ** and parentheses.",
                {"type": "object", "properties": {"expression": {"type": "string", "maxLength": 200}},
                 "required": ["expression"], "additionalProperties": False},
                lambda expression: str(safe_eval(expression)))


def time_tool() -> Tool:
    return Tool("get_time", "Get the current date and time in UTC (ISO 8601).",
                {"type": "object", "properties": {}, "additionalProperties": False},
                lambda: dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))


def kb_search_tool(index: TfidfIndex) -> Tool:
    def search(query: str, k: int = 3) -> str:
        hits = index.search(query, k=k)
        if not hits:
            return "No relevant documents found. Try different keywords."
        body = "\n\n".join(f"[{c.ref}] (score {s:.2f})\n{c.text}" for c, s in hits)
        return wrap_untrusted(body, "knowledge_base")     # دفاع ضد indirect prompt injection

    return Tool("search_kb", "Search the company knowledge base. Returns passages with [doc:id#n] references to cite.",
                {"type": "object", "properties": {"query": {"type": "string", "maxLength": 300},
                                                  "k": {"type": "integer", "minimum": 1, "maximum": 5}},
                 "required": ["query"], "additionalProperties": False}, search)


def write_note_tool(notes_dir: str) -> Tool:
    def write(title: str, body: str) -> str:
        os.makedirs(notes_dir, exist_ok=True)
        safe = "".join(ch for ch in title if ch.isalnum() or ch in "-_ ").strip().replace(" ", "_")[:60] or "note"
        path = os.path.join(notes_dir, f"{safe}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(body)
        return f"saved note to {path}"

    return Tool("write_note", "Save a note to disk. Side effect! Requires human approval.",
                {"type": "object", "properties": {"title": {"type": "string", "maxLength": 80},
                                                  "body": {"type": "string", "maxLength": 4000}},
                 "required": ["title", "body"], "additionalProperties": False},
                write, read_only=False, requires_approval=True)


def default_registry(index: TfidfIndex | None = None, notes_dir: str = "notes") -> ToolRegistry:
    r = ToolRegistry([calculator_tool(), time_tool(), write_note_tool(notes_dir)])
    if index is not None:
        r.register(kb_search_tool(index))
    return r
