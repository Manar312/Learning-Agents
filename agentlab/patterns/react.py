"""
Pattern 6 — ReAct (agent)  |  Reason + Act

إيه هو؟  الموديل بيشتغل في loop: يفكر → يختار أداة → ياخد النتيجة (observation) → يفكر تاني... لحد ما يدّي إجابة نهائية.
         الفرق الجوهري عن الـ workflows: **الموديل هو اللي بيحدد المسار والخطوات**، مش الكود.
نسختين هنا:
  ReActAgent   : الشكل الحديث (native tool calling): الموديل بيرجّع tool_use blocks منظّمة. ده اللي بيتستخدم في production.
  ClassicReAct : الشكل الأصلي من الورقة (نص: Thought / Action / Action Input / Observation) بنعمل parse بإيدينا.
                 مفيد تفهم بيه الفكرة وللموديلات اللي مفيهاش tool calling.
حمايات الـ production في الـ loop: max_steps، كشف تكرار نفس الـ call، أدوات بالتوازي لما تكون read-only،
  موافقة بشرية، checkpoint بعد كل step، وإنهاء لطيف (graceful) لما نخلص الخطوات بدل ما نفشل.
عيبه؟    غير متوقّع، وبيكلّف أكتر، ويحتاج observability وحدود صارمة. استخدمه لما workflow ثابت مش كفاية.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from ..llm.base import LLMClient
from ..observability import tracer
from ..structured import extract_json
from ..tools import Approver, ToolRegistry, ToolResult
from ..types import LLMRequest, ToolCall

DEFAULT_SYSTEM = ("You are a careful assistant that can use tools. Use a tool only when it helps. "
                  "Prefer calling independent tools together. If a tool errors, read the message and adjust. "
                  "When you have enough information, answer concisely.")


@dataclass
class AgentResult:
    answer: str
    messages: list[dict]
    steps: int
    stop_reason: str                    # "final" | "max_steps"
    tool_log: list[tuple[str, dict, bool]] = field(default_factory=list)   # (name, input, is_error)


class ReActAgent:
    def __init__(self, llm: LLMClient, tools: ToolRegistry, *, system: str = DEFAULT_SYSTEM, name: str = "react",
                 max_steps: int = 8, max_repeat: int = 2, approver: Approver | None = None,
                 model: str | None = None, max_tokens: int = 1024,
                 on_step: Callable[[list[dict]], None] | None = None):
        self.llm, self.tools, self.system, self.name = llm, tools, system, name
        self.max_steps, self.max_repeat, self.approver = max_steps, max_repeat, approver
        self.model, self.max_tokens, self.on_step = model, max_tokens, on_step

    def run(self, task: str, history: list[dict] | None = None, system: str | None = None) -> AgentResult:
        messages = list(history or []) + [{"role": "user", "content": task}]
        return self._loop(messages, system or self.system)

    def resume(self, messages: list[dict]) -> AgentResult:
        """كمّل من checkpoint محفوظ (آخر رسالة لازم تكون user)."""
        return self._loop(list(messages), self.system)

    def _loop(self, messages: list[dict], system: str) -> AgentResult:
        seen: Counter = Counter()
        tool_log: list[tuple[str, dict, bool]] = []
        schemas = self.tools.schemas()
        with tracer.span(f"agent:{self.name}"):
            for step in range(1, self.max_steps + 1):
                with tracer.span("step", n=step):
                    resp = self.llm.complete(LLMRequest(
                        messages=messages, system=system, tools=schemas or None, purpose=f"{self.name}.main",
                        model=self.model, max_tokens=self.max_tokens))
                    messages.append({"role": "assistant", "content": resp.content or [{"type": "text", "text": ""}]})
                    if not resp.tool_calls:
                        return AgentResult(resp.text, messages, step, "final", tool_log)
                    run_calls, blocked = [], {}
                    for c in resp.tool_calls:
                        key = (c.name, json.dumps(c.input, sort_keys=True))
                        seen[key] += 1
                        if seen[key] > self.max_repeat:
                            blocked[c.id] = ToolResult(c.id, "Blocked: identical call repeated. Try a different "
                                                              "approach or give your best final answer.", True)
                        else:
                            run_calls.append(c)
                    done = {r.tool_use_id: r for r in self.tools.execute_many(run_calls, self.approver)}
                    done.update(blocked)
                    results = [done[c.id] for c in resp.tool_calls]
                    for c, r in zip(resp.tool_calls, results):
                        tool_log.append((c.name, c.input, r.is_error))
                    messages.append({"role": "user", "content": [r.to_block() for r in results]})
                    if self.on_step:
                        self.on_step(messages)
            # وصلنا للحد الأقصى: بنطلب إجابة بأحسن ما عندنا بدل ما نفشل (graceful degradation)
            messages[-1]["content"].append({"type": "text", "text": "Step limit reached. Give your best final answer "
                                                                    "now from what you have, and state what is missing."})
            resp = self.llm.complete(LLMRequest(
                messages=messages, system=system, tools=schemas or None, tool_choice="none",
                purpose=f"{self.name}.final", model=self.model, max_tokens=self.max_tokens))
            messages.append({"role": "assistant", "content": resp.content})
            return AgentResult(resp.text, messages, self.max_steps, "max_steps", tool_log)


# ============================================================================ classic (text) ReAct
CLASSIC_SYSTEM = """Answer the task using the tools below.

Tools:
{tools}

Use EXACTLY this format:
Thought: your reasoning about what to do next
Action: <tool name>
Action Input: <JSON object with the arguments>
(then STOP and wait: the system replies with "Observation: ...")
... (repeat Thought/Action/Action Input/Observation as needed)
Thought: I now know the answer
Final Answer: <the answer>"""

_FINAL = re.compile(r"Final Answer:\s*(.*)", re.S)
_ACTION = re.compile(r"Action:\s*([\w\-]+)")
_INPUT = re.compile(r"Action Input:\s*(.*)", re.S)


def parse_classic(text: str) -> tuple[str, object]:
    """بيرجّع ("final", answer) أو ("action", (tool, args)) أو ("error", message)."""
    fm, am = _FINAL.search(text), _ACTION.search(text)
    if fm and (not am or fm.start() < am.start()):
        return "final", fm.group(1).strip()
    if am:
        im = _INPUT.search(text, am.end())
        if not im:
            return "error", "Missing 'Action Input:'."
        try:
            args = extract_json(im.group(1))
        except ValueError:
            return "error", "Action Input must be a JSON object."
        if not isinstance(args, dict):
            return "error", "Action Input must be a JSON object."
        return "action", (am.group(1), args)
    return "error", "No 'Action:' or 'Final Answer:' found."


class ClassicReAct:
    def __init__(self, llm: LLMClient, tools: ToolRegistry, max_steps: int = 6, model: str | None = None):
        self.llm, self.tools, self.max_steps, self.model = llm, tools, max_steps, model

    def run(self, task: str) -> AgentResult:
        desc = "\n".join(f"- {t['name']}: {t['description']} schema={json.dumps(t['input_schema'])}"
                         for t in self.tools.schemas())
        system = CLASSIC_SYSTEM.format(tools=desc)
        scratch, log = "", []
        with tracer.span("agent:classic_react"):
            for step in range(1, self.max_steps + 1):
                with tracer.span("step", n=step):
                    resp = self.llm.complete(LLMRequest(
                        system=system, messages=[{"role": "user", "content": f"Task: {task}\n\n{scratch}"}],
                        purpose="react.text", stop_sequences=["Observation:"], model=self.model))
                    kind, payload = parse_classic(resp.text)
                    if kind == "final":
                        return AgentResult(str(payload), [], step, "final", log)
                    if kind == "error":
                        scratch += f"{resp.text.rstrip()}\nObservation: Format error: {payload}\n"
                        continue
                    name, args = payload                                   # type: ignore[misc]
                    res = self.tools.execute(ToolCall(f"c{step}", name, args))
                    log.append((name, args, res.is_error))
                    scratch += f"{resp.text.rstrip()}\nObservation: {res.content}\n"
        return AgentResult("Could not finish within the step limit.", [], self.max_steps, "max_steps", log)
