"""
demo_mock.py — MockLLM "ذكي بما يكفي" بيمثّل سلوك موديل لكل pattern، علشان تشغّل كل الأمثلة أوفلاين.

ده مش بديل للموديل الحقيقي: الهدف إنك تشوف *شكل الـ flow* (مين استدعى مين، كام call، إيه الـ trace)
وتتأكد إن الكود سليم. لما تشغّل بـ --live بيتستبدل بـ Anthropic API الحقيقي من غير ما تغيّر أي pattern.
"""
from __future__ import annotations

import itertools
import json
import re
import threading

from .llm.mock import MockLLM, tool_use
from .types import LLMRequest, LLMResponse, text_of

_EXPR = re.compile(r"([\d\(][\d\s\.\+\-\*/\(\)\^%]*[\+\-\*/\^%][\d\s\.\+\-\*/\(\)\^%]*[\d\)])")


def _after(text: str, marker: str) -> str:
    return text.split(marker, 1)[1].strip() if marker in text else text


def _first_task(req: LLMRequest) -> str:
    return req.last_user_text


def _turn(req: LLMRequest) -> tuple[str, list[str]]:
    """الـ task الحالي (آخر رسالة user نصية) + نتايج الأدوات اللي جت بعدها."""
    idx = max((i for i, m in enumerate(req.messages) if m["role"] == "user" and
               (isinstance(m["content"], str) or any(b.get("type") == "text" for b in m["content"]))), default=0)
    task = text_of(req.messages[idx]["content"])
    if "Do ONLY this step:" in task:                     # executor في Plan-and-Execute: الخطوة الحالية بس
        task = task.split("Do ONLY this step:", 1)[1].strip()
    results: list[str] = []
    for m in req.messages[idx + 1:]:
        if m["role"] == "user" and isinstance(m["content"], list):
            results += [str(b["content"]) for b in m["content"] if b.get("type") == "tool_result"]
    return task, results


def native_react(req: LLMRequest):
    task, results = _turn(req)
    t = task.lower()
    if req.tool_choice == "none":
        return "Best-effort answer: step limit was reached before I could finish."
    if results:
        if any(r.startswith("DENIED") for r in results):
            return "I could not save the note because approval was denied."
        joined = " | ".join(r.replace("\n", " ")[:160] for r in results)
        cites = re.findall(r"\[(doc:[^\]]+)\]", " ".join(results))
        if cites:
            body = [ln for ln in results[0].splitlines()[2:] if ln.strip() and not ln.startswith("#")]
            return f"Based on the knowledge base: {body[0][:160] if body else ''} [{cites[0]}]"
        return f"Done. Results: {joined}"
    calls: list[tuple[str, dict]] = []
    m = _EXPR.search(task)
    if m:
        calls.append(("calculator", {"expression": m.group(1).strip()}))
    if "time" in t:
        calls.append(("get_time", {}))
    if any(k in t for k in ("refund", "shipping", "password", "policy", "warranty", "security", "return")) \
            and "search_kb" in {x["name"] for x in (req.tools or [])}:
        calls.append(("search_kb", {"query": task[:200]}))
    if "save a note" in t or "write a note" in t:
        calls.append(("write_note", {"title": "demo note", "body": task[:200]}))
    if "remember that" in t:
        calls.append(("remember", {"fact": task.split("remember that", 1)[1].strip(" .")}))
    elif "what is my" in t or "what's my" in t or "do you remember" in t:
        calls.append(("recall", {"query": task}))
    allowed = {x["name"] for x in (req.tools or [])}
    calls = [c for c in calls if c[0] in allowed]
    return tool_use(*calls) if calls else f"Direct answer without tools: {task[:80]}"


def classic_react(req: LLMRequest):
    text = req.messages[0]["content"]
    if "Observation:" not in text:
        m = _EXPR.search(text.split("Task:", 1)[1])
        expr = m.group(1).strip() if m else "1+1"
        return f'Thought: I should compute this with the calculator.\nAction: calculator\nAction Input: {{"expression": "{expr}"}}'
    obs = text.rsplit("Observation:", 1)[1].strip().splitlines()[0]
    return f"Thought: I now know the answer\nFinal Answer: The result is {obs}"


def build_demo_llm() -> MockLLM:
    vote_seq = itertools.cycle(["safe", "safe", "unsafe", "safe", "safe"])
    vote_lock = threading.Lock()

    def vote(_):
        with vote_lock:
            return next(vote_seq)

    def route_classify(req: LLMRequest):
        q = _after(text_of(req.messages[0]["content"]), "Request:").lower()
        if "asdf" in q:
            r, c = "general", 0.3
        elif any(k in q for k in ("refund", "charge", "invoice", "billing")) and "policy" not in q:
            r, c = "billing", 0.92
        elif any(k in q for k in ("crash", "error", "bug", "broken")):
            r, c = "technical", 0.9
        else:
            r, c = "general", 0.85
        return json.dumps({"route": r, "confidence": c, "reason": "keyword match (mock)"})

    def pipeline_route(req: LLMRequest):
        q = _after(text_of(req.messages[0]["content"]), "Request:").lower()
        if any(k in q for k in ("refund", "shipping", "password", "policy", "security")):
            r = "kb"
        elif "then" in q and any(k in q for k in ("calculate", "time", "note")):
            r = "complex"
        elif _EXPR.search(q) or "time" in q or "note" in q:
            r = "tools"
        else:
            r = "chat"
        return json.dumps({"route": r, "confidence": 0.9, "reason": "mock"})

    def evalopt_generate(req: LLMRequest):
        return ("v2: Fresh brew, zero fuss: the AquaBrew bottle keeps drinks cold for 24 hours and fits every cup holder."
                if "FEEDBACK" in req.last_user_text else "v1: AquaBrew is a good bottle that you can buy.")

    def evalopt_evaluate(req: LLMRequest):
        good = "v2:" in req.last_user_text
        return json.dumps({"score": 9 if good else 5,
                           "feedback": "OK" if good else "Too generic: add a concrete benefit and a hook."})

    def reflexion_attempt(req: LLMRequest):
        p = req.last_user_text
        if "Lessons" in p:
            return ("```python\nimport re\ndef is_palindrome(s):\n    t = re.sub(r'[^a-z0-9]', '', s.lower())\n"
                    "    return t == t[::-1]\n```")
        return "```python\ndef is_palindrome(s):\n    return s == s[::-1]\n```"

    def supervisor(req: LLMRequest):
        p = req.last_user_text
        if "### researcher output" not in p:
            return json.dumps({"next": "researcher", "instruction": "Collect 3 key facts."})
        if "### writer output" not in p:
            return json.dumps({"next": "writer", "instruction": "Write a short paragraph from the facts."})
        if "### reviewer output" not in p:
            return json.dumps({"next": "reviewer", "instruction": "Review for accuracy and tone."})
        return json.dumps({"next": "FINISH", "answer": "Final: " + p.split("### writer output", 1)[1].split("###")[0].strip()[:200]})

    def plan_make(req: LLMRequest):
        return json.dumps({"steps": [{"goal": "Calculate 12*12"}, {"goal": "Get the current time"},
                                     {"goal": "Combine both results into one sentence"}]})

    h = {
        "chain.outline": lambda r: "1. What agent patterns are\n2. Workflows vs agents\n3. How to choose",
        "chain.draft": lambda r: "Draft article covering: " + "; ".join(
            ln.strip() for ln in _after(r.last_user_text, "Outline:").splitlines() if ln.strip()),
        "chain.polish": lambda r: "Polished: " + r.last_user_text.split("\n\n", 1)[-1][:300],
        "route.classify": route_classify,
        "pipeline.route": pipeline_route,
        "route.*": lambda r: f"[{r.purpose.split('.')[1]} specialist] Handling: {r.last_user_text[:80]}",
        "parallel.section.*": lambda r: f"[{r.purpose.rsplit('.', 1)[1]}] reviewed; 1 minor finding.",
        "parallel.aggregate": lambda r: "Prioritized review: 1) security finding 2) performance finding 3) style nit.",
        "parallel.vote": vote,
        "orch.plan": lambda r: json.dumps({"subtasks": [
            {"title": "Market size", "instruction": "Estimate market size."},
            {"title": "Competitors", "instruction": "List main competitors."},
            {"title": "Risks", "instruction": "List key risks."}]}),
        "orch.worker": lambda r: f"Finding on '{_after(r.last_user_text, 'Your subtask:').splitlines()[0].strip()}': notes ready.",
        "orch.synth": lambda r: "Synthesis: market is growing, competition is moderate, key risk is regulation.",
        "evalopt.generate": evalopt_generate,
        "evalopt.evaluate": evalopt_evaluate,
        "selfrefine.draft": lambda r: "Draft: agents use tools.",
        "selfrefine.critique": lambda r: "LGTM" if "Revised" in r.last_user_text else "Too short; add an example.",
        "selfrefine.revise": lambda r: "Revised: agents use tools, e.g. a calculator to do exact math.",
        "reflexion.attempt": reflexion_attempt,
        "reflexion.lesson": lambda r: "Normalize the string (lowercase, strip non-alphanumerics) before comparing.",
        "multi.supervisor": supervisor,
        "multi.agent.researcher": lambda r: "Facts: 1) patterns differ by who controls flow 2) tools add risk 3) measure first.",
        "multi.agent.writer": lambda r: "Agent patterns differ mainly in who controls the flow: code or model. Tools add risk, so measure first.",
        "multi.agent.reviewer": lambda r: "Reviewed: accurate and clear. Approved.",
        "plan.make": plan_make,
        "plan.replan": plan_make,
        "plan.synth": lambda r: "Plan done: 12*12 was computed and the current time was fetched.",
        "rag.verify": lambda r: json.dumps({"supported": True, "unsupported_claims": []}),
        "memory.summarize": lambda r: "Summary: the user shared personal preferences earlier in the chat.",
        "pipeline.chat": lambda r: "Hi! I can use tools, search the knowledge base, or plan multi-step tasks.",
        "react.text": classic_react,
        "*.main": native_react,
        "*.final": native_react,
    }
    return MockLLM(h)
