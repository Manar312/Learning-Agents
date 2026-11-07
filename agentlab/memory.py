"""
memory.py — الذاكرة بنوعيها.

1) ConversationMemory (short-term): تاريخ المحادثة الحالية. لما يكبر عن الحد بنلخّص القديم
   (summarization) ونحتفظ بآخر N turns. بنقطع بس عند حدود رسايل الـ user النصية علشان
   ما نكسرش الأزواج tool_use ↔ tool_result (الـ API بيرفض لو انكسروا).
2) LongTermMemory (long-term): حقائق بتفضل بين الجلسات، متخزنة JSON وبنسترجعها بالـ TF-IDF.
   الـ agent بيتحكم فيها عن طريق tools (remember / recall) — يعني هو اللي يقرر إيه يستاهل يتحفظ.
تحذير production: الذاكرة الطويلة = بيانات مستخدمين → لازم retention policy وحذف (GDPR) وعزل لكل user.
"""
from __future__ import annotations

import json
import os
import threading
import time

from .llm.base import LLMClient, ask
from .retrieval import TfidfIndex
from .tools import Tool


class ConversationMemory:
    def __init__(self, llm: LLMClient | None = None, max_tokens: int = 1500, keep_turns: int = 3,
                 model: str | None = None):
        self.llm, self.max_tokens, self.keep_turns, self.model = llm, max_tokens, keep_turns, model
        self.messages: list[dict] = []
        self.summary = ""

    def tokens(self) -> int:
        return sum(len(json.dumps(m, ensure_ascii=False)) for m in self.messages) // 4 + len(self.summary) // 4

    def system_with_summary(self, system: str) -> str:
        return system if not self.summary else f"{system}\n\nSummary of earlier conversation:\n{self.summary}"

    def compress(self) -> bool:
        if not self.llm or self.tokens() <= self.max_tokens:
            return False
        starts = [i for i, m in enumerate(self.messages) if m["role"] == "user" and isinstance(m["content"], str)]
        if len(starts) <= self.keep_turns:
            return False
        cut = starts[-self.keep_turns]
        old = json.dumps(self.messages[:cut], ensure_ascii=False)[:12000]
        self.summary = ask(self.llm, "memory.summarize",
                           f"Existing summary:\n{self.summary or '(none)'}\n\nNew conversation part:\n{old}\n\n"
                           "Write a concise updated summary keeping facts, decisions and user preferences.",
                           model=self.model, max_tokens=500)
        self.messages = self.messages[cut:]
        return True


class LongTermMemory:
    """ذاكرة طويلة لمستخدم واحد (الـ web layer بيعمل instance لكل user = عزل البيانات).
    فيها: remember / recall / list / forget (حق الحذف) / prune (TTL = retention policy)."""

    def __init__(self, path: str = "memory.json"):
        self.path, self._lock = path, threading.RLock()
        self.items: list[dict] = []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.items = json.load(f)

    def _save(self) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        tmp = self.path + ".tmp"                          # atomic write: ما نبوّظش الملف لو العملية وقعت
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.items, f, ensure_ascii=False, indent=1)
        os.replace(tmp, self.path)

    def remember(self, text: str) -> str:
        with self._lock:
            nid = max((it["id"] for it in self.items), default=0) + 1     # ids ما بتتكررش بعد الحذف
            self.items.append({"id": nid, "text": text, "ts": int(time.time())})
            self._save()
            return f"remembered (#{nid})"

    def list(self) -> list[dict]:
        with self._lock:
            return [dict(i) for i in self.items]

    def forget(self, item_id: int) -> bool:
        with self._lock:
            n = len(self.items)
            self.items = [i for i in self.items if i["id"] != item_id]
            if len(self.items) != n:
                self._save()
            return len(self.items) != n

    def prune(self, ttl_days: float, now: float | None = None) -> int:
        cutoff = (now or time.time()) - ttl_days * 86400
        with self._lock:
            n = len(self.items)
            self.items = [i for i in self.items if i["ts"] >= cutoff]
            if len(self.items) != n:
                self._save()
            return n - len(self.items)

    def recall(self, query: str, k: int = 3) -> list[str]:
        with self._lock:
            snapshot = list(self.items)
        idx = TfidfIndex()
        for it in snapshot:
            idx.add_document(str(it["id"]), it["text"])
        return [c.text for c, _ in idx.search(query, k=k, min_score=0.01)]


def memory_tools(ltm: LongTermMemory) -> list[Tool]:
    return [
        Tool("remember", "Store a durable fact about the user or task for future conversations.",
             {"type": "object", "properties": {"fact": {"type": "string", "maxLength": 500}}, "required": ["fact"]},
             lambda fact: ltm.remember(fact), read_only=False),
        Tool("recall", "Search long-term memory for facts relevant to a query.",
             {"type": "object", "properties": {"query": {"type": "string", "maxLength": 300}}, "required": ["query"]},
             lambda query: "\n".join(ltm.recall(query)) or "nothing relevant in memory"),
    ]
