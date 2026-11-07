"""
web/models.py — الـ M في MVC: البيانات + منطق الشغل (مفيش HTTP ولا HTML هنا).

  Session / Turn   : جلسة محادثة (short-term memory بتعيش جواها جوه ChatAssistant)
  SessionStore     : تخزين الجلسات (thread-safe) مع TTL وحد أقصى للعدد (الذاكرة مش بتكبر للأبد)
  ChatModel        : الواجهة اللي الـ Controller بيكلمها:
       chat()  : محادثة بذاكرة  = guards + rate limit + ChatAssistant(short + long memory) + output guard
       ask()   : سؤال واحد من غير ذاكرة = الـ Assistant pipeline (router + patterns)
       memory(): قراءة/حذف الذاكرة الطويلة لمستخدم (عزل كامل: ملف لكل user)
قاعدة MVC: الـ Model ما يعرفش حاجة عن HTTP. ولذلك تقدر تختبره وتستخدمه من CLI أو Slack bot بنفس الكود.
"""
from __future__ import annotations

import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field

from ..errors import BudgetExceeded, NotFound, RateLimited
from ..guardrails import InputGuard, OutputGuard, RateLimiter
from ..llm.base import LLMClient
from ..memory import LongTermMemory
from ..patterns.memory_agent import ChatAssistant
from ..pipeline import Assistant, Reply
from ..retrieval import TfidfIndex

_USER = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def valid_user_id(uid: str) -> str:
    if not _USER.match(uid or ""):
        raise ValueError("user id must match [A-Za-z0-9_-]{1,64}")       # يمنع path traversal في اسم الملف
    return uid


@dataclass
class Turn:
    role: str
    text: str
    ts: float = field(default_factory=time.time)


@dataclass
class Session:
    id: str
    user_id: str
    assistant: ChatAssistant
    created: float = field(default_factory=time.time)
    last_active: float = field(default_factory=time.time)
    turns: list[Turn] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


class SessionStore:
    def __init__(self, ttl_s: float = 3600, max_sessions: int = 1000, clock=time.time):
        self.ttl_s, self.max_sessions, self._clock = ttl_s, max_sessions, clock
        self._s: dict[str, Session] = {}
        self._lock = threading.Lock()

    def add(self, s: Session) -> None:
        with self._lock:
            self._purge()
            if len(self._s) >= self.max_sessions:                     # اطرد أقدم جلسة بدل ما نرفض الناس
                oldest = min(self._s.values(), key=lambda x: x.last_active)
                del self._s[oldest.id]
            self._s[s.id] = s

    def get(self, sid: str, user_id: str) -> Session:
        with self._lock:
            self._purge()
            s = self._s.get(sid)
            if s is None or s.user_id != user_id:                     # مش بتاعك = كأنه مش موجود (من غير تسريب)
                raise NotFound("session not found")
            s.last_active = self._clock()
            return s

    def delete(self, sid: str, user_id: str) -> None:
        self.get(sid, user_id)
        with self._lock:
            self._s.pop(sid, None)

    def _purge(self) -> None:
        now = self._clock()
        for sid in [k for k, v in self._s.items() if now - v.last_active > self.ttl_s]:
            del self._s[sid]

    def __len__(self) -> int:
        return len(self._s)


class ChatModel:
    def __init__(self, llm: LLMClient, index: TfidfIndex, *, data_dir: str = "data/users", smart: str | None = None,
                 fast: str | None = None, limiter: RateLimiter | None = None, store: SessionStore | None = None,
                 notes_dir: str | None = None):
        self.llm, self.index, self.smart, self.fast = llm, index, smart, fast
        self.data_dir = data_dir
        self.store = store or SessionStore()
        self.limiter = limiter or RateLimiter(capacity=20, rate_per_s=1)
        self.in_guard, self.out_guard = InputGuard(), OutputGuard()
        self._ltm: dict[str, LongTermMemory] = {}
        self._lock = threading.Lock()
        self._pipeline = Assistant(llm, index, smart=smart, fast=fast, limiter=RateLimiter(10_000, 1000),
                                   notes_dir=notes_dir or os.path.join(data_dir, "_notes"))

    # ---- long-term memory (instance واحدة لكل user)
    def ltm(self, user_id: str) -> LongTermMemory:
        valid_user_id(user_id)
        with self._lock:
            if user_id not in self._ltm:
                self._ltm[user_id] = LongTermMemory(os.path.join(self.data_dir, f"{user_id}.json"))
            return self._ltm[user_id]

    def memory(self, user_id: str) -> list[dict]:
        return self.ltm(user_id).list()

    def forget(self, user_id: str, item_id: int) -> None:
        if not self.ltm(user_id).forget(item_id):
            raise NotFound("memory item not found")

    # ---- use cases
    def _admit(self, user_id: str, text: str) -> str:
        valid_user_id(user_id)
        if not self.limiter.allow(user_id):
            raise RateLimited("too many requests")
        return self.in_guard.check(text)          # GuardrailViolation بيطلع للـ controller

    def chat(self, user_id: str, text: str, session_id: str | None = None) -> tuple[Session, str, dict]:
        clean = self._admit(user_id, text)
        if session_id:
            sess = self.store.get(session_id, user_id)
        else:
            sess = Session(uuid.uuid4().hex[:12], user_id,
                           ChatAssistant(self.llm, self.ltm(user_id), model=self.smart, fast_model=self.fast))
            self.store.add(sess)
        with sess.lock:                           # رسالتين متزامنتين لنفس الجلسة ما يبوّظوش الـ history
            answer = sess.assistant.chat(clean)
            answer, report = self.out_guard.check(answer)
            sess.turns += [Turn("user", clean), Turn("assistant", answer)]
        return sess, answer, report

    def ask(self, user_id: str, text: str) -> Reply:
        clean = self._admit(user_id, text)
        return self._pipeline.handle(clean, user_id=user_id)
