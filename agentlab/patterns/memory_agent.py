"""
Pattern 12 — MEMORY AGENT  |  agent بذاكرة

إيه هو؟  مساعد محادثة بيجمع:
  • short-term : تاريخ الرسايل (ConversationMemory) + تلخيص تلقائي لما يكبر عن حد التوكنز
  • long-term  : أدوات remember / recall بتخزّن حقائق بين الجلسات (LongTermMemory على ملف JSON)
  الموديل بنفسه بيقرر إيه يستاهل يتحفظ (agentic memory) بدل ما نحفظ كل حاجة.
امتى؟    مساعد شخصي / دعم متكرر مع نفس المستخدم / أي حاجة محتاجة تفتكر تفضيلات.
عيبه؟    الذاكرة بتتلوّث (حقائق غلط أو قديمة) وبتكبّر الـ context وبتثير خصوصية → TTL، تصحيح، حذف، وعزل لكل user.
"""
from __future__ import annotations

from ..llm.base import LLMClient
from ..memory import ConversationMemory, LongTermMemory, memory_tools
from ..observability import tracer
from ..tools import ToolRegistry
from .react import ReActAgent

CHAT_SYSTEM = ("You are a helpful personal assistant with memory. When the user shares a durable fact or preference, "
               "call remember. When you need something about the user that you don't see in this conversation, call recall. "
               "Be concise.")


class ChatAssistant:
    def __init__(self, llm: LLMClient, ltm: LongTermMemory, max_context_tokens: int = 1500,
                 model: str | None = None, fast_model: str | None = None):
        self.llm = llm
        self.memory = ConversationMemory(llm, max_tokens=max_context_tokens, model=fast_model)
        self.agent = ReActAgent(llm, ToolRegistry(memory_tools(ltm)), system=CHAT_SYSTEM, name="chat", max_steps=4,
                                model=model)

    def chat(self, user_text: str) -> str:
        with tracer.span("pattern:memory_chat"):
            self.memory.compress()
            r = self.agent.run(user_text, history=self.memory.messages,
                               system=self.memory.system_with_summary(CHAT_SYSTEM))
            self.memory.messages = r.messages
        return r.answer
