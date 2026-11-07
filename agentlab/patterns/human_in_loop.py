"""
Pattern 10 — HUMAN-IN-THE-LOOP  |  إنسان في الحلقة

إيه هو؟  أي أداة بتغيّر حاجة في العالم (تكتب ملف، تبعت إيميل، تدفع، تمسح) لازم تعدّي على موافقة بشرية.
         الـ ToolRegistry بيرفض تنفيذ أي أداة requires_approval من غير approver (secure default).
         لو الإنسان رفض → الموديل بيستلم tool_result فيه DENIED وبيشرح للمستخدم اللي معرفش يعمله.
مكونات هنا:
  cli_approver / policy_approver / scripted_approver : طرق مختلفة للموافقة (تفاعلي / قواعد / للاختبار)
  AuditLog   : سجل JSONL لكل قرار (مين وافق على إيه وامتى) — مطلوب في أي نظام حقيقي
  save/load_checkpoint : حفظ حالة الـ agent علشان الموافقة ممكن تيجي بعد ساعات (web app / Slack)
                         وبعدها ReActAgent.resume(messages) يكمّل من نفس النقطة.
امتى؟    أي إجراء غير قابل للتراجع أو حساس. أسهل وأرخص ضمانة أمان موجودة.
عيبه؟    بيبطّأ الـ flow، و"approval fatigue": لو بتسأل عن كل حاجة الناس هتضغط approve من غير قراية.
         اسأل بس عن الحاجات الخطيرة فعلا، واعرض للمستخدم الـ args كاملة.
"""
from __future__ import annotations

import json
import os
import time
from typing import Callable

from ..tools import Approver, Tool


class AuditLog:
    def __init__(self, path: str | None = None):
        self.path, self.entries = path, []

    def record(self, tool: str, args: dict, approved: bool, by: str) -> None:
        e = {"ts": int(time.time()), "tool": tool, "args": args, "approved": approved, "by": by}
        self.entries.append(e)
        if self.path:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")


def cli_approver(log: AuditLog | None = None) -> Approver:
    def approve(tool: Tool, args: dict) -> bool:
        print(f"\n⚠ Approval needed: {tool.name}\n  args: {json.dumps(args, ensure_ascii=False)[:300]}")
        ok = input("  approve? [y/N] ").strip().lower() == "y"
        if log:
            log.record(tool.name, args, ok, "cli")
        return ok
    return approve


def policy_approver(allow: Callable[[Tool, dict], bool], log: AuditLog | None = None) -> Approver:
    """قواعد جاهزة (مثلا: اسمح بالكتابة جوه فولدر معين بس). مفيد للـ automation من غير إنسان لكل طلب."""
    def approve(tool: Tool, args: dict) -> bool:
        ok = bool(allow(tool, args))
        if log:
            log.record(tool.name, args, ok, "policy")
        return ok
    return approve


def scripted_approver(decisions: list[bool], log: AuditLog | None = None) -> Approver:
    it = iter(decisions)

    def approve(tool: Tool, args: dict) -> bool:
        ok = next(it, False)
        if log:
            log.record(tool.name, args, ok, "scripted")
        return ok
    return approve


def save_checkpoint(path: str, messages: list[dict]) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False)
    os.replace(tmp, path)


def load_checkpoint(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)
