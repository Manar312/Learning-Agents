"""
Pattern 8 — REFLECTION  |  تأمّل ذاتي: SelfRefine + Reflexion

إيه هو؟  الـ agent بيراجع شغله ويتعلم من غلطاته. نوعين:
  SelfRefine : الموديل نفسه بيكتب → ينقد نفسه → يعدّل (من غير أي مصدر حقيقة خارجي). رخيص لكن ممكن "يقتنع" بغلطته.
  Reflexion  : بيجرّب → **البيئة** بتحكم (tests / validator حقيقي) → الموديل بيكتب "درس" نصي (lesson) من الفشل
               ويتحط في الـ prompt للمحاولة الجاية. الفرق الكبير: الـ feedback موضوعي مش رأي الموديل.
امتى؟    لما فيه verifier برمجي (unit tests، schema، compiler، SQL dry-run) → Reflexion أقوى بكتير.
عيبه؟    محتاج verifier كويس. وتنفيذ كود الموديل = خطر أمني.
⚠ python_test_verifier هنا subprocess معزول جزئيا فقط (python -I + timeout + temp dir). مش sandbox حقيقي!
  في production شغّله جوه container بدون network وبـ resource limits (gVisor / Firecracker / خدمة sandbox).
الفرق عن Evaluator-Optimizer: هناك judge موديل بـ rubric؛ هنا (في Reflexion) حكم موضوعي + ذاكرة دروس بين المحاولات.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Callable

from ..llm.base import LLMClient, ask
from ..observability import tracer

Verifier = Callable[[str], "tuple[bool, str]"]      # (passed, feedback)
_CODE = re.compile(r"```(?:python)?\s*(.*?)```", re.S)


def extract_code(text: str) -> str:
    m = _CODE.search(text)
    return (m.group(1) if m else text).strip()


def python_test_verifier(tests: str, timeout: float = 5.0) -> Verifier:
    def verify(code: str) -> tuple[bool, str]:
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "candidate.py")
            with open(path, "w", encoding="utf-8") as f:
                f.write(code + "\n\n" + tests + "\n")
            try:
                p = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, timeout=timeout,
                                   cwd=d, env={"PATH": os.environ.get("PATH", "")})
            except subprocess.TimeoutExpired:
                return False, f"timed out after {timeout}s (infinite loop?)"
            if p.returncode == 0:
                return True, "all tests passed"
            return False, (p.stderr.strip().splitlines() or ["failed"])[-1][:400] if p.stderr else "non-zero exit"
    return verify


@dataclass
class ReflectResult:
    output: str
    passed: bool
    attempts: int
    lessons: list[str] = field(default_factory=list)


class Reflexion:
    def __init__(self, llm: LLMClient, verifier: Verifier, max_attempts: int = 3, model: str | None = None,
                 extract: Callable[[str], str] = extract_code):
        self.llm, self.verifier, self.max_attempts, self.model, self.extract = llm, verifier, max_attempts, model, extract

    def run(self, task: str) -> ReflectResult:
        lessons: list[str] = []
        out = ""
        with tracer.span("pattern:reflexion"):
            for attempt in range(1, self.max_attempts + 1):
                with tracer.span("attempt", n=attempt):
                    memo = "\n".join(f"- {l}" for l in lessons)
                    prompt = task + (f"\n\nLessons from previous failed attempts:\n{memo}" if lessons else "")
                    out = self.extract(ask(self.llm, "reflexion.attempt", prompt, model=self.model))
                    ok, feedback = self.verifier(out)
                    if ok:
                        return ReflectResult(out, True, attempt, lessons)
                    lessons.append(ask(self.llm, "reflexion.lesson",
                                       f"Task: {task}\nYour attempt:\n{out}\nVerifier feedback: {feedback}\n"
                                       "In ONE sentence, state what went wrong and what to do differently.",
                                       model=self.model, max_tokens=150))
        return ReflectResult(out, False, self.max_attempts, lessons)


class SelfRefine:
    def __init__(self, llm: LLMClient, rounds: int = 2, model: str | None = None):
        self.llm, self.rounds, self.model = llm, rounds, model

    def run(self, task: str) -> str:
        with tracer.span("pattern:self_refine"):
            draft = ask(self.llm, "selfrefine.draft", task, model=self.model)
            for r in range(self.rounds):
                critique = ask(self.llm, "selfrefine.critique",
                               f"Task: {task}\nDraft:\n{draft}\nList concrete weaknesses. If none, reply exactly LGTM.",
                               model=self.model, max_tokens=300)
                if critique.strip().upper().startswith("LGTM"):
                    break
                draft = ask(self.llm, "selfrefine.revise",
                            f"Task: {task}\nDraft:\n{draft}\nCritique:\n{critique}\nRewrite the draft fixing the critique.",
                            model=self.model)
        return draft
