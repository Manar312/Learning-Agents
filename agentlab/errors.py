"""
errors.py — كل الـ exceptions بتاعة المشروع في مكان واحد.

ليه؟ في الـ production لازم تفرّق بين: غلطة مؤقتة (retry)، غلطة دايمة (fail)،
تجاوز ميزانية (stop)، أو انتهاك حماية (guardrail). كل نوع له تعامل مختلف.
"""


class AgentLabError(Exception):
    """الأب لكل أخطاء المشروع."""


class LLMError(AgentLabError):
    """خطأ دايم من الـ LLM (مثلا 400 / 401) — مفيش فايدة من الـ retry."""


class RetryableLLMError(LLMError):
    """خطأ مؤقت (429 / 5xx / timeout) — الـ retry middleware بيمسكه."""

    def __init__(self, msg: str, retry_after: float | None = None):
        super().__init__(msg)
        self.retry_after = retry_after


class BudgetExceeded(AgentLabError):
    """عدينا حد التوكنز أو عدد الـ calls المسموح."""


class GuardrailViolation(AgentLabError):
    """الـ input أو الـ output خالف قاعدة أمان."""


class ToolError(AgentLabError):
    """خطأ في تنفيذ أداة (args غلط / timeout / exception)."""


class StructuredOutputError(AgentLabError):
    """الموديل مرجعش JSON صالح حتى بعد محاولات الإصلاح."""


class ChainGateFailed(AgentLabError):
    """بوابة التحقق بين خطوتين في الـ prompt chain فشلت."""


class RateLimited(AgentLabError):
    """المستخدم عدّى حد الطلبات."""


class NotFound(AgentLabError):
    """session أو عنصر ذاكرة مش موجود (أو مش بتاع المستخدم ده)."""
