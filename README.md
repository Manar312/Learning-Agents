# agents-lab — كل أنماط الـ LLM Agents في مشروع واحد (من غير frameworks)

مشروع بيجمّع **13 pattern** بنفس معايير الـ production: retries، budgets، caching، guardrails، tracing، metrics،
tests. كله **Python stdlib بس** (مفيش LangChain ولا SDK؛ الاتصال بـ Anthropic API بـ `urllib`).

## تشغيل سريع (من غير API key)
```bash
python3 -m agentlab list
python3 -m agentlab demo react          # بيطبع النتيجة + شجرة الـ trace + الـ metrics
python3 -m agentlab all
python3 -m unittest discover -s tests -t .      # 66 test
```
بموديل حقيقي: انسخ `.env.example` → `.env`، حط `ANTHROPIC_API_KEY`، وشغّل `python3 -m agentlab demo react --live`.
(الـ `--live` بيصرف فلوس؛ حط `AGENTLAB_BUDGET_*` الأول.)

## الخريطة
| # | Pattern | الملف | مين بيتحكم في المسار؟ |
|---|---------|-------|----------------------|
| 1 | Prompt Chaining | `patterns/prompt_chaining.py` | الكود |
| 2 | Routing | `patterns/routing.py` | الموديل يختار، الكود ينفّذ |
| 3 | Parallelization (sectioning + voting) | `patterns/parallelization.py` | الكود |
| 4 | Orchestrator-Workers | `patterns/orchestrator_workers.py` | الموديل يقسّم، الكود يشغّل |
| 5 | Evaluator-Optimizer | `patterns/evaluator_optimizer.py` | الكود (loop) + موديل حكم |
| 6 | ReAct (native + classic) | `patterns/react.py` | **الموديل** |
| 7 | Plan-and-Execute | `patterns/plan_execute.py` | الموديل (خطة) + الكود (تنفيذ) |
| 8 | Reflection (Reflexion + SelfRefine) | `patterns/reflection.py` | الكود + verifier |
| 9 | Multi-agent Supervisor | `patterns/multi_agent.py` | **الموديل** |
| 10 | Human-in-the-loop | `patterns/human_in_loop.py` | الإنسان |
| 11 | Agentic RAG | `patterns/agentic_rag.py` | الموديل + تحقق برمجي |
| 12 | Memory agent | `patterns/memory_agent.py` | الموديل |
| 13 | Full pipeline | `pipeline.py` | كل اللي فوق متركّب |

## تطبيق الويب (MVC)
```bash
python3 -m agentlab serve --port 8000     # http://127.0.0.1:8000  (mock؛ --live لموديل حقيقي)
```
`web/models.py` (الجلسات + الذاكرة + الـ agents) · `web/views.py` (JSON/HTML/metrics) · `web/controllers.py` (routes + validation + status codes) · `web/server.py` (محوّل رفيع).
الذاكرة: short-term (تاريخ + تلخيص تلقائي) و long-term (لكل user، مع forget و TTL).
⚠ الهوية بـ header `X-User-Id` للتعلم فقط؛ استبدلها بـ auth حقيقي.

## خارطة المذاكرة
`docs/STUDY_ROADMAP.md` (ومتضمنة في الـ PDF).

## البنية التحتية (اللي بيخلّيه production)
`llm/` (client + retry/breaker/budget/cache/observed) · `tools.py` (validation, approval, timeout, parallel) ·
`guardrails.py` · `observability.py` (trace tree + metrics + JSON logs) · `structured.py` (JSON repair loop) ·
`memory.py` · `retrieval.py` · `schema.py` · `parallel.py` · `config.py`

كل ملف في أوله docstring بيشرح: إيه هو، امتى تستخدمه، وإيه عيبه.
