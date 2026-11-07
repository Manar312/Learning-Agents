# خارطة المذاكرة — من الصفر لحد ما تبني agents production

القاعدة: **كل مرحلة تطبّقها في المشروع قبل ما تعدّي للي بعدها.** القراءة لوحدها مش كفاية.

## المرحلة 0 — أساسيات Python للـ backend (لو مش متأكد منها)
dataclasses · typing · exceptions · threading و concurrent.futures · asyncio (لاحقا) · HTTP basics (methods, status codes, headers) · JSON.
تطبيق: اقرأ `parallel.py` و `web/controllers.py` وافهم كل سطر.

## المرحلة 1 — الـ LLM API نفسه
messages / roles / system prompt · tokens و context window · temperature · stop sequences · **tool use** · structured output.
ذاكر من: توثيق Anthropic API الرسمي (قسم Messages و Tool use). تطبيق: `llm/anthropic_client.py` + `types.py`.

## المرحلة 2 — Prompting و Context Engineering
وضوح التعليمات · أمثلة (few-shot) · XML tags · تقسيم المهمة · إيه اللي يدخل الـ context وإيه اللي يتحذف. تطبيق: غيّر prompts في `patterns/` وقارن.

## المرحلة 3 — الـ Workflows (Patterns 1-5)
ابدأ بمقال Anthropic **«Building effective agents»** (بيشرح chaining / routing / parallelization / orchestrator-workers / evaluator-optimizer). تطبيق: `demo chain` ثم `routing` ... `evalopt`.

## المرحلة 4 — الـ Agents (Patterns 6-12) + الأوراق الأصلية
- ReAct — Yao et al., 2022 («ReAct: Synergizing Reasoning and Acting in Language Models»)
- Self-Consistency — Wang et al., 2022 (أساس الـ voting)
- Self-Refine — Madaan et al., 2023
- Reflexion — Shinn et al., 2023
- مقال Lilian Weng «LLM Powered Autonomous Agents» (نظرة شاملة: planning, memory, tools)
اقرأ الملخص + الشكل الرئيسي بس في الأول؛ مش لازم الرياضيات.

## المرحلة 5 — الذاكرة و RAG
أنواع الذاكرة: working (الـ context الحالي) · short-term (المحادثة + تلخيص) · long-term semantic (حقائق) · episodic (أحداث سابقة) · procedural (إزاي أعمل حاجة / prompts متعلّمة).
RAG: chunking · **embeddings** · vector DB (pgvector مثلا) · **hybrid search (BM25 + vectors)** · reranking · قياس الـ retrieval لوحده.
تطبيق: `memory.py` و `retrieval.py` ثم استبدل TF-IDF بـ embeddings حقيقية (نفس الواجهة).

## المرحلة 6 — Evals (أهم مرحلة وأكتر حاجة بيتجاهلها الناس)
dataset صغير من 20-50 حالة حقيقية · metrics (دقة الراوتر، نسبة النجاح، التكلفة) · LLM-as-judge ومعايرته · regression tests لما تغيّر prompt. من غير evals أنت بتخمّن.
تطبيق: اعمل `evals/` يشغّل الراوتر على 30 جملة ويحسب الدقة.

## المرحلة 7 — الـ Production Engineering
- **الأمان:** OWASP Top 10 for LLM Applications (prompt injection, insecure output handling, excessive agency...)
- **Observability:** OpenTelemetry · structured logs · تتبّع التكلفة
- **Reliability:** idempotency · queues / background jobs · timeouts · retries (موجودة عندك) · graceful degradation
- **Persistence:** PostgreSQL (sessions, memory, checkpoints) بدل ملفات JSON · migrations
- **Async + Streaming:** asyncio · Server-Sent Events للرد المتدفق
- **Deployment:** Docker · env config · CI (اختباراتك تشتغل أوتوماتيك) · reverse proxy + TLS
- **Auth:** JWT / OAuth (بديل `X-User-Id` اللي في المشروع)

## المرحلة 8 — البروتوكولات والمنظومة
**MCP (Model Context Protocol)** لتوصيل الأدوات لأي agent · Prompt caching من المزوّد · Multi-agent protocols (A2A) · Fine-tuning (متى يستاهل ومتى لأ).

## المرحلة 9 — دلوقتي بس: اتعلّم الـ frameworks
لما تكون فاهم اللي تحتها، افتح LangGraph أو غيره وقارن: هتلاقي كل حاجة فيها اسمها عندك (state = messages، node = step، edge = routing). وقتها تقرر تستخدمها ولا لأ بوعي.

## ترتيب العمل المقترح (4-6 أسابيع)
أسبوع 1: مراحل 0-2 + شغّل كل الـ demos وافهم الـ trace.
أسبوع 2: مرحلة 3-4 (الأنماط) + اكسر حاجة في الكود وشوف الاختبارات.
أسبوع 3: مرحلة 5 (embeddings حقيقية) + مرحلة 6 (أول eval set).
أسبوع 4: `--live` بميزانية صغيرة، قارن بالـ mock، حسّن prompts بالـ evals.
أسبوع 5-6: مرحلة 7 (Postgres + auth + Docker) + مرحلة 8 (MCP).
