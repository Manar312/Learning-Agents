# -*- coding: utf-8 -*-
"""بيبني docs/agents-lab-guide.pdf: شرح عربي لكل pattern + ناتج حقيقي من تشغيل الـ demos."""
import contextlib, html, io, os, subprocess, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agentlab.config import Config
from agentlab.demo_mock import build_demo_llm
from agentlab.demos import DEMOS
from agentlab.llm import build_client
from agentlab.observability import metrics, reset_observability, tracer

esc = html.escape


def run(name):
    cfg = Config()
    reset_observability()
    llm = build_client(build_demo_llm(), cache=True)
    out = DEMOS[name][1](llm, cfg)
    t = metrics.totals()
    return out, tracer.tree(), t


def code(s):
    return f'<pre class="code">{esc(s.strip(chr(10)))}</pre>'


def box(s, cls=""):
    return f'<pre class="diagram {cls}">{esc(s.strip(chr(10)))}</pre>'


def out_block(name, with_trace=False, max_lines=40):
    out, tree, t = run(name)
    lines = out.splitlines()
    body = "\n".join(lines[:max_lines]) + ("\n…" if len(lines) > max_lines else "")
    s = f'<div class="label">ناتج حقيقي من التشغيل: <span dir="ltr">python -m agentlab demo {name}</span></div>{code(body)}'
    if with_trace:
        tl = tree.splitlines()
        s += f'<div class="label">شجرة الـ trace</div>{code(chr(10).join(tl[:max_lines]))}'
    s += f'<div class="small">LLM calls = {t["calls"]} · tokens in/out = {t["in"]}/{t["out"]}</div>'
    return s


def pattern(num, title, kind, what, diagram, when, risks, guards, snippet, demo, diff, trace=False):
    li = lambda xs: "<ul>" + "".join(f"<li>{x}</li>" for x in xs) + "</ul>"
    return f"""
<section class="pat">
<h2><span class="num">{num}</span> {title} <span class="tag {'agent' if kind=='agent' else 'wf'}">{'Agent' if kind=='agent' else 'Workflow'}</span></h2>
<h3>إيه هو؟</h3><p>{what}</p>
{box(diagram)}
<div class="two"><div><h3>امتى تستخدمه</h3>{li(when)}</div><div><h3>عيوبه ومخاطره</h3>{li(risks)}</div></div>
<h3>الحماية اللي في الكود</h3>{li(guards)}
<h3>الكود الأساسي</h3>{code(snippet)}
{out_block(demo, trace)}
<div class="diff"><b>الفرق عن اللي شبهه:</b> {diff}</div>
</section>"""


P = []
P.append(pattern(
    "1", "Prompt Chaining — سلسلة prompts", "wf",
    "بتقسّم المهمة لخطوات ثابتة ورا بعض. ناتج كل خطوة بيدخل كـ input للي بعدها. وبين الخطوات بنحط <b>gate</b>: تحقق برمجي "
    "(مش LLM) لو فشل بنعيد الخطوة مع رسالة الخطأ، ولو فشل تاني بنوقف السلسلة بدل ما نكمّل على ناتج وحش.",
    """input ─► [outline] ─gate─► [draft] ─► [polish] ─► output
              │ fail
              └─► retry with the error message (max N)""",
    ["المهمة بتتقسم لخطوات معروفة مسبقا", "عايز دقة أعلى حتى لو الـ latency زادت", "كل خطوة أسهل لما تتعمل لوحدها (outline ثم draft ثم polish)"],
    ["ثابتة: مش بتتأقلم لو المهمة محتاجة مسار تاني", "كل خطوة بتزوّد latency وتكلفة", "غلطة بدري بتتنقل لكل اللي بعدها (علشان كده الـ gates)"],
    ["الـ gate بيرجّع رسالة خطأ بتتحط في الـ prompt وقت الـ retry", "ChainGateFailed بدل ما نكمّل على ناتج غلط", "خطوات خفيفة (outline / polish) بتشتغل بموديل رخيص"],
    """for attempt in range(self.gate_retries + 1):
    out = ask(self.llm, f"chain.{step.name}", prompt, ...)
    err = step.gate(out) if step.gate else None
    if err is None:
        break
    prompt += f"\\n\\nYour previous answer failed validation: {err}. Fix it."
else:
    raise ChainGateFailed(f"step '{step.name}' failed gate: {err}")""",
    "chain", "الـ Routing بيختار <i>مسار واحد</i> من كذا مسار؛ الـ chaining بيمشّي الطلب في <i>كل</i> الخطوات بالترتيب."))

P.append(pattern(
    "2", "Routing — توجيه", "wf",
    "موديل رخيص وسريع (classifier) بيقرر الطلب يروح لأنهي handler متخصص. كل handler ممكن يكون له prompt أو موديل أو agent مختلف. "
    "الراوتر بيرجّع JSON فيه route + confidence، واحنا بنتحقق منه بالـ schema، ولو الثقة قليلة بنروح لـ fallback.",
    """            ┌─► billing   (smart model)
request ─► [router, fast model] ─┼─► technical (smart model)
            └─► general   (fast model)
        confidence < 0.6  ─►  fallback = general""",
    ["أنواع طلبات متميزة ومعالجة كل نوع مختلفة", "عايز توفّر فلوس: السهل للموديل الصغير والصعب للكبير", "تفصل prompts متخصصة بدل prompt ضخم واحد"],
    ["غلطة الراوتر = الطلب يروح للمكان الغلط", "لازم تقيس دقة الراوتر على dataset حقيقي", "كل route جديد بيزوّد تعقيد الـ classifier"],
    ["enum في الـ schema: الراوتر ممنوع يخترع route مش موجود", "min_confidence + fallback route", "لو الـ JSON باظ بعد محاولات الإصلاح → fallback بدل crash"],
    """route, conf, reason = self.classify(text)
if conf < self.min_confidence:
    route = self.fallback
answer = self.routes[route].handler(text)""",
    "routing", "الـ Orchestrator بيقسّم المهمة لأجزاء ويشغّلها كلها؛ الراوتر بيختار <i>وجهة واحدة</i> بس."))

P.append(pattern(
    "3", "Parallelization — التنفيذ المتوازي", "wf",
    "تشغيل أكتر من LLM call في نفس الوقت، ونوعين: <b>Sectioning</b> (مهام مستقلة مختلفة: مراجعة أمان + أداء + ستايل، ثم دمج) و"
    "<b>Voting</b> (نفس المهمة N مرة بـ temperature>0 ونأخد الأغلبية). في الـ voting لو الاتفاق ضعيف مش بنخمّن، بنصعّد.",
    """Sectioning:  task ─┬─► security ─┐
                   ├─► performance ├─► aggregate
                   └─► style ─────┘
Voting:     prompt ─► ×5 (temp 0.8) ─► safe,safe,unsafe,safe,safe ─► 80% ⇒ "safe" """,
    ["(Sectioning) مهام مستقلة وعايز تقلّل الـ latency", "(Voting) قرار حساس: moderation / classification وعايز ثقة أعلى", "كل call يركّز على جانب واحد فيطلع أدق"],
    ["التكلفة × N", "rate limits: لازم concurrency limit", "الـ voting ملوش معنى لو الإجابات مش قابلة للمقارنة"],
    ["parallel_map: ترتيب النتايج محفوظ وفشل task واحد ما بيوقعش الباقي", "contextvars بتتنقل للـ threads فالـ trace بيفضل شجرة واحدة", "الـ Cache مش بيشتغل مع temperature>0 (وإلا الـ voting يبقى 5 نسخ من نفس الإجابة)", "needs_escalation لو الاتفاق < 60%"],
    """counts = Counter(votes)
winner, top = counts.most_common(1)[0]
agreement = top / len(votes)
esc = agreement < min_agreement or len(votes) < (n + 1) // 2
return VoteResult(None if esc else winner, dict(counts), agreement, esc)""",
    "parallel", "في الـ Orchestrator-Workers التقسيم بيطلع من الموديل؛ هنا المهام مكتوبة في الكود مسبقا.", trace=False))

P.append(pattern(
    "4", "Orchestrator-Workers — منسّق وعمّال", "wf",
    "موديل orchestrator بيحلل المهمة ويقرر <i>ديناميكيا</i> إيه المهام الفرعية، workers بينفذوها بالتوازي، وبعدين synthesizer بيدمج. "
    "عدد المهام وشكلها ما بيتعرفش قبل ما الموديل يشوف المهمة.",
    """task ─► [orchestrator] ─► subtasks (JSON, max 4)
                              ├─► worker 1 ─┐
                              ├─► worker 2 ─┼─► [synthesizer] ─► answer
                              └─► worker 3 ─┘""",
    ["مهمة معقدة والخطوات مش متوقعة (بحث واسع، تعديل ملفات كتير)", "المهام الفرعية مستقلة ومحتاجة تتوازى", "عايز موديل قوي للتخطيط والدمج وموديل رخيص للشغل"],
    ["أغلى وأبطأ من call واحدة", "الـ orchestrator ممكن يقسّم وحش أو يطلّع مهام كتير", "لو worker فشل الإجابة ناقصة"],
    ["schema: maxItems=6 + قص على max_subtasks", "فشل worker بيتعزل: الباقي بيكمّل والـ synthesizer بيتقاله إيه الناقص", "لو كل الـ workers فشلوا بنرجّع رسالة واضحة بدل ما نجمّع من فراغ"],
    """plan = structured_call(self.llm, LLMRequest(..., purpose="orch.plan"), SUBTASK_SCHEMA)
subtasks = plan["subtasks"][: self.max_subtasks]
outs = parallel_map(lambda st: ask(self.llm, "orch.worker", ...), subtasks)
failed = [s["title"] for s, o in zip(subtasks, outs) if not o.ok]
answer = ask(self.llm, "orch.synth", ... + note_about_failures)""",
    "orchestrator", "الـ Plan-and-Execute بينفذ الخطوات <i>ورا بعض</i> وكل خطوة بتعتمد على اللي قبلها؛ هنا المهام مستقلة ومتوازية."))

P.append(pattern(
    "5", "Evaluator-Optimizer — مولّد وحكم", "wf",
    "generator بيكتب، وevaluator بيدّي score + feedback قابل للتنفيذ حسب rubric، والـ generator بيحسّن. بنكرر لحد ما الـ score يعدّي "
    "الـ threshold أو نخلّص عدد الدورات. المهم: بنحتفظ <b>بأحسن</b> نسخة مش آخر نسخة.",
    """task ─► [generator] ─► draft ─► [evaluator + rubric] ─► score ≥ 8 ? ─► done
              ▲                                     │ no
              └──────────── feedback ◄──────────────┘  (max 3 iterations)""",
    ["فيه معيار جودة واضح ومقدور تقيّمه", "التحسين المتكرر بيفرق فعلا (كتابة، ترجمة، كود)", "عايز نتيجة مضمونة تعدّي حد أدنى"],
    ["التكلفة × عدد الدورات", "الـ judge ممكن يكون متساهل أو متحيّز → اختبره", "ممكن التحسين ما يزيدش (بيقلّ أحيانا)"],
    ["بنرجّع best مش last (في الاختبار: scores 6,4,5 → بيرجّع 6)", "JSON الـ evaluator بيتحقق منه بالـ schema (score بين 0 و10)", "موديل أرخص للـ judge"],
    """for i in range(1, self.max_iterations + 1):
    draft = ask(self.llm, "evalopt.generate", prompt_with_feedback)
    score, feedback = self._evaluate(task, draft)
    hist.append(Iteration(draft, score, feedback))
    if score >= self.threshold:
        break
best = max(hist, key=lambda h: h.score)""",
    "evalopt", "الـ Reflexion الحكم فيه <i>موضوعي</i> (tests)؛ هنا الحكم موديل بـ rubric."))

P.append(pattern(
    "6", "ReAct — فكّر ثم نفّذ ثم لاحظ", "agent",
    "هنا بنعدّي من workflow لـ <b>agent</b>: الموديل بيشتغل في loop (يفكر ← يختار أداة ← ياخد النتيجة ← يفكر...) والـ <b>موديل هو اللي بيحدد "
    "المسار</b> مش الكود. فيه نسختين في المشروع: <code>ReActAgent</code> بـ native tool calling (اللي بيتستخدم في production)، و"
    "<code>ClassicReAct</code> بالشكل النصي الأصلي Thought/Action/Observation اللي بنعمل له parse بإيدينا علشان تفهم الفكرة.",
    """messages ─► LLM ─► tool_use? ──no──► final answer
                   │ yes
                   ▼
        validate ─► approve? ─► execute (parallel if read-only)
                   │
                   ▼
           tool_result (errors too!) ─► back to LLM
        guards: max_steps · repeat-call blocker · graceful finish""",
    ["الخطوات مش معروفة قبل ما تبدأ", "محتاج أدوات (بحث، حسابات، APIs) والنتيجة بتحدد الخطوة الجاية", "مهام مفتوحة النهاية"],
    ["غير متوقّع: مسارات مختلفة لنفس المدخل", "ممكن يلف في دايرة ويصرف توكنز", "كل tool_result بيكبّر الـ context", "أي أداة = سطح هجوم (prompt injection)"],
    ["max_steps + إجابة لطيفة بـ tool_choice=none لما نخلص الخطوات", "منع تكرار نفس الـ call أكتر من max_repeat (loop detection)", "خطأ الأداة بيرجع للموديل كـ tool_result فيه is_error علشان يصلّح نفسه", "الأدوات read-only بتتنفذ بالتوازي", "approver + checkpoint بعد كل step"],
    """for step in range(1, self.max_steps + 1):
    resp = self.llm.complete(LLMRequest(messages=messages, tools=schemas, ...))
    messages.append({"role": "assistant", "content": resp.content})
    if not resp.tool_calls:
        return AgentResult(resp.text, messages, step, "final", tool_log)
    results = self.tools.execute_many(run_calls, self.approver)
    messages.append({"role": "user", "content": [r.to_block() for r in results]})""",
    "react", "الـ Plan-and-Execute بيخطّط الأول؛ الـ ReAct بيقرر الخطوة الجاية وهو ماشي.", trace=True))

P.append(pattern(
    "7", "Plan-and-Execute — خطّط ثم نفّذ", "agent",
    "planner بيكتب خطة بخطوات مرتبة (JSON)، وexecutor (ReAct صغير) بينفذ كل خطوة وياخد نتايج الخطوات اللي قبلها. لو خطوة فشلت بنعمل "
    "<b>replan</b> للخطوات الباقية. في الآخر synthesizer بيكتب الإجابة النهائية.",
    """task ─► [planner] ─► step1, step2, step3
                    │
        for each: [ReAct executor (small context)] ──► result
                    │ failure ─► [replanner] ─► new remaining steps (max_replans)
                    ▼
               [synthesizer] ─► answer""",
    ["مهام طويلة ومعتمدة على بعض", "عايز كل خطوة تشتغل بـ context صغير (أرخص وأدق)", "عايز خطة تقدر تعرضها أو تراجعها قبل التنفيذ"],
    ["الخطة ممكن تبقى غلط من الأول", "overhead في المهام البسيطة", "الخطوات ورا بعض فمفيش توازي (تقدر تطوّرها لـ DAG)"],
    ["max_replans وبعده بنرجّع ok=False برسالة واضحة", "schema للخطة: 1-8 خطوات", "كل خطوة بسقف max_steps خاص بيها"],
    """r = agent.run(f"Overall task: {task}\\nResults so far:\\n{ctx}\\nDo ONLY this step: {st.goal}")
if err:
    if replans >= self.max_replans:
        return PlanResult(f"Plan failed at step {st.id}: {err}", steps, replans, ok=False)
    new = self._plan("plan.replan", ...completed + failed step + error...)
    steps = done + [PlanStep(len(done) + k + 1, g) for k, g in enumerate(new)]""",
    "plan", "الـ Orchestrator-Workers المهام فيه مستقلة ومتوازية؛ هنا كل خطوة بتشوف نتايج اللي قبلها.", trace=True))

P.append(pattern(
    "8", "Reflection — Reflexion و SelfRefine", "agent",
    "الـ agent بيراجع شغله ويتعلم. <b>SelfRefine</b>: الموديل يكتب ثم ينقد نفسه ثم يعدّل (رخيص لكن ممكن «يقتنع» بغلطته). "
    "<b>Reflexion</b>: يجرّب، والـ<u>بيئة</u> تحكم (unit tests مثلا)، والموديل يكتب «درس» من الفشل بيتحط في الـ prompt للمحاولة الجاية. "
    "الفرق الجوهري إن الـ feedback موضوعي مش رأي الموديل.",
    """Reflexion:
 attempt ─► verifier (real tests) ─ pass ─► done
     ▲                │ fail
     └── lesson ◄─────┘  "normalize the string before comparing"
SelfRefine:  draft ─► critique ─► revise ─► (LGTM? stop)""",
    ["فيه verifier برمجي (tests, schema, compiler, SQL dry-run): Reflexion أقوى بكتير", "SelfRefine للنصوص اللي مفيهاش verifier", "عايز الـ agent يتحسن من محاولة للتانية"],
    ["محتاج verifier كويس", "تنفيذ كود الموديل خطر أمني", "SelfRefine بدون مصدر حقيقة ممكن يزوّد الثقة في غلط"],
    ["الـ verifier بيشتغل في subprocess بـ python -I + timeout + temp dir + env فاضي", "<b>تحذير صريح:</b> ده مش sandbox حقيقي. في production شغّله في container من غير network وبـ resource limits (gVisor / Firecracker / خدمة sandbox)", "حد أقصى للمحاولات"],
    """for attempt in range(1, self.max_attempts + 1):
    out = self.extract(ask(self.llm, "reflexion.attempt", task + lessons))
    ok, feedback = self.verifier(out)
    if ok:
        return ReflectResult(out, True, attempt, lessons)
    lessons.append(ask(self.llm, "reflexion.lesson", ...one-sentence lesson...))""",
    "reflection", "الـ Evaluator-Optimizer الحكم فيه موديل بـ rubric؛ الـ Reflexion حكمه بيئة حقيقية + ذاكرة دروس."))

P.append(pattern(
    "9", "Multi-agent Supervisor — مشرف ومتخصصين", "agent",
    "supervisor بيشوف المهمة واللوحة المشتركة (blackboard: نواتج الكل لحد دلوقتي) ويقرر مين المتخصص الجاي ويدّيله تعليمة، لحد ما يقول FINISH. "
    "كل متخصص له system prompt وأدوات ومودیل خاص (least privilege).",
    """task ─► [supervisor] ─► {next: researcher, instruction}
              ▲                       │
              │                       ▼
              └── blackboard ◄── [researcher] / [writer] / [reviewer]
        {next: FINISH, answer} ─► done        (max_turns)""",
    ["أدوار مختلفة جدا (أدوات وتعليمات وموديلات مختلفة)", "عايز تعزل الـ context لكل دور", "محتاج مراجعة من «وجهة نظر» تانية (reviewer)"],
    ["أغلى وأبطأ وأصعب في الـ debug (مين غلط؟)", "الـ supervisor ممكن يلف في دايرة", "قاعدة عملية: ابدأ بـ agent واحد وأدوات كتير، واقسم لما القياس يثبت إنه بيفرق"],
    ["enum في الـ schema: اسم متخصص غلط بيترفض ويتصلّح تلقائيا (فيه اختبار)", "max_turns وبيرجّع finished=False لو ما خلّصش", "كل متخصص بيشوف أدواته بس (ToolRegistry.subset)"],
    """d = self._decide(task, board)            # JSON: next ∈ specialists ∪ {FINISH}
if d["next"] == "FINISH":
    return SupervisorResult(d.get("answer") or board[-1][1], board, turn - 1)
spec = self.specs[d["next"]]
board.append((spec.name, self._run_specialist(spec, task, d["instruction"], board)))""",
    "multi", "أنماط قريبة مش متنفذة هنا: Handoff/Swarm (agent بيسلّم لـ agent مباشرة)، Debate، Hierarchical."))

P.append(pattern(
    "10", "Human-in-the-loop — إنسان في الحلقة", "agent",
    "أي أداة بتغيّر حاجة في العالم (كتابة ملف، إيميل، دفع، مسح) لازم تعدّي على موافقة بشرية. الـ ToolRegistry <b>بيرفض</b> أي أداة "
    "requires_approval لو مفيش approver (secure default). لو الإنسان رفض، الموديل بيستلم DENIED وبيشرح للمستخدم اللي معرفش يعمله. "
    "وفيه checkpoint علشان الموافقة ممكن تيجي بعد ساعات.",
    """LLM ─► tool_use(write_note) ─► [approver] ─ approve ─► execute
                                      │ deny
                                      └─► tool_result "DENIED ..." ─► LLM explains
        every decision ─► AuditLog (who / what / when)
        state ─► checkpoint.json ─► resume(messages) later""",
    ["أي إجراء غير قابل للتراجع أو حساس", "متطلبات compliance وتدقيق", "أرخص وأقوى ضمانة أمان"],
    ["بيبطّأ الـ flow", "approval fatigue: لو بتسأل عن كل حاجة الناس هتدوس approve من غير قراية", "اعرض الـ args كاملة للإنسان"],
    ["من غير approver = ممنوع (الاختبار test_denied_vs_approved)", "AuditLog JSONL", "approver أنواع: CLI تفاعلي / policy قواعد / scripted للاختبار", "save/load_checkpoint + ReActAgent.resume"],
    """if tool.requires_approval:
    if approver is None or not approver(tool, call.input):
        return ToolResult(call.id, f"DENIED: '{tool.name}' requires human approval ...", True)""",
    "hitl", "ده مش بديل للأنماط التانية؛ ده طبقة بتتحط فوق أي agent عنده أدوات خطيرة."))

P.append(pattern(
    "11", "Agentic RAG — بحث وإجابة بمصادر", "agent",
    "بدل RAG التقليدي (retrieve مرة واحدة ثم generate)، الـ agent نفسه بيستخدم أداة <code>search_kb</code>: يعيد صياغة السؤال ويبحث أكتر من مرة. "
    "وبعدها طبقتين تحقق: <b>(1)</b> برمجي: كل citation لازم يكون فعلا من اللي اتجاب (كشف اختلاق المصادر). <b>(2)</b> LLM grounding check: "
    "هل كل ادعاء مدعوم بالنص؟ لو لأ → محاولة تانية بالـ feedback.",
    """question ─► ReAct(search_kb) ─► answer with [doc:id#n]
                 │
   programmatic check: every citation ∈ retrieved?  ──no──┐
   LLM check: claims supported by context?          ──no──┤─► retry with problems
                 │ yes                                     │   (max 2)
                 ▼
        grounded answer + citations""",
    ["أسئلة على معرفة خاصة أو متغيرة (سياسات، docs)", "محتاج إجابات قابلة للمراجعة بمصادر", "السؤال ممكن يحتاج أكتر من بحث"],
    ["جودة الـ retrieval هي سقف جودة النظام كله", "TF-IDF هنا للتعليم؛ production = embeddings + hybrid + reranking", "المستندات نفسها مصدر هجوم (indirect injection)"],
    ["نتايج البحث بتتلف بـ &lt;untrusted_data&gt; + تنبيه للموديل (ملف security.md فيه سطر injection مزروع للتجربة)", "citation مش موجودة في الـ context = مشكلة وإعادة محاولة (فيه اختبار)", "لو مفيش بحث حصل بنقبل «مش عارف» بس"],
    """cites = list(dict.fromkeys(_CITE.findall(r.answer)))
fake = [c for c in cites if f"[{c}]" not in context]        # citation مش من النتايج؟
problems = [f"citation not in retrieved context: {c}" for c in fake]
if not problems and context:
    v = structured_call(self.llm, ... purpose="rag.verify" ..., VERIFY_SCHEMA)""",
    "rag", "ده ReAct بأداة واحدة + طبقة تحقق؛ الفرق في الـ verification مش في الـ loop."))

P.append(pattern(
    "12", "Memory Agent — agent بذاكرة", "agent",
    "مساعد محادثة بذاكرتين: <b>short-term</b> (تاريخ المحادثة + تلخيص تلقائي لما يعدّي حد التوكنز) و<b>long-term</b> (أدوات remember / recall بتخزّن "
    "حقائق بين الجلسات). الموديل نفسه بيقرر إيه يستاهل يتحفظ. التلخيص بيقطع بس عند رسايل الـ user النصية علشان ما يكسرش أزواج tool_use/tool_result.",
    """user ─► [compress if > max_tokens: old turns ─► summary] ─► ReAct(remember, recall)
long-term: remember(fact) ─► memory.json (atomic write)
           recall(query)  ─► TF-IDF top-k ─► back to the model""",
    ["مساعد شخصي أو دعم متكرر لنفس المستخدم", "محادثات طويلة", "تفضيلات لازم تتفتكر"],
    ["الذاكرة بتتلوّث (حقائق غلط أو قديمة)", "خصوصية: بيانات مستخدمين → retention وحذف وعزل لكل user", "بتكبّر الـ context"],
    ["الكتابة atomic (tmp + os.replace)", "اختبار إن الـ compress ما بيكسرش أزواج الأدوات", "الذاكرة عبر tools مش تلقائية"],
    """starts = [i for i, m in enumerate(self.messages) if m["role"] == "user" and isinstance(m["content"], str)]
cut = starts[-self.keep_turns]                  # حدّ آمن: بداية turn
self.summary = ask(self.llm, "memory.summarize", old_part_and_existing_summary)
self.messages = self.messages[cut:]""",
    "memory", "مختلف عن RAG: الـ RAG معرفة ثابتة عن العالم، والذاكرة بتتكتب من المحادثة نفسها."))

# ---------------------------------------------------------------------------------------
CSS = """
@page { size: A4; margin: 16mm 15mm 18mm 15mm; @bottom-center { content: counter(page); font-size: 9px; color:#667; } }
html, body { margin:0; padding:0; }
body { font-family: 'DejaVu Sans', sans-serif; direction: rtl; font-size: 11.5px; line-height: 1.75; color: #1b1f24; }
h1 { font-size: 30px; margin: 0 0 6px; color: #0b3d5c; }
h2 { font-size: 19px; color: #0b3d5c; border-bottom: 2px solid #0b3d5c; padding-bottom: 4px; margin: 0 0 10px; }
h3 { font-size: 13px; color: #1f6f8b; margin: 12px 0 4px; }
.num { display:inline-block; background:#0b3d5c; color:#fff; border-radius: 4px; padding: 0 8px; margin-left: 6px; }
.tag { font-size: 10px; border-radius: 10px; padding: 1px 9px; margin-right: 8px; vertical-align: middle; }
.tag.wf { background:#e1f0f7; color:#0b3d5c; } .tag.agent { background:#fde9d3; color:#8a4300; }
section.pat { break-before: page; }
pre, code { direction: ltr; unicode-bidi: embed; text-align: left; font-family: 'DejaVu Sans Mono', monospace; }
pre { white-space: pre-wrap; word-wrap: break-word; }
pre.code { background:#f4f6f8; border:1px solid #d9dee3; border-radius:4px; padding:7px 9px; font-size: 8.6px; line-height: 1.5; margin: 4px 0; }
pre.diagram { background:#eef6fa; border:1px solid #bcd9e6; border-radius:4px; padding:8px 10px; font-size: 9.2px; line-height: 1.45; margin: 8px 0; }
code { background:#f0f2f4; padding: 0 3px; border-radius: 3px; font-size: 10px; }
ul { margin: 2px 0 6px; padding-right: 18px; } li { margin-bottom: 2px; }
.two { width: 100%; } .two > div { width: 48.5%; display: inline-block; vertical-align: top; }
.label { font-weight: bold; color: #555; font-size: 10.5px; margin-top: 10px; }
.small { font-size: 9.5px; color:#667; margin-top: 2px; }
.diff { background:#fff8e1; border-right: 4px solid #f0b429; padding: 6px 10px; margin-top: 10px; }
table { border-collapse: collapse; width: 100%; font-size: 10px; margin: 8px 0; }
th { background:#0b3d5c; color:#fff; padding: 5px; } td { border:1px solid #cfd6dc; padding: 5px; vertical-align: top; }
tr:nth-child(even) td { background:#f6f9fb; }
.cover { text-align:center; padding-top: 150px; page-break-after: always; }
.cover .sub { font-size: 16px; color:#456; margin-top: 8px; }
.callout { background:#fdecea; border-right:4px solid #d93025; padding:7px 10px; margin: 8px 0; }
.ok { background:#e8f5e9; border-right:4px solid #2e7d32; padding:7px 10px; margin: 8px 0; }
"""

cover = """<div class="cover"><h1>agents-lab</h1>
<div class="sub">دليل شامل لأنماط الـ LLM Agents</div>
<div class="sub">13 pattern · بنية production · من غير أي framework</div>
<div class="small" style="margin-top:40px">كل مثال هنا طالع من كود المشروع الفعلي وتشغيله الفعلي</div></div>"""

intro = """
<h2>0. إزاي تقرأ الدليل ده</h2>
<p>المشروع عبارة عن مكتبة صغيرة (حوالي 2500 سطر Python، <b>stdlib بس</b>) فيها كل نمط agent معروف، ومركّبة فوق نفس البنية التحتية اللي بتلاقيها في أي نظام production:
retries، budgets، cache، guardrails، tracing، tests. كل ملف في أوله docstring بيشرح (إيه هو · امتى تستخدمه · إيه عيبه)، والدليل ده بيشرح نفس الحاجات بتفصيل وبمخرجات تشغيل حقيقية.</p>
<h3>القاعدة الذهبية: مين اللي بيتحكم في المسار؟</h3>
<table><tr><th>النوع</th><th>مين بيقرر الخطوة الجاية؟</th><th>أمثلة هنا</th><th>التوقّع</th></tr>
<tr><td><b>Workflow</b></td><td>الكود (مسارات مكتوبة مسبقا)</td><td>Chaining, Routing, Parallelization, Orchestrator, Evaluator-Optimizer</td><td>عالي، سهل الاختبار</td></tr>
<tr><td><b>Agent</b></td><td>الموديل نفسه في loop</td><td>ReAct, Plan-and-Execute, Reflexion, Supervisor, RAG, Memory</td><td>أقل، محتاج حدود وobservability</td></tr></table>
<div class="ok"><b>نصيحة:</b> ابدأ بأبسط حاجة (call واحدة) ← workflow ← agent، ولا تطلع لمستوى أعلى إلا لما تقيس إن اللي تحته مش كفاية. كل مستوى بيزوّد تكلفة وبيقلل التوقّع.</div>

<h3>طريقة التشغيل</h3>
""" + code("""python3 -m agentlab list                 # قائمة الـ 13 demo
python3 -m agentlab demo react          # أوفلاين بالـ mock: نتيجة + trace + metrics
python3 -m agentlab all
python3 -m unittest discover -s tests -t .    # 55 اختبار
python3 -m agentlab demo react --live   # موديل حقيقي (محتاج ANTHROPIC_API_KEY في .env)""") + """
<div class="callout"><b>صراحة مهمة:</b> الـ demos الافتراضية بتشتغل على <b>MockLLM</b> (موديل مزيّف deterministic) علشان تشوف شكل الـ flow وتتأكد إن الكود سليم من غير فلوس. 
ده بيثبت إن <u>منطق الـ patterns</u> صح (loops, gates, retries, parsing, error handling) لكنه <u>مش</u> بيقيس جودة إجابات موديل حقيقي. 
وضع <code>--live</code> متكتب ومتختبر ضد سيرفر HTTP محلي (شكل الـ request، تصنيف الأخطاء، الـ retry) لكن <b>ماتجرّبش على الـ API الحقيقي</b> في بيئة البناء. 
أسماء الموديلات الافتراضية في <code>config.py</code> (قابلة للتغيير من .env) راجعها قبل التشغيل.</div>
"""

arch = """
<section class="pat"><h2>1. معمارية المشروع</h2>
""" + box("""agentlab/
├── patterns/                    ← الـ 12 pattern (كل واحد ملف + docstring)
├── pipeline.py                  ← الـ Assistant: كل الأنماط متركّبة (Pattern 13)
├── tools.py                     ← Tool registry: validation, approval, timeout, parallel
├── guardrails.py                ← input / output / PII / untrusted data / rate limit
├── structured.py                ← JSON من الموديل: parse + validate + repair loop
├── memory.py   retrieval.py     ← ذاكرة المحادثة والطويلة + TF-IDF
├── observability.py             ← trace tree + metrics + JSON logs
├── parallel.py  schema.py       ← تنفيذ متوازي آمن + JSON-schema validator
├── llm/ base · anthropic_client · middleware · mock
└── config.py  errors.py  types.py  demos.py  demo_mock.py  __main__.py""") + """
<h3>طبقات الـ LLM client (Decorator pattern)</h3>
""" + box("""pattern code ─► Observed ─► Cached ─► Budgeted ─► Resilient ─► AnthropicClient ─► HTTPS
                 trace+     skip if     max tokens   retry+backoff   urllib only
                 metrics    temp>0      / calls      +circuit breaker
(الترتيب مقصود: الـ cache hit يبان في الـ trace ومش بيتحسب من الميزانية)""") + """
<table><tr><th>الطبقة</th><th>بتحل إيه؟</th><th>فين؟</th></tr>
<tr><td>Resilient</td><td>429/5xx/network مؤقتة: retry بـ exponential backoff + jitter + احترام Retry-After + circuit breaker لما المزوّد يقع</td><td>llm/middleware.py</td></tr>
<tr><td>Budgeted</td><td>agent بيلف في loop = فاتورة مفتوحة. حد أقصى للتوكنز وعدد الـ calls (BudgetExceeded)</td><td>llm/middleware.py</td></tr>
<tr><td>Cached</td><td>نفس الـ request (temperature=0) ما بيتدفعش مرتين</td><td>llm/middleware.py</td></tr>
<tr><td>Observed</td><td>span + metrics لكل call (purpose, tokens, latency, cached)</td><td>llm/middleware.py</td></tr>
<tr><td>Tool registry</td><td>args غلط، أداة بتهنّج، output ضخم، أداة خطيرة: كلها بتتحوّل لـ tool_result مفيد بدل ما الـ agent يقع</td><td>tools.py</td></tr>
<tr><td>Guardrails</td><td>طول + prompt injection (heuristic) + PII redaction + &lt;untrusted_data&gt; + rate limiter</td><td>guardrails.py</td></tr>
<tr><td>Structured output</td><td>الموديل ساعات يرجّع JSON ناقص أو جوه fences: بنرجّعله رسالة الخطأ ونطلب إصلاح</td><td>structured.py</td></tr>
</table>
<div class="callout"><b>الـ guardrails regex مش كفاية لوحدها.</b> خصم شاطر بيتخطاها. الدفاع الحقيقي: أقل صلاحيات للأدوات (ToolRegistry.subset)، موافقة بشرية على الإجراءات الخطيرة، وتعامل مع أي نص خارجي كـ data مش تعليمات.</div>
<h3>الـ Observability: ازاي تعرف الـ agent عمل إيه؟</h3>
<p>كل call وكل أداة وكل step بتتسجّل كـ span في شجرة (زي OpenTelemetry مبسطة)، وتقدر تكتبها JSONL بـ <code>AGENTLAB_TRACE_FILE</code>. مثال من الـ pipeline الكامل (طلب واحد اتوجّه لـ RAG):</p>
""" + "</section>"

# pipeline trace slice
_out, _tree, _t = run("pipeline")
_slice = []
lines_ = _tree.splitlines()
for i, ln in enumerate(lines_):
    if "route=kb" in ln:
        j = i + 1
        while j < len(lines_) and not lines_[j].startswith("•"):
            j += 1
        _slice = ["• assistant.handle"] + lines_[i:j]
        break
arch = arch.replace("</section>", code("\n".join(_slice[:16])) + "</section>")

compare = """
<section class="pat"><h2>2. مقارنة شاملة</h2>
<table><tr><th>Pattern</th><th>مين بيتحكم</th><th>LLM calls</th><th>Latency</th><th>التكلفة</th><th>التوقّع</th><th>الأنسب لـ</th></tr>
<tr><td>Chaining</td><td>الكود</td><td>N ثابت</td><td>متوسطة</td><td>متوسطة</td><td>عالي</td><td>خطوات معروفة (outline→draft)</td></tr>
<tr><td>Routing</td><td>الموديل يصنّف</td><td>2</td><td>منخفضة</td><td>منخفضة</td><td>عالي</td><td>أنواع طلبات متميزة، توفير فلوس</td></tr>
<tr><td>Parallel</td><td>الكود</td><td>N متوازي</td><td>منخفضة (توازي)</td><td>عالية (×N)</td><td>عالي</td><td>مهام مستقلة / قرار حساس</td></tr>
<tr><td>Orchestrator</td><td>الموديل يقسّم</td><td>2 + عدد المهام</td><td>متوسطة</td><td>عالية</td><td>متوسط</td><td>مهام مفتوحة ومستقلة</td></tr>
<tr><td>Eval-Optimizer</td><td>الكود (loop)</td><td>2 × دورات</td><td>عالية</td><td>عالية</td><td>متوسط</td><td>جودة بمعيار واضح</td></tr>
<tr><td>ReAct</td><td>الموديل</td><td>غير محدد (≤ max_steps)</td><td>متغيرة</td><td>متغيرة</td><td>منخفض</td><td>أدوات وخطوات مش معروفة</td></tr>
<tr><td>Plan-Execute</td><td>الموديل (خطة)</td><td>1 + خطوات × ReAct + 1</td><td>عالية</td><td>عالية</td><td>متوسط</td><td>مهام طويلة متتابعة</td></tr>
<tr><td>Reflexion</td><td>الكود + verifier</td><td>2 × محاولات</td><td>متوسطة</td><td>متوسطة</td><td>متوسط</td><td>لما فيه tests / validator</td></tr>
<tr><td>Supervisor</td><td>الموديل</td><td>كتير</td><td>عالية</td><td>الأعلى</td><td>منخفض</td><td>أدوار متخصصة</td></tr>
<tr><td>Agentic RAG</td><td>الموديل + تحقق</td><td>2-3 + verify</td><td>متوسطة</td><td>متوسطة</td><td>متوسط</td><td>أسئلة على معرفة خاصة بمصادر</td></tr>
</table>
<h3>شجرة القرار: أستخدم إيه؟</h3>
""" + box("""هل call واحدة بـ prompt كويس تكفي؟ ───────────────► yes ─► خلاص. (ولا pattern)
        │ no
المسار معروف قبل ما أبدأ؟
   ├─ yes: خطوات ورا بعض ──────────► Prompt Chaining
   │       أنواع طلبات مختلفة ──────► Routing
   │       مهام مستقلة ─────────────► Parallelization (sectioning)
   │       قرار حساس ───────────────► Parallelization (voting)
   │       عايز جودة بمعيار ────────► Evaluator-Optimizer
   └─ no:  المهام الفرعية مستقلة ───► Orchestrator-Workers
           محتاج أدوات + خطوات ديناميكية ► ReAct
              ├─ مهمة طويلة ────────► Plan-and-Execute
              ├─ فيه tests/verifier ─► Reflexion
              ├─ معرفة خاصة ─────────► Agentic RAG
              ├─ أدوار متخصصة ───────► Multi-agent (بعد ما تقيس)
              └─ أي إجراء خطير ──────► + Human-in-the-loop (دايما)""") + """
</section>"""

pipe = """
<section class="pat"><h2><span class="num">13</span> الـ Pipeline الكامل — الأنماط بتتركّب مش بتتنافس</h2>
<p>في الواقع الأنماط مش بدائل لبعض. <code>pipeline.py</code> بيركّبها في نظام واحد زي الـ production: الراوتر (Pattern 2) بموديل رخيص بيوزّع، وكل مسار بيستخدم نمط مختلف، وكله ملفوف بـ guardrails.</p>
""" + box("""request ─► RateLimiter ─► InputGuard ─► Router(fast model)
                                         ├─ tools   ─► ReActAgent
                                         ├─ kb      ─► AgenticRAG (+ citations check)
                                         ├─ complex ─► PlanAndExecute
                                         └─ chat    ─► direct reply
        ─► OutputGuard (PII redaction · length) ─► Reply
        errors: GuardrailViolation / BudgetExceeded / AgentLabError ─► رد آمن للمستخدم (مش stack trace)""") + out_block("pipeline", False, 40) + """
<div class="small">لاحظ: طلب الـ prompt-injection اتوقف عند الـ InputGuard (route=- و ok=False) ومادخلش للموديل أصلا.</div>
</section>"""

prod = """
<section class="pat"><h2>3. إيه اللي في المشروع، وإيه اللي لسه ناقص قبل الـ production الحقيقي؟</h2>
<div class="two"><div><h3>موجود ومتختبر (55 test)</h3><ul>
<li>retry/backoff/circuit breaker، budgets، cache</li><li>tool validation / approval / timeout / truncation</li>
<li>loop detection + graceful max-steps</li><li>structured output repair loop</li>
<li>guardrails (input, PII, untrusted data, rate limit)</li><li>tracing + metrics + JSON logs</li>
<li>مسار الـ HTTP الحقيقي مختبر ضد سيرفر محلي</li><li>zero dependencies</li></ul></div>
<div><h3>ناقص (لازم تضيفه بنفسك)</h3><ul>
<li><b>اختبار على API حقيقي</b> + قياس جودة (evals)</li>
<li><b>Sandbox حقيقي</b> لتنفيذ الكود (container / gVisor)</li>
<li>Async + streaming (هنا threads متزامنة)</li>
<li>تخزين persistent لـ checkpoints / memory (DB بدل JSON) وعزل لكل user</li>
<li>Vector DB + embeddings بدل TF-IDF</li>
<li>Auth وmulti-tenancy وسياسات retention للبيانات</li>
<li>Eval datasets لقياس دقة الراوتر والـ judge</li>
<li>OpenTelemetry exporter حقيقي</li></ul></div></div>
<h3>تمارين تعلّم (مرتبة)</h3>
<ul><li>شغّل <code>demo react</code> ثم <code>demo plan</code> وقارن شجرة الـ trace: كام LLM call لكل واحد؟</li>
<li>في <code>tests/test_patterns.py</code> اكسر حاجة (مثلا شيل loop detection) وشوف أنهي test بيقع.</li>
<li>أضف أداة جديدة (مثلا <code>read_file</code> read-only) في <code>tools.py</code> وسجّلها في <code>default_registry</code>.</li>
<li>غيّر <code>min_confidence</code> في الراوتر وشوف إزاي الـ fallback بيتأثر.</li>
<li>اعمل verifier جديد للـ Reflexion (مثلا: JSON schema validator) بدل python tests.</li>
<li>شغّل <code>--live</code> بميزانية صغيرة (<code>AGENTLAB_BUDGET_CALLS=20</code>) وقارن سلوك الموديل الحقيقي بالـ mock.</li></ul>
</section>"""


mvc = """
<section class="pat"><h2><span class="num">+</span> MVC — طبقة التطبيق (web/)</h2>
<p>المشروع كان library بس. دلوقتي فيه تطبيق ويب كامل بنمط <b>MVC</b>، بـ <code>http.server</code> من الـ stdlib، علشان تشوف الفصل بين المسؤوليات عمليا:</p>
""" + box("""HTTP request
   │
   ▼
[server.py]  محوّل رفيع (threads, body limit, timeouts)  ← مفيش منطق
   │
   ▼
[Controller]  routing · validation · هوية المستخدم · ترجمة الأخطاء لـ HTTP status · request-id
   │  ينده
   ▼
[Model: ChatModel]  guards · rate limit · ChatAssistant (short + long memory) · Assistant pipeline
   │  يرجّع بيانات
   ▼
[View]  JsonView / HtmlView / TextView(metrics)  ← بيحوّل الداتا لتمثيل، من غير منطق""") + """
<table><tr><th>الطبقة</th><th>تعرف إيه؟</th><th>ما تعرفش إيه؟</th><th>الملف</th></tr>
<tr><td>Model</td><td>الجلسات، الذاكرة، الـ agents، الـ guardrails</td><td>HTTP و HTML</td><td>web/models.py</td></tr>
<tr><td>View</td><td>شكل الرد (JSON/HTML/نص)</td><td>إزاي الرد اتحسب</td><td>web/views.py</td></tr>
<tr><td>Controller</td><td>الـ routes والـ status codes</td><td>إزاي الـ agent بيشتغل</td><td>web/controllers.py</td></tr></table>
<h3>الـ endpoints</h3>""" + code("""GET    /                 صفحة شات (HTML)          GET /health · GET /metrics
POST   /chat             محادثة بذاكرة (short + long) {"message": "...", "session_id": "..."}
POST   /ask              سؤال واحد عبر الـ pipeline (Router + patterns)
GET    /sessions/{id}    DELETE /sessions/{id}
GET    /memory           الذاكرة الطويلة للمستخدم    DELETE /memory/{id}   (حق الحذف)""") + """
<h3>الذاكرة بنوعيها (موجودة من الأول، وقوّيناها)</h3>
<table><tr><th>النوع</th><th>بيتخزن فين</th><th>الإدارة</th></tr>
<tr><td><b>Short-term</b>: تاريخ المحادثة</td><td><code>ConversationMemory</code> جوه كل Session</td><td>تلخيص تلقائي لما يعدّي حد التوكنز، وبيقطع عند حدود الـ turn بس علشان ما يكسرش tool_use/tool_result. الجلسة نفسها لها TTL وحد أقصى للعدد</td></tr>
<tr><td><b>Long-term</b>: حقائق بين الجلسات</td><td><code>LongTermMemory</code> ملف لكل user</td><td>الموديل يقرر يحفظ (remember) ويسترجع (recall). <b>عزل لكل user</b> · <b>forget</b> (حق الحذف) · <b>prune(ttl)</b> سياسة retention · ids ثابتة · كتابة atomic</td></tr></table>
<div class="ok"><b>اختبارات بتثبت الأمان:</b> جلسة مستخدم تاني بترجع 404 (مش 403 علشان ما نأكدش وجودها)، user id فيه <code>../</code> مرفوض (path traversal)، الـ HTML بيستخدم textContent مش innerHTML (XSS)، الـ 500 ما بيسرّبش stack trace، 413 على body كبير، 429 + Retry-After، 503 لما الميزانية تخلص.</div>
<div class="callout"><b>تحذير:</b> الهوية هنا header اسمه <code>X-User-Id</code> للتعلم بس، أي حد يقدر يزوّره. في production لازم authentication حقيقي (JWT/OAuth) وتاخد الـ user_id من الـ token. والجلسات in-memory (بتضيع لو السيرفر اتعمله restart) فمحتاج DB.</div>
""" + code("python3 -m agentlab serve --port 8000     # افتح http://127.0.0.1:8000") + """
</section>"""

import html as _h
def _md(t):
    out=[]; ul=False
    for ln in t.splitlines():
        if ln.startswith("# "): continue
        if ln.startswith("## "):
            if ul: out.append("</ul>"); ul=False
            out.append(f"<h3>{_h.escape(ln[3:])}</h3>")
        elif ln.startswith("- "):
            if not ul: out.append("<ul>"); ul=True
            out.append(f"<li>{_h.escape(ln[2:])}</li>")
        elif ln.strip():
            if ul: out.append("</ul>"); ul=False
            out.append(f"<p>{_h.escape(ln)}</p>")
    if ul: out.append("</ul>")
    return "".join(out).replace("**","")
roadmap = '<section class="pat"><h2>خارطة المذاكرة</h2>' + _md(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"STUDY_ROADMAP.md"),encoding="utf-8").read()) + "</section>"

body = cover + "<section>" + intro + "</section>" + arch + "".join(P[:5]) + "".join(P[5:]) + pipe + mvc + compare + prod + roadmap
doc = f'<!doctype html><html lang="ar" dir="rtl"><head><meta charset="utf-8"><style>{CSS}</style></head><body dir="rtl">{body}</body></html>'

here = os.path.dirname(os.path.abspath(__file__))
hp = os.path.join(here, "guide.html")
open(hp, "w", encoding="utf-8").write(doc)
pdf = os.path.join(here, "agents-lab-guide.pdf")
from weasyprint import HTML
HTML(filename=hp).write_pdf(pdf)
print("built", pdf, os.path.getsize(pdf))
