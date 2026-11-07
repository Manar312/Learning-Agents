"""
web/views.py — الـ V في MVC: بيحوّل بيانات الـ Model لتمثيل (JSON / HTML / نص metrics).

الـ View ما بيعملش منطق شغل ولا بيكلّم الـ LLM. بياخد داتا جاهزة ويرجّع Response.
فايدة الفصل: تغيّر شكل الرد (JSON → HTML → Slack message) من غير ما تلمس الـ Model أو الـ Controller.
ملحوظة أمان: صفحة الـ HTML بتعرض ردود الموديل بـ textContent (مش innerHTML) علشان مفيش XSS.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from ..observability import metrics


@dataclass
class Response:
    status: int
    body: bytes
    content_type: str = "application/json; charset=utf-8"
    headers: dict = field(default_factory=dict)


class JsonView:
    @staticmethod
    def ok(data: dict, status: int = 200, request_id: str = "") -> Response:
        return Response(status, json.dumps({**data, "request_id": request_id}, ensure_ascii=False).encode(),
                        headers={"X-Request-Id": request_id})

    @staticmethod
    def error(status: int, code: str, message: str, request_id: str = "") -> Response:
        return Response(status, json.dumps({"error": {"code": code, "message": message}, "request_id": request_id},
                                           ensure_ascii=False).encode(), headers={"X-Request-Id": request_id})

    @staticmethod
    def session(s) -> dict:
        return {"session_id": s.id, "user_id": s.user_id, "turns": [{"role": t.role, "text": t.text} for t in s.turns]}


class TextView:
    @staticmethod
    def metrics() -> Response:
        t = metrics.totals()
        lines = [f"agentlab_llm_calls_total {t['calls']}", f"agentlab_llm_cached_total {t['cached']}",
                 f"agentlab_tokens_in_total {t['in']}", f"agentlab_tokens_out_total {t['out']}"]
        for name, n in metrics.tools.items():
            lines.append(f'agentlab_tool_calls_total{{tool="{name}"}} {n}')
        return Response(200, ("\n".join(lines) + "\n").encode(), "text/plain; version=0.0.4")


_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>agents-lab chat</title><style>
:root{--bg:#fff;--fg:#1b1f24;--card:#f4f6f8;--me:#dbeafe;--accent:#0b3d5c}
@media(prefers-color-scheme:dark){:root{--bg:#14181c;--fg:#e8eaed;--card:#222830;--me:#1e3a5f;--accent:#7cc4e8}}
body{font-family:system-ui,sans-serif;background:var(--bg);color:var(--fg);max-width:640px;margin:0 auto;padding:16px}
#log{min-height:260px;display:flex;flex-direction:column;gap:8px;margin-bottom:12px}
.m{padding:8px 12px;border-radius:10px;background:var(--card);white-space:pre-wrap}.m.me{background:var(--me);align-self:flex-end}
form{display:flex;gap:8px}input{flex:1;padding:10px;border-radius:8px;border:1px solid #8884;background:var(--bg);color:var(--fg)}
button{padding:10px 16px;border:0;border-radius:8px;background:var(--accent);color:var(--bg);cursor:pointer}
small{opacity:.7}</style></head><body><h3>agents-lab chat</h3>
<small>user: <input id="uid" value="demo" style="width:110px;flex:none"> (X-User-Id — بديل مؤقت للـ auth)</small>
<div id="log"></div><form id="f"><input id="q" autocomplete="off" placeholder="اكتب رسالة..."><button>Send</button></form>
<script>
let sid=null;const log=document.getElementById('log');
function add(t,c){const d=document.createElement('div');d.className='m '+c;d.textContent=t;log.appendChild(d)}
document.getElementById('f').onsubmit=async e=>{e.preventDefault();const q=document.getElementById('q');const text=q.value.trim();if(!text)return;
add(text,'me');q.value='';
const r=await fetch('/chat',{method:'POST',headers:{'Content-Type':'application/json','X-User-Id':document.getElementById('uid').value},
body:JSON.stringify({message:text,session_id:sid})});const j=await r.json();
if(r.ok){sid=j.session_id;add(j.answer,'bot')}else add('Error: '+j.error.message,'bot')};
</script></body></html>"""


class HtmlView:
    @staticmethod
    def chat_page() -> Response:
        return Response(200, _PAGE.encode(), "text/html; charset=utf-8",
                        {"Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'"})
