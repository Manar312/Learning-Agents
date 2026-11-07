"""
web/controllers.py — الـ C في MVC: بياخد الـ request، بيتحقق منه، بينده الـ Model، وبيختار الـ View.

مسؤوليات الـ Controller (وبس): routing · parsing + validation للمدخلات · هوية المستخدم · ترجمة الأخطاء لـ HTTP status ·
request-id. مفيش هنا منطق agents ولا شكل HTML.
الـ Controller مش معتمد على http.server (handle(method, path, headers, body) → Response) فبيتختبر من غير sockets،
وتقدر تحطه ورا أي server (ASGI / WSGI / Lambda).

⚠ الهوية هنا = header اسمه X-User-Id (للتعلم فقط). في production لازم authentication حقيقي (JWT / OAuth / session)
   وحدّد الـ user_id من الـ token مش من header ممكن أي حد يزوّره.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Callable

from ..errors import AgentLabError, BudgetExceeded, GuardrailViolation, NotFound, RateLimited
from ..observability import log, tracer
from .models import ChatModel
from .views import HtmlView, JsonView, Response, TextView


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status, self.code = status, code


class Controller:
    MAX_BODY = 16_384

    def __init__(self, model: ChatModel):
        self.model = model
        self.routes: list[tuple[str, re.Pattern, Callable]] = [
            ("GET", re.compile(r"^/$"), self.page),
            ("GET", re.compile(r"^/health$"), self.health),
            ("GET", re.compile(r"^/metrics$"), self.metrics),
            ("POST", re.compile(r"^/chat$"), self.chat),
            ("POST", re.compile(r"^/ask$"), self.ask),
            ("GET", re.compile(r"^/sessions/(?P<sid>[\w-]{1,64})$"), self.get_session),
            ("DELETE", re.compile(r"^/sessions/(?P<sid>[\w-]{1,64})$"), self.delete_session),
            ("GET", re.compile(r"^/memory$"), self.get_memory),
            ("DELETE", re.compile(r"^/memory/(?P<mid>\d{1,9})$"), self.forget),
        ]

    # ------------------------------------------------------------ dispatch
    def handle(self, method: str, path: str, headers: dict, body: bytes = b"") -> Response:
        rid = uuid.uuid4().hex[:12]
        headers = {k.lower(): v for k, v in headers.items()}
        path = path.split("?", 1)[0]
        try:
            with tracer.span("http", method=method, path=path):
                path_matched = False
                for m, rx, fn in self.routes:
                    mt = rx.match(path)
                    if not mt:
                        continue
                    path_matched = True
                    if m == method:
                        return fn(_Req(headers, body, mt.groupdict(), rid))
                if path_matched:
                    raise ApiError(405, "method_not_allowed", f"{method} not allowed here")
                raise ApiError(404, "not_found", "no such route")
        except ApiError as e:
            return JsonView.error(e.status, e.code, str(e), rid)
        except ValueError as e:
            return JsonView.error(400, "bad_request", str(e), rid)
        except GuardrailViolation as e:
            return JsonView.error(422, "guardrail", str(e), rid)
        except RateLimited as e:
            r = JsonView.error(429, "rate_limited", str(e), rid)
            r.headers["Retry-After"] = "1"
            return r
        except NotFound as e:
            return JsonView.error(404, "not_found", str(e), rid)
        except BudgetExceeded:
            return JsonView.error(503, "budget_exceeded", "service budget reached, try later", rid)
        except AgentLabError as e:
            log.error("request %s failed: %s", rid, e)
            return JsonView.error(502, "upstream_error", "upstream model error", rid)
        except Exception:                                   # noqa: BLE001 — آخر خط دفاع: ما نسرّبش stack trace للعميل
            log.exception("unhandled error in request %s", rid)
            return JsonView.error(500, "internal", "internal error", rid)

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _user(req: "_Req") -> str:
        return req.headers.get("x-user-id", "anon")

    @staticmethod
    def _json(req: "_Req") -> dict:
        if len(req.body) > Controller.MAX_BODY:
            raise ApiError(413, "too_large", f"body over {Controller.MAX_BODY} bytes")
        try:
            d = json.loads(req.body or b"{}")
        except json.JSONDecodeError as e:
            raise ApiError(400, "bad_json", f"invalid JSON: {e.msg}")
        if not isinstance(d, dict):
            raise ApiError(400, "bad_json", "body must be a JSON object")
        return d

    @staticmethod
    def _message(d: dict) -> str:
        m = d.get("message")
        if not isinstance(m, str) or not m.strip():
            raise ApiError(400, "bad_request", "'message' (non-empty string) is required")
        return m

    # ------------------------------------------------------------ actions
    def page(self, req): return HtmlView.chat_page()
    def metrics(self, req): return TextView.metrics()
    def health(self, req): return JsonView.ok({"status": "ok", "sessions": len(self.model.store)}, request_id=req.rid)

    def chat(self, req):
        d = self._json(req)
        sid = d.get("session_id")
        if sid is not None and not isinstance(sid, str):
            raise ApiError(400, "bad_request", "'session_id' must be a string")
        sess, answer, report = self.model.chat(self._user(req), self._message(d), sid)
        return JsonView.ok({"session_id": sess.id, "answer": answer, "guard": report}, request_id=req.rid)

    def ask(self, req):
        r = self.model.ask(self._user(req), self._message(self._json(req)))
        return JsonView.ok({"answer": r.text, "route": r.route, "ok": r.ok}, request_id=req.rid)

    def get_session(self, req):
        return JsonView.ok(JsonView.session(self.model.store.get(req.params["sid"], self._user(req))), request_id=req.rid)

    def delete_session(self, req):
        self.model.store.delete(req.params["sid"], self._user(req))
        return JsonView.ok({"deleted": True}, request_id=req.rid)

    def get_memory(self, req):
        return JsonView.ok({"items": self.model.memory(self._user(req))}, request_id=req.rid)

    def forget(self, req):
        self.model.forget(self._user(req), int(req.params["mid"]))
        return JsonView.ok({"deleted": True}, request_id=req.rid)


class _Req:
    def __init__(self, headers: dict, body: bytes, params: dict, rid: str):
        self.headers, self.body, self.params, self.rid = headers, body, params, rid
