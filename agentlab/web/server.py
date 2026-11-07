"""
web/server.py — محوّل رفيع بين http.server (stdlib) والـ Controller. مفيش منطق هنا.

بيعمل: threaded server، حد لحجم الـ body قبل ما نقراه، timeout للـ socket (حماية من slowloris)، وlogging للـ access.
للـ production الحقيقي حطه ورا reverse proxy (nginx / ALB) وبـ TLS، أو انقل الـ Controller لـ ASGI server.
"""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ..observability import log
from .controllers import Controller


def make_server(controller: Controller, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        timeout = 30
        protocol_version = "HTTP/1.1"

        def _run(self):
            n = int(self.headers.get("content-length") or 0)
            if n > Controller.MAX_BODY:
                body = b"x" * (Controller.MAX_BODY + 1)           # الـ controller هيرد 413 من غير ما نقرأ الـ body كله
            else:
                body = self.rfile.read(n) if n else b""
            resp = controller.handle(self.command, self.path, dict(self.headers), body)
            self.send_response(resp.status)
            self.send_header("Content-Type", resp.content_type)
            self.send_header("Content-Length", str(len(resp.body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in resp.headers.items():
                self.send_header(k, v)
            if n > Controller.MAX_BODY:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(resp.body)

        do_GET = do_POST = do_DELETE = _run

        def log_message(self, fmt, *args):
            log.info("access: " + fmt % args)

    return ThreadingHTTPServer((host, port), Handler)
