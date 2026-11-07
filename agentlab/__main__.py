"""
CLI:
  python -m agentlab list
  python -m agentlab demo react            # أوفلاين بالـ mock
  python -m agentlab demo react --live     # بموديل حقيقي (محتاج ANTHROPIC_API_KEY)
  python -m agentlab all
  python -m agentlab serve --port 8000     # تطبيق ويب MVC (mock؛ أضف --live لموديل حقيقي)
"""
from __future__ import annotations

import argparse
import sys

from .config import Config
from .demo_mock import build_demo_llm
from .demos import DEMOS
from .llm import AnthropicClient, build_client
from .observability import metrics, reset_observability, setup_logging, tracer


def run_demo(name: str, cfg: Config, live: bool, show_trace: bool) -> None:
    title, fn = DEMOS[name]
    reset_observability(cfg.trace_file)
    base = AnthropicClient(cfg.api_key or "", cfg.model_smart, cfg.timeout_s) if live else build_demo_llm()
    llm = build_client(base, max_retries=cfg.max_retries, budget_tokens=cfg.budget_tokens,
                       budget_calls=cfg.budget_calls, cache=cfg.cache)
    print(f"\n{'=' * 78}\n {title}  ({'LIVE' if live else 'mock'})\n{'=' * 78}")
    print(fn(llm, cfg))
    if show_trace:
        print(f"\n--- trace ---\n{tracer.tree()}")
    print(f"\n--- metrics ---\n{metrics.report(cfg.price_in_per_mtok, cfg.price_out_per_mtok)}")


def serve(cfg: Config, host: str, port: int, live: bool) -> int:
    from .retrieval import TfidfIndex
    from .web import ChatModel, Controller, make_server
    setup_logging(cfg.log_level)
    if live and not cfg.api_key:
        print("ANTHROPIC_API_KEY is required for --live", file=sys.stderr)
        return 2
    base = AnthropicClient(cfg.api_key or "", cfg.model_smart, cfg.timeout_s) if live else build_demo_llm()
    llm = build_client(base, max_retries=cfg.max_retries, budget_tokens=cfg.budget_tokens,
                       budget_calls=cfg.budget_calls, cache=cfg.cache)
    model = ChatModel(llm, TfidfIndex.from_dir(cfg.kb_dir), smart=cfg.model_smart, fast=cfg.model_fast)
    srv = make_server(Controller(model), host, port)
    print(f"serving on http://{host}:{port}  ({'LIVE' if live else 'mock'})  Ctrl+C to stop")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        srv.shutdown()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="agentlab")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sv = sub.add_parser("serve")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--live", action="store_true")
    for c in ("demo", "all"):
        s = sub.add_parser(c)
        if c == "demo":
            s.add_argument("name", choices=list(DEMOS))
        s.add_argument("--live", action="store_true")
        s.add_argument("--no-trace", action="store_true")
        s.add_argument("-v", "--verbose", action="store_true")
    a = p.parse_args(argv)
    cfg = Config.from_env()
    if a.cmd == "list":
        for k, (t, _) in DEMOS.items():
            print(f"{k:<13} {t}")
        return 0
    if a.cmd == "serve":
        return serve(cfg, a.host, a.port, a.live)
    setup_logging("INFO" if a.verbose else cfg.log_level)
    if a.live and not cfg.api_key:
        print("ANTHROPIC_API_KEY is required for --live", file=sys.stderr)
        return 2
    for name in ([a.name] if a.cmd == "demo" else DEMOS):
        run_demo(name, cfg, a.live, not a.no_trace)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
