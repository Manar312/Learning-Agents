import json, threading, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from agentlab.errors import LLMError, RetryableLLMError
from agentlab.llm import AnthropicClient, Resilient
from agentlab.types import LLMRequest

STATE = {"seen": [], "queue": []}


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        STATE["seen"].append(({k.lower(): v for k, v in self.headers.items()}, body))
        code, payload, extra = STATE["queue"].pop(0)
        self.send_response(code)
        for k, v in extra.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())

    def log_message(self, *a):
        pass


class ClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_port}/v1/messages"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        STATE["seen"].clear(); STATE["queue"].clear()
        self.c = AnthropicClient("k-test", "model-x", timeout_s=5, url=self.url)
        self.req = LLMRequest(messages=[{"role": "user", "content": "hi"}], system="sys", max_tokens=50,
                              tools=[{"name": "t", "description": "d", "input_schema": {"type": "object"}}],
                              tool_choice="none", stop_sequences=["X"])

    def test_request_shape_and_parsing(self):
        STATE["queue"].append((200, {"content": [{"type": "text", "text": "hello"},
                                                 {"type": "tool_use", "id": "tu1", "name": "t", "input": {"a": 1}}],
                                     "stop_reason": "tool_use", "usage": {"input_tokens": 7, "output_tokens": 3},
                                     "model": "model-x"}, {}))
        r = self.c.complete(self.req)
        headers, body = STATE["seen"][0]
        self.assertEqual(headers["x-api-key"], "k-test"); self.assertIn("anthropic-version", headers)
        self.assertEqual((body["model"], body["system"], body["tool_choice"], body["stop_sequences"]),
                         ("model-x", "sys", {"type": "none"}, ["X"]))
        self.assertEqual((r.text, r.tool_calls[0].name, r.tool_calls[0].input, r.usage.total), ("hello", "t", {"a": 1}, 10))
        self.assertEqual(r.content[1]["type"], "tool_use")

    def test_error_classification_and_retry_after(self):
        STATE["queue"].append((429, {"error": "slow"}, {"retry-after": "2"}))
        with self.assertRaises(RetryableLLMError) as cm:
            self.c.complete(self.req)
        self.assertEqual(cm.exception.retry_after, 2.0)
        STATE["queue"].append((400, {"error": "bad"}, {}))
        with self.assertRaises(LLMError) as cm2:
            self.c.complete(self.req)
        self.assertNotIsInstance(cm2.exception, RetryableLLMError)

    def test_resilient_recovers_after_529(self):
        STATE["queue"] += [(529, {"e": 1}, {}), (200, {"content": [{"type": "text", "text": "ok"}], "usage": {}}, {})]
        slept = []
        self.assertEqual(Resilient(self.c, sleep=slept.append).complete(self.req).text, "ok")
        self.assertEqual(len(slept), 1)

    def test_missing_key(self):
        with self.assertRaises(LLMError):
            AnthropicClient("", "m")


if __name__ == "__main__":
    unittest.main()
