import http.server
import json
import threading

import pytest

from translator import USER_AGENT, make_openai_client


class _Handler(http.server.BaseHTTPRequestHandler):
    seen = []

    def do_POST(self):
        self.seen.append(dict(self.headers))
        body = json.dumps({
            "id": "x", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def server():
    srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()
    srv.server_close()


def test_requests_carry_app_agent_without_sdk_fingerprint(server):
    client = make_openai_client(server, "k", "none", timeout=5)
    client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])
    client.close()
    headers = {k.lower(): v for k, v in _Handler.seen[-1].items()}
    assert headers["user-agent"] == USER_AGENT
    assert USER_AGENT.startswith("LiveTranslate/")
    assert not [k for k in headers if k.startswith("x-stainless")]
