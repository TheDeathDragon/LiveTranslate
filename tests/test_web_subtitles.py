import inspect
import json
import os
import socket
import threading
import time
import urllib.request
from unittest.mock import MagicMock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from web_subtitles import (
    KEEPALIVE_SECONDS,
    MAX_CLIENTS,
    SubtitleServer,
    _host_allowed,
    _offer,
    style_to_css,
)


@pytest.fixture
def srv():
    server = SubtitleServer()
    yield server
    server.stop()


def _get(server, path):
    url = server.url.rstrip("/") + path
    last = None
    for _ in range(20):
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                return response.status, dict(response.headers), response.read()
        except OSError as exc:
            last = exc
            time.sleep(0.05)
    raise last


def _read_sse(port, predicate, timeout=3):
    sock = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    sock.settimeout(timeout)
    sock.sendall(
        b"GET /events HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept: text/event-stream\r\n\r\n"
    )
    data = b""
    deadline = time.time() + timeout
    while time.time() < deadline and not predicate(data):
        try:
            chunk = sock.recv(4096)
        except socket.timeout:
            break
        if not chunk:
            break
        data += chunk
    return sock, data


def test_keepalive_default_is_not_anki_port():
    default = inspect.signature(SubtitleServer.start).parameters["keepalive"].default
    assert default == KEEPALIVE_SECONDS == 15
    assert inspect.signature(SubtitleServer.start).parameters["port"].default == 7355


def test_start_page_and_state(srv):
    assert srv.start("127.0.0.1", 0) is True
    assert srv.running is True
    assert srv.status == "running"
    assert srv.url.startswith("http://127.0.0.1:")
    srv.set_style({"sentences": 4, "window_width": 640, "lines": []})
    srv.publish({"type": "upsert", "id": "tentative", "original": "maybe", "partial": True})
    status, headers, body = _get(srv, "/")
    assert status == 200
    assert "text/html" in headers.get("Content-Type", "")
    page = body.decode("utf-8")
    assert "transparent" in page
    assert "maybe" in page
    status, _, body = _get(srv, "/state")
    assert status == 200
    state = json.loads(body.decode("utf-8"))
    assert state["lines"][0]["id"] == "tentative"
    assert state["lines"][0]["original"] == "maybe"
    assert state["lines"][0]["partial"] is True
    assert "css" in state and "style" in state


def test_sse_receives_upsert_and_clear(srv):
    assert srv.start("127.0.0.1", 0) is True
    srv.set_style({"sentences": 4, "lines": []})
    found = {}

    def _listen():
        sock, data = _read_sse(
            srv.port,
            lambda buf: b'"type":"upsert"' in buf and b'"type":"clear"' in buf,
        )
        found["data"] = data
        sock.close()

    thread = threading.Thread(target=_listen)
    thread.start()
    deadline = time.time() + 2
    while srv.client_count == 0 and time.time() < deadline:
        time.sleep(0.02)
    assert srv.client_count == 1
    srv.publish({"type": "upsert", "id": 3, "original": "hi", "translation": "你好"})
    _, _, body = _get(srv, "/state")
    assert json.loads(body.decode("utf-8"))["lines"][0]["translation"] == "你好"
    srv.publish({"type": "clear"})
    thread.join(3)
    text = found["data"].decode("utf-8")
    assert '"type":"upsert"' in text
    assert '"original":"hi"' in text
    assert '"type":"clear"' in text
    _, _, body = _get(srv, "/state")
    assert json.loads(body.decode("utf-8"))["lines"] == []


def test_client_disconnect_is_removed(srv):
    assert srv.start("127.0.0.1", 0) is True
    base = threading.active_count()
    for _ in range(3):
        sock = socket.create_connection(("127.0.0.1", srv.port), timeout=2)
        sock.settimeout(2)
        sock.sendall(b"GET /events HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        sock.recv(128)
        deadline = time.time() + 2
        while srv.client_count == 0 and time.time() < deadline:
            time.sleep(0.02)
        sock.close()
        deadline = time.time() + 2
        while srv.client_count and time.time() < deadline:
            srv.publish({"type": "upsert", "id": 1, "original": "x"})
            time.sleep(0.05)
        assert srv.client_count == 0
    deadline = time.time() + 1
    while threading.active_count() > base + 1 and time.time() < deadline:
        time.sleep(0.05)
    assert threading.active_count() <= base + 1


def _raw(port, path, host):
    sock = socket.create_connection(("127.0.0.1", port), timeout=2)
    sock.settimeout(2)
    sock.sendall(f"GET {path} HTTP/1.1\r\nHost: {host}\r\nConnection: close\r\n\r\n".encode())
    data = sock.recv(4096)
    return sock, data


def test_no_cors_and_rebinding_host_rejected(srv):
    assert srv.start("127.0.0.1", 0) is True
    _, headers, _ = _get(srv, "/state")
    assert "Access-Control-Allow-Origin" not in headers
    for path in ("/", "/state", "/events"):
        sock, data = _raw(srv.port, path, f"evil.example:{srv.port}")
        sock.close()
        assert data.startswith(b"HTTP/1.1 403")
    sock, data = _raw(srv.port, "/state", f"localhost:{srv.port}")
    sock.close()
    assert data.startswith(b"HTTP/1.1 200")
    assert b"Access-Control-Allow-Origin" not in data


def test_host_allowed_rules():
    assert _host_allowed("127.0.0.1:7355", "127.0.0.1")
    assert _host_allowed("localhost", "127.0.0.1")
    assert _host_allowed("[::1]:7355", "127.0.0.1")
    assert not _host_allowed("192.168.1.5:7355", "127.0.0.1")
    assert not _host_allowed("", "127.0.0.1")
    assert not _host_allowed(None, "0.0.0.0")
    assert _host_allowed("192.168.1.5:7355", "0.0.0.0")
    assert not _host_allowed("rebind.example:7355", "0.0.0.0")


def test_sse_client_cap(srv):
    assert srv.start("127.0.0.1", 0, keepalive=0.2) is True
    socks = []
    try:
        for _ in range(MAX_CLIENTS):
            sock, data = _raw(srv.port, "/events", "127.0.0.1")
            socks.append(sock)
            assert data.startswith(b"HTTP/1.1 200")
        deadline = time.time() + 2
        while srv.client_count < MAX_CLIENTS and time.time() < deadline:
            time.sleep(0.02)
        sock, data = _raw(srv.port, "/events", "127.0.0.1")
        sock.close()
        assert data.startswith(b"HTTP/1.1 503")
        assert srv.client_count == MAX_CLIENTS
    finally:
        for sock in socks:
            sock.close()


def test_keepalive_comment(srv):
    assert srv.start("127.0.0.1", 0, keepalive=0.2) is True
    _, data = _read_sse(srv.port, lambda buf: b": keepalive" in buf, timeout=2)
    assert b": keepalive" in data


def test_port_in_use_status():
    holder = socket.socket()
    holder.bind(("127.0.0.1", 0))
    holder.listen(1)
    port = holder.getsockname()[1]
    srv = SubtitleServer()
    try:
        assert srv.start("127.0.0.1", port) is False
        assert srv.running is False
        assert srv.status == "port_in_use"
        assert srv.url == ""
    finally:
        srv.stop()
        holder.close()


def test_queue_drops_oldest():
    import queue

    client_queue = queue.Queue(maxsize=2)
    _offer(client_queue, "a")
    _offer(client_queue, "b")
    _offer(client_queue, "c")
    assert client_queue.get_nowait() == "b"
    assert client_queue.get_nowait() == "c"


def test_keeps_last_n_messages(srv):
    srv.set_style({"sentences": 2, "lines": []})
    for msg_id in range(4):
        srv.publish({"type": "upsert", "id": msg_id, "original": str(msg_id)})
    assert [item["id"] for item in srv.snapshot()["lines"]] == [2, 3]


def test_style_to_css_outline_alignment_and_custom():
    css = style_to_css({
        "window_width": 800,
        "line_spacing": 6,
        "lines": [
            {
                "type": "original",
                "enabled": True,
                "font_family": "Arial",
                "font_size": 20,
                "color": "#FFFFFF",
                "opacity": 255,
                "outline_enabled": True,
                "outline_color": "#000000",
                "outline_width": 3,
                "align": "right",
                "entry_animation": "slide_left",
            }
        ],
        "obs_css": "/*OBS_CUSTOM*/",
    })
    assert "-webkit-text-stroke: 3px #000000" in css
    assert "paint-order: stroke fill" in css
    assert "text-align: right" in css
    assert '"Arial", sans-serif' in css
    assert "overflow: hidden" in css
    for name in ("fade", "slide_left", "slide_right", "slide_up", "slide_down"):
        assert f"@keyframes {name} " in css
    assert css.index("text-align: right") < css.index("/*OBS_CUSTOM*/")
    assert css.rstrip().endswith("/*OBS_CUSTOM*/")


class _Translator:
    last_usage = (10, 5)
    _model = "m"
    _api_base = "https://api.example.com/v1"
    _timeout = 5

    def __init__(self, fail=False):
        self.fail = fail

    def translate_iter(self, text, source_lang):
        if self.fail:
            raise TimeoutError("slow")
        yield "Hel"
        yield "Hello"


def _app(main, stable, fail=False):
    app = MagicMock()
    app._stable_subtitles = stable
    app._translator = _Translator(fail)
    app._target_language = "en"
    app._subwin.isVisible.return_value = True
    app._compute_cost.return_value = 0.0
    app._translate_count = app._total_prompt_tokens = app._total_completion_tokens = app._asr_count = 0
    app._show_translate_error = lambda *a: main.LiveTranslateApp._show_translate_error(app, *a)
    app._format_translate_error = lambda e: "[timeout]"
    events = []
    app._publish_obs.side_effect = lambda event: events.append(dict(event))
    return app, events


def test_stable_mode_publish_order():
    main = pytest.importorskip("main")
    app, events = _app(main, stable=True)
    main.LiveTranslateApp._translate_async(app, 1, "こんにちは", "ja")
    assert events == [
        {"type": "upsert", "id": 1, "translation": "Hello", "partial": False},
        {"type": "upsert", "id": 1, "original": "こんにちは"},
    ]


def test_realtime_publish_includes_partials_before_final():
    main = pytest.importorskip("main")
    app, events = _app(main, stable=False)
    main.LiveTranslateApp._translate_async(app, 1, "こんにちは", "ja")
    assert events == [
        {"type": "upsert", "id": 1, "translation": "Hel", "partial": True},
        {"type": "upsert", "id": 1, "translation": "Hello", "partial": True},
        {"type": "upsert", "id": 1, "translation": "Hello", "partial": False},
    ]


def test_stable_error_publishes_translation_then_original():
    main = pytest.importorskip("main")
    app, events = _app(main, stable=True, fail=True)
    main.LiveTranslateApp._translate_async(app, 2, "テスト", "ja")
    assert events == [
        {"type": "upsert", "id": 2, "translation": "[timeout]", "partial": False},
        {"type": "upsert", "id": 2, "original": "テスト"},
    ]


def test_publish_obs_skips_when_server_is_stopped():
    main = pytest.importorskip("main")
    app = MagicMock()
    server = MagicMock()
    server.running = False
    app._obs = server
    main.LiveTranslateApp._publish_obs(app, {"type": "clear"})
    server.publish.assert_not_called()
    server.running = True
    main.LiveTranslateApp._publish_obs(app, {"type": "clear"})
    server.publish.assert_called_once_with({"type": "clear"})


def _line(size=20):
    return {"type": "original", "enabled": True, "font_size": size}


def test_style_to_css_follows_layout_options():
    fixed = style_to_css({"layout_mode": "wrap", "max_lines": 2, "fixed_height": True, "grow": "up", "lines": [_line()]})
    assert "height: calc(20pt * 1.3 * 2)" in fixed
    assert "max-height: calc(20pt" not in fixed
    assert ".ln.empty" not in fixed
    assert "justify-content: flex-end" in fixed
    auto = style_to_css({"layout_mode": "wrap", "max_lines": 3, "fixed_height": False, "grow": "down", "lines": [_line(30)]})
    assert "max-height: calc(30pt * 1.3 * 3)" in auto
    assert ".ln.empty { display: none; }" in auto
    assert "justify-content: flex-start" in auto
    unlimited = style_to_css({"layout_mode": "wrap", "max_lines": 0, "lines": [_line()]})
    assert "calc(20pt" not in unlimited


def test_snapshot_and_style_event_carry_layout(srv):
    client = srv.register()
    srv.set_style({"layout_mode": "rollup", "max_lines": 0, "lines": [_line()]})
    event = client.get_nowait()
    assert event["layout"] == {"mode": "rollup", "max_lines": 3, "keep": "tail", "fixed": False, "grow": "center"}
    assert srv.snapshot()["layout"]["mode"] == "rollup"
    assert '"layout":{"mode":"rollup"' in srv.page()


def test_obs_style_gets_subtitle_defaults():
    main = pytest.importorskip("main")
    app = MagicMock()
    app._obs = MagicMock(running=False)
    main.LiveTranslateApp.apply_obs_settings(app, {})
    style = app._obs.set_style.call_args[0][0]
    assert style["layout_mode"] == "wrap" and style["fixed_height"] is True
    assert style["lines"]
    main.LiveTranslateApp.apply_obs_settings(app, {"window_width": 900})
    assert app._obs.set_style.call_args[0][0]["max_lines"] == 0
