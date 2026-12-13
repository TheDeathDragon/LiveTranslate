import struct
import sys
import types
from types import SimpleNamespace

import httpx
import numpy as np
import pytest

import asr_remote


def _patch_client(monkeypatch, seen):
    real = httpx.Client

    def handler(request):
        seen.append(request.headers.get("authorization"))
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        return httpx.Response(200, json={"text": "hi", "language": "en"})

    monkeypatch.setattr(
        asr_remote.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw)
    )


def test_client_sends_token_from_env(monkeypatch):
    seen = []
    _patch_client(monkeypatch, seen)
    monkeypatch.setenv(asr_remote.TOKEN_ENV, "s3cret")
    engine = asr_remote.RemoteASREngine("http://10.0.0.2:8765")
    assert engine.transcribe(np.zeros(160, dtype=np.float32))["text"] == "hi"
    assert seen == ["Bearer s3cret", "Bearer s3cret"]


def test_client_without_token_sends_no_auth(monkeypatch):
    seen = []
    _patch_client(monkeypatch, seen)
    monkeypatch.delenv(asr_remote.TOKEN_ENV, raising=False)
    asr_remote.RemoteASREngine("http://127.0.0.1:8765")
    assert seen == [None]


@pytest.fixture
def server(monkeypatch):
    pytest.importorskip("fastapi")
    stub = types.ModuleType("faster_whisper")
    stub.WhisperModel = object
    monkeypatch.setitem(sys.modules, "faster_whisper", stub)
    monkeypatch.delitem(sys.modules, "asr_server", raising=False)
    import asr_server

    monkeypatch.setattr(asr_server, "_run_transcription", lambda audio, lang: ("ok", "en"))
    from fastapi.testclient import TestClient

    return asr_server, TestClient(asr_server.app)


def _body(samples=16):
    return struct.pack("<I", 0) + np.zeros(samples, dtype=np.float32).tobytes()


def test_server_requires_token(server):
    mod, client = server
    mod.app.state.args = SimpleNamespace(token="s3cret", model="m")
    assert client.get("/health").status_code == 401
    assert client.post("/transcribe", content=_body(), headers={"Authorization": "Bearer nope"}).status_code == 401
    response = client.post("/transcribe", content=_body(), headers={"Authorization": "Bearer s3cret"})
    assert response.status_code == 200 and response.json()["text"] == "ok"


def test_server_open_without_token_and_caps_body(server):
    mod, client = server
    mod.app.state.args = SimpleNamespace(token=None, model="m")
    assert client.get("/health").status_code == 200
    assert client.post("/transcribe", content=_body()).status_code == 200
    big = b"\0" * (mod.MAX_BODY_BYTES + 4)
    assert client.post("/transcribe", content=big).status_code == 413
