import pytest

import translator as translator_module
from translator import RepetitionError, Translator, make_openai_client


def _chunk(content):
    delta = type("Delta", (), {"content": content})()
    choice = type("Choice", (), {"delta": delta})()
    return type("Chunk", (), {"choices": [choice], "usage": None})()


class _Stream:
    def __init__(self, parts, fail_after=None):
        self._parts = list(parts)
        self._fail_after = fail_after
        self.closed = 0

    def __iter__(self):
        for i, part in enumerate(self._parts):
            if self._fail_after is not None and i >= self._fail_after:
                raise ConnectionError("dropped mid-stream")
            yield _chunk(part)

    def close(self):
        self.closed += 1


class _Client:
    def __init__(self, stream):
        self.chat = self
        self.completions = self
        self.stream = stream

    def create(self, **kwargs):
        return self.stream

    def close(self):
        pass


def _translator(monkeypatch, stream):
    monkeypatch.setattr(translator_module, "make_openai_client", lambda *a, **k: _Client(stream))
    return Translator("https://api.example.com/v1", "k", "m", thinking_style="off")


def test_iter_closes_stream_when_consumer_stops_early(monkeypatch):
    stream = _Stream(["Hel", "lo", " world"])
    it = _translator(monkeypatch, stream).translate_iter("hello")
    assert next(it) == "Hel"
    it.close()
    assert stream.closed == 1


def test_iter_closes_stream_on_mid_stream_error(monkeypatch):
    stream = _Stream(["Hel", "lo"], fail_after=1)
    with pytest.raises(ConnectionError):
        list(_translator(monkeypatch, stream).translate_iter("hello"))
    assert stream.closed == 1


def test_iter_closes_stream_on_repetition(monkeypatch):
    stream = _Stream(["abcdefgh" * 6])
    with pytest.raises(RepetitionError):
        list(_translator(monkeypatch, stream).translate_iter("hello"))
    assert stream.closed == 1


def test_iter_closes_stream_after_full_read(monkeypatch):
    stream = _Stream(["Hel", "lo"])
    assert list(_translator(monkeypatch, stream).translate_iter("hello"))[-1] == "Hello"
    assert stream.closed == 1


def test_iter_closes_stream_on_total_timeout(monkeypatch):
    stream = _Stream(["Hel", "lo"])
    t = _translator(monkeypatch, stream)
    t._timeout = -1
    with pytest.raises(TimeoutError):
        list(t.translate_iter("hello"))
    assert stream.closed == 1


def test_blocking_translate_closes_stream_on_mid_stream_error(monkeypatch):
    stream = _Stream(["Hel", "lo"], fail_after=1)
    with pytest.raises(ConnectionError):
        _translator(monkeypatch, stream).translate("hello")
    assert stream.closed == 1


def test_blocking_translate_closes_stream_on_success(monkeypatch):
    stream = _Stream(["Hel", "lo"])
    assert _translator(monkeypatch, stream).translate("hello") == "Hello"
    assert stream.closed == 1


def test_stream_close_error_does_not_mask_the_result(monkeypatch):
    stream = _Stream(["Hel", "lo"])

    def boom():
        raise OSError("already closed")

    stream.close = boom
    assert _translator(monkeypatch, stream).translate("hello") == "Hello"


def test_client_does_not_retry_by_default():
    client = make_openai_client("http://127.0.0.1:9/v1", "", "none", timeout=5)
    try:
        assert client.max_retries == 0
        assert client.copy(timeout=3).max_retries == 0
    finally:
        client.close()


def test_translator_client_does_not_retry():
    t = Translator("http://127.0.0.1:9/v1", "", "m", thinking_style="off")
    try:
        assert t._client.max_retries == 0
        t.set_timeout(3)
        assert t._client.max_retries == 0
    finally:
        t.close()
