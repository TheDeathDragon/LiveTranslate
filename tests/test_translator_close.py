import translator as translator_module
from translator import Translator


def _chunk(content=None):
    delta = type("Delta", (), {"content": content})()
    choices = [type("Choice", (), {"delta": delta})()] if content is not None else []
    return type("Chunk", (), {"choices": choices, "usage": None})()


class _Client:
    def __init__(self):
        self.chat = self
        self.completions = self
        self.closed = 0

    def create(self, **kwargs):
        if self.closed:
            raise RuntimeError("client closed mid-call")
        return iter([_chunk("Hal"), _chunk("lo")])

    def close(self):
        self.closed += 1


def _translator(monkeypatch, made=None):
    def factory(*args, **kwargs):
        client = _Client()
        if made is not None:
            made.append(client)
        return client

    monkeypatch.setattr(translator_module, "make_openai_client", factory)
    return Translator("https://api.example.com/v1", "k", "m", thinking_style="off")


def test_close_when_idle_closes_now(monkeypatch):
    t = _translator(monkeypatch)
    t.close()
    t.close()
    assert t._client.closed == 1


def test_close_waits_for_inflight_stream(monkeypatch):
    t = _translator(monkeypatch)
    it = t.translate_iter("hello")
    assert next(it) == "Hal"
    t.close()
    assert t._client.closed == 0
    assert list(it)[-1] == "Hallo"
    assert t._client.closed == 1


def test_close_waits_for_clone_and_abandoned_generator(monkeypatch):
    t = _translator(monkeypatch)
    clone = t.with_target_language("ja")
    it = clone.translate_iter("hello")
    next(it)
    t.close()
    assert t._client.closed == 0
    it.close()
    assert t._client.closed == 1


def test_call_after_close_uses_one_off_client(monkeypatch):
    made = []
    t = _translator(monkeypatch, made)
    t.close()
    assert t.translate("hello") == "Hallo"
    assert len(made) == 2 and made[0].closed == 1 and made[1].closed == 1


def test_close_closes_real_http_client():
    t = Translator("http://127.0.0.1:9/v1", "", "m", thinking_style="off")
    http = t._client._client
    t.set_timeout(5)
    t.close()
    assert http.is_closed


def test_model_switch_closes_previous_translator(monkeypatch):
    import main

    app = main.LiveTranslateApp.__new__(main.LiveTranslateApp)
    app._panel = None
    app._config = {"translation": {"max_tokens": 64, "temperature": 0.3}}
    app._target_language = "zh"
    app._translator = _translator(monkeypatch)
    old = app._translator
    app._apply_model({"name": "n", "model": "m", "api_base": "https://api.example.com/v1", "api_key": "k"})
    assert app._translator is not old
    assert old._client.closed == 1 and app._translator._client.closed == 0
