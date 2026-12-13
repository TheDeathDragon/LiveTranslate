import pytest

import translator as translator_module
from translator import (
    ThinkingBudgetError,
    Translator,
    format_translate_error,
    resolve_thinking_style,
    thinking_disable_body,
)


class _DummyClient:
    pass


def _make_translator(monkeypatch, api_base, model, **kwargs):
    monkeypatch.setattr(
        translator_module,
        "make_openai_client",
        lambda *args, **client_kwargs: _DummyClient(),
    )
    kwargs.setdefault("no_think", True)
    return Translator(
        api_base=api_base,
        api_key="test-key",
        model=model,
        **kwargs,
    )


def _extra_body(translator):
    return translator._build_request_kwargs("system", "hello").get("extra_body")


# ── auto style detection ──


def test_deepseek_model_uses_nested_thinking_toggle(monkeypatch):
    translator = _make_translator(
        monkeypatch, "https://example.com/v1", "deepseek-v4-pro"
    )

    assert _extra_body(translator) == {"thinking": {"type": "disabled"}}


def test_official_deepseek_endpoint_supports_model_aliases(monkeypatch):
    translator = _make_translator(
        monkeypatch, "https://api.deepseek.com/v1", "production-alias"
    )

    assert _extra_body(translator) == {"thinking": {"type": "disabled"}}


def test_deepseek_proxy_endpoint_uses_nested_thinking_toggle(monkeypatch):
    translator = _make_translator(
        monkeypatch, "https://deepseek.gateway.example.com/v1", "production-alias"
    )

    assert _extra_body(translator) == {"thinking": {"type": "disabled"}}


def test_volcano_ark_endpoint_uses_nested_thinking_toggle(monkeypatch):
    translator = _make_translator(
        monkeypatch, "https://ark.cn-beijing.volces.com/api/v3", "ep-2026-alias"
    )

    assert _extra_body(translator) == {"thinking": {"type": "disabled"}}


def test_glm_model_uses_nested_thinking_toggle(monkeypatch):
    translator = _make_translator(monkeypatch, "https://example.com/v1", "glm-4.6")

    assert _extra_body(translator) == {"thinking": {"type": "disabled"}}


def test_non_deepseek_models_keep_legacy_toggle(monkeypatch):
    translator = _make_translator(monkeypatch, "https://example.com/v1", "qwen3")

    assert _extra_body(translator) == {"enable_thinking": False}


def test_official_openai_endpoint_sends_no_thinking_param_to_non_reasoning_models(monkeypatch):
    translator = _make_translator(
        monkeypatch, "https://api.openai.com/v1", "gpt-4.1"
    )

    assert _extra_body(translator) is None


# ── explicit styles ──


def test_explicit_vllm_style_uses_chat_template_kwargs(monkeypatch):
    translator = _make_translator(
        monkeypatch,
        "https://example.com/v1",
        "deepseek-r1-distill",
        thinking_style="vllm",
    )

    assert _extra_body(translator) == {
        "chat_template_kwargs": {"enable_thinking": False}
    }


def test_explicit_openai_style_uses_reasoning_effort(monkeypatch):
    translator = _make_translator(
        monkeypatch, "https://example.com/v1", "grok-4.3", thinking_style="openai"
    )

    assert _extra_body(translator) == {"reasoning_effort": "none"}


def test_explicit_off_style_sends_nothing(monkeypatch):
    translator = _make_translator(
        monkeypatch, "https://example.com/v1", "deepseek-v4", thinking_style="off"
    )

    assert _extra_body(translator) is None


def test_explicit_deepseek_style_overrides_detection(monkeypatch):
    translator = _make_translator(
        monkeypatch, "https://example.com/v1", "ep-custom", thinking_style="deepseek"
    )

    assert _extra_body(translator) == {"thinking": {"type": "disabled"}}


# ── legacy no_think migration ──


def test_legacy_no_think_false_sends_nothing(monkeypatch):
    translator = _make_translator(
        monkeypatch, "https://api.deepseek.com/v1", "deepseek-v4", no_think=False
    )

    assert _extra_body(translator) is None


# ── interaction with explicit extra_body ──


def test_explicit_extra_body_overrides_automatic_toggle(monkeypatch):
    translator = _make_translator(
        monkeypatch,
        "https://api.deepseek.com",
        "deepseek-v4-pro",
        extra_body={"thinking": {"type": "enabled"}, "user_id": "test"},
    )

    assert _extra_body(translator) == {
        "thinking": {"type": "enabled"},
        "user_id": "test",
    }


def test_target_language_clone_preserves_thinking_control(monkeypatch):
    translator = _make_translator(
        monkeypatch, "https://api.deepseek.com", "deepseek-v4-pro"
    )

    clone = translator.with_target_language("ja")

    assert _extra_body(clone) == {"thinking": {"type": "disabled"}}


# ── helpers ──


def test_resolve_thinking_style_passthrough():
    assert resolve_thinking_style("vllm", "https://api.deepseek.com", "x") == "vllm"
    assert resolve_thinking_style("off", "https://api.deepseek.com", "x") == "off"


def test_thinking_disable_body_returns_fresh_dicts():
    first = thinking_disable_body("deepseek")
    first["thinking"]["type"] = "mutated"

    assert thinking_disable_body("deepseek") == {"thinking": {"type": "disabled"}}


class _Usage:
    def __init__(self, prompt_tokens, completion_tokens):
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


class _Resp:
    def __init__(self, content, completion_tokens):
        self.usage = _Usage(3, completion_tokens)
        message = type("Message", (), {"content": content})()
        self.choices = [type("Choice", (), {"message": message})()]


class _SyncClient:
    def __init__(self, response):
        self._response = response
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        return self._response


def test_empty_completion_with_tokens_names_thinking_style(monkeypatch):
    translator = _make_translator(
        monkeypatch,
        "https://user:sk-SECRET@api.example.com/v1",
        "deepseek-v4",
        streaming=False,
        thinking_style="qwen",
    )
    translator._client = _SyncClient(_Resp("", 48))

    with pytest.raises(ThinkingBudgetError) as caught:
        translator.translate("hello")

    message = str(caught.value)
    assert message.startswith("[") and message.endswith("]")
    assert "thinking_style" in message
    assert "qwen" in message
    assert "sk-SECRET" not in message


def test_empty_completion_without_tokens_stays_empty(monkeypatch):
    translator = _make_translator(
        monkeypatch, "https://api.example.com/v1", "qwen3", streaming=False
    )
    translator._client = _SyncClient(_Resp("", 0))

    assert translator.translate("hello") == ""


def test_format_translate_error_shows_status_model_and_host_only():
    class StatusError(Exception):
        status_code = 429

        def __str__(self):
            return "rejected sk-SECRET at https://user:sk-SECRET@api.example.com/v1"

    text = format_translate_error(
        StatusError(),
        model="deepseek-v4",
        api_base="https://user:sk-SECRET@api.example.com/v1",
        timeout=10,
    )

    assert text == "[error: HTTP 429 model=deepseek-v4 host=api.example.com]"
    assert "sk-SECRET" not in text


def test_format_translate_error_shows_timeout_seconds():
    text = format_translate_error(
        TimeoutError("Translation exceeded 10s total timeout sk-SECRET"),
        model="local-model",
        api_base="http://127.0.0.1:1234/v1",
        timeout=10,
    )

    assert text == "[error: timeout 10s model=local-model host=127.0.0.1]"
    assert text.startswith("[") and text.endswith("]")
    assert "sk-SECRET" not in text


def test_format_translate_error_reads_response_status():
    response = type("Response", (), {"status_code": 401})()
    exc = type("APIStatusError", (Exception,), {"response": response})("nope")

    text = format_translate_error(
        exc, model="gpt", api_base="https://api.openai.com/v1", timeout=8
    )

    assert text == "[error: HTTP 401 model=gpt host=api.openai.com]"


@pytest.mark.parametrize(
    "model,style",
    [
        ("gpt-5.1", "openai"),
        ("gpt-5.4-mini", "openai"),
        ("gpt-6.1-sol", "openai"),
        ("gpt-5", "minimal"),
        ("gpt-5-nano", "minimal"),
        ("gpt-5-chat-latest", "off"),
        ("gpt-4.1", "off"),
        ("gpt-4o-mini", "off"),
        ("o3-mini", "off"),
    ],
)
def test_official_openai_reasoning_style_follows_model(model, style):
    assert resolve_thinking_style("auto", "https://api.openai.com/v1", model) == style


def test_openai_endpoint_uses_max_completion_tokens(monkeypatch):
    t = _make_translator(monkeypatch, "https://api.openai.com/v1", "gpt-5.2")
    kw = t._build_request_kwargs("system", "hello")
    assert "max_tokens" not in kw and kw["max_completion_tokens"] == 256
    assert kw["extra_body"] == {"reasoning_effort": "none"}
    assert kw["temperature"] == 0.3


def test_openai_override_max_tokens_is_renamed(monkeypatch):
    t = _make_translator(monkeypatch, "https://api.openai.com/v1", "gpt-4.1", overrides={"max_tokens": 99})
    kw = t._build_request_kwargs("system", "hello")
    assert kw["max_completion_tokens"] == 99 and "max_tokens" not in kw


def test_original_gpt5_and_o_series_drop_temperature(monkeypatch):
    for model in ("gpt-5-mini", "o4-mini"):
        kw = _make_translator(monkeypatch, "https://api.openai.com/v1", model)._build_request_kwargs("s", "h")
        assert "temperature" not in kw
    kw = _make_translator(
        monkeypatch, "https://api.openai.com/v1", "gpt-5", overrides={"temperature": 1.0}
    )._build_request_kwargs("s", "h")
    assert kw["temperature"] == 1.0


def test_other_endpoints_keep_max_tokens(monkeypatch):
    kw = _make_translator(monkeypatch, "https://api.deepseek.com", "deepseek-flash")._build_request_kwargs("s", "h")
    assert kw["max_tokens"] == 256 and "max_completion_tokens" not in kw
    assert kw["extra_body"] == {"thinking": {"type": "disabled"}}


def test_retired_deepseek_ids_migrate_to_flash():
    from translator import migrate_deepseek_models

    s = {"models": [
        {"api_base": "https://api.deepseek.com/v1", "model": "deepseek-chat", "thinking_style": "off"},
        {"api_base": "https://api.deepseek.com", "model": "deepseek-reasoner"},
        {"api_base": "https://api.deepseek.com", "model": "deepseek-v4-pro", "thinking_style": "off"},
        {"api_base": "https://dashscope.aliyuncs.com/compatible-mode/v1", "model": "deepseek-chat"},
    ]}
    assert migrate_deepseek_models(s) is True
    assert [m["model"] for m in s["models"]] == ["deepseek-flash", "deepseek-flash", "deepseek-v4-pro", "deepseek-chat"]
    assert s["models"][0]["thinking_style"] == "auto" and s["models"][1]["thinking_style"] == "auto"
    assert s["models"][2]["thinking_style"] == "off"
    assert migrate_deepseek_models(s) is False


def _chunk(content=None, usage=None):
    delta = type("Delta", (), {"content": content})()
    choices = [type("Choice", (), {"delta": delta})()] if content is not None else []
    return type("Chunk", (), {"choices": choices, "usage": usage})()


def _bad_request():
    import httpx
    import openai

    request = httpx.Request("POST", "https://api.example.com/v1/chat/completions")
    return openai.BadRequestError(
        "stream_options unsupported", response=httpx.Response(400, request=request), body=None
    )


class _StreamClient:
    def __init__(self, errors=()):
        self.calls = []
        self.errors = list(errors)
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.errors:
            error = self.errors.pop(0)
            if error is not None:
                raise error
        return iter([_chunk("Hal"), _chunk("lo"), _chunk(usage=_Usage(5, 2))])


def test_stream_options_rejection_is_remembered(monkeypatch):
    t = _make_translator(monkeypatch, "https://api.example.com/v1", "m", thinking_style="off")
    client = _StreamClient(errors=[_bad_request()])
    t._client = client

    assert t.translate("hello") == "Hallo"
    assert [("stream_options" in c) for c in client.calls] == [True, False]

    assert list(t.translate_iter("hello"))[-1] == "Hallo"
    assert [("stream_options" in c) for c in client.calls] == [True, False, False]


def test_stream_usage_is_read_when_supported(monkeypatch):
    t = _make_translator(monkeypatch, "https://api.example.com/v1", "m", thinking_style="off")
    client = _StreamClient()
    t._client = client

    assert t.translate("hello") == "Hallo"
    assert t.last_usage == (5, 2)
    assert len(client.calls) == 1 and "stream_options" in client.calls[0]


def test_stream_errors_other_than_bad_request_are_not_retried(monkeypatch):
    t = _make_translator(monkeypatch, "https://api.example.com/v1", "m", thinking_style="off")
    client = _StreamClient(errors=[TimeoutError("slow")])
    t._client = client

    with pytest.raises(TimeoutError):
        t.translate("hello")
    assert len(client.calls) == 1
    assert t._stream_usage is True


def test_failed_retry_keeps_stream_options(monkeypatch):
    t = _make_translator(monkeypatch, "https://api.example.com/v1", "m", thinking_style="off")
    client = _StreamClient(errors=[_bad_request(), _bad_request()])
    t._client = client

    import openai

    with pytest.raises(openai.BadRequestError):
        t.translate("hello")
    assert len(client.calls) == 2
    assert t._stream_usage is True


def test_clone_shares_client(monkeypatch):
    t = _make_translator(
        monkeypatch, "https://api.example.com/v1", "m", thinking_style="off",
        overrides={"top_p": 0.5}, extra_body={"k": 1},
    )
    client = _StreamClient()
    t._client = client
    t.set_context_turns(2)
    t.translate("hello")
    assert t._history

    clone = t.with_target_language("ja")
    assert clone._client is client
    assert clone._target_language == "ja" and t._target_language == "zh"
    assert clone._history == [] and clone._context_turns == 0
    assert clone.last_usage == (0, 0)
    assert clone._overrides == t._overrides and clone._overrides is not t._overrides
    assert clone._extra_body == t._extra_body and clone._extra_body is not t._extra_body
    original, cloned = t._build_request_kwargs("s", "h"), clone._build_request_kwargs("s", "h")
    original.pop("messages"), cloned.pop("messages")
    assert cloned == original


def test_empty_api_key_still_builds_a_client():
    from translator import make_openai_client

    client = make_openai_client("http://127.0.0.1:9/v1", "", "none")
    assert client.api_key == "none"
    client.close()
