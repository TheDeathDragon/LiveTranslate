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


def test_official_openai_endpoint_sends_no_thinking_param(monkeypatch):
    translator = _make_translator(
        monkeypatch, "https://api.openai.com/v1", "gpt-5.1"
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
