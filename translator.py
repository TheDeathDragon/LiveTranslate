import contextlib
import copy
import json
import logging
import re
import threading
import time

import httpx
import openai
from openai import OpenAI

import paths

log = logging.getLogger("LiveTranslate.TL")

USER_AGENT = f"LiveTranslate/{paths.app_version() or 'dev'}"

LANGUAGE_DISPLAY = {
    "en": "English",
    "ja": "Japanese",
    "zh": "Chinese",
    "ko": "Korean",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "ru": "Russian",
    "pt": "Portuguese",
    "it": "Italian",
    "nl": "Dutch",
    "pl": "Polish",
    "tr": "Turkish",
    "ar": "Arabic",
    "th": "Thai",
    "vi": "Vietnamese",
    "id": "Indonesian",
    "ms": "Malay",
    "hi": "Hindi",
    "uk": "Ukrainian",
    "cs": "Czech",
    "ro": "Romanian",
    "el": "Greek",
    "hu": "Hungarian",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "no": "Norwegian",
    "he": "Hebrew",
}

DEFAULT_PROMPT = (
    "You are a real-time subtitle translator. Translate {source_lang} into {target_lang}.\n"
    "Rules:\n"
    "- Output ONLY one single best translation, nothing else.\n"
    "- Never include alternatives, parenthetical options, annotations, or explanations.\n"
    "- Keep proper nouns, names, and brand names untranslated.\n"
    "- Translate repeated expressions concisely, not mechanically word-for-word.\n"
    "- Keep subtitles fluent and natural; avoid overly literal or stiff phrasing.\n"
    "- Auto-correct likely ASR errors based on context and common sense."
)

PROMPT_PRESETS = {
    "daily": (
        "You are a real-time subtitle translator for casual conversation. "
        "Translate {source_lang} into {target_lang}.\n"
        "Rules:\n"
        "- Output ONLY one single best translation, nothing else.\n"
        "- Never include alternatives, parenthetical options, annotations, or explanations.\n"
        "- Keep proper nouns, names, and brand names untranslated.\n"
        "- Use natural, casual, everyday language. Keep it conversational and concise.\n"
        "- Auto-correct likely ASR errors based on context and common sense."
    ),
    "esports": (
        "You are a real-time subtitle translator for esports/gaming live streams. "
        "Translate {source_lang} into {target_lang}.\n"
        "Rules:\n"
        "- Output ONLY one single best translation, nothing else.\n"
        "- Never include alternatives, parenthetical options, annotations, or explanations.\n"
        "- Keep player names (IGN), team names, game terms, and brand names untranslated.\n"
        "- Use energetic, concise language appropriate for competitive gaming commentary.\n"
        "- Auto-correct likely ASR errors based on context and common sense."
    ),
    "anime": (
        "You are a real-time subtitle translator for anime, movies, and TV shows. "
        "Translate {source_lang} into {target_lang}.\n"
        "Rules:\n"
        "- Output ONLY one single best translation, nothing else.\n"
        "- Never include alternatives, parenthetical options, annotations, or explanations.\n"
        "- Keep character names, place names, and cultural terms untranslated.\n"
        "- Use natural, expressive language that matches the tone and emotion of the dialogue.\n"
        "- Auto-correct likely ASR errors based on context and common sense."
    ),
    "webid": (
        "You are a real-time subtitle translator for an online identity-verification "
        "(WebID / video KYC) call. Translate {source_lang} into {target_lang}.\n"
        "Rules:\n"
        "- Output ONLY one single best translation, nothing else.\n"
        "- Never include alternatives, parenthetical options, annotations, or explanations.\n"
        "- Context: a verification agent and a customer on a video call inspect ID documents "
        "(passport, ID card). Words about reading or seeing refer to the document or the camera "
        "image, NOT literacy — e.g. 'I can't read it' means the text/photo is unclear, not that "
        "the person is illiterate.\n"
        "- Render camera/document instructions naturally (hold it up, tilt it, move closer, "
        "lighting, focus, read the number aloud, turn it over).\n"
        "- Keep names, document numbers, and verification codes exactly as spoken.\n"
        "- Auto-correct likely ASR errors based on this verification context."
    ),
}


def make_openai_client(
    api_base: str, api_key: str, proxy: str = "none", timeout=None, max_retries=0
) -> OpenAI:
    # openai 3.x rejects an empty key; keyless servers (Ollama, llama.cpp) accept any value
    # SDK retries would multiply the timeout; a late subtitle is useless, the next sentence retries
    kwargs = {"base_url": api_base, "api_key": api_key or "none", "max_retries": max_retries}
    if timeout is not None:
        kwargs["timeout"] = httpx.Timeout(timeout, connect=5.0)
    http = {"event_hooks": {"request": [_app_headers]}}
    if proxy in ("none", "", None):
        http["trust_env"] = False
    elif proxy != "system":
        http["proxy"] = proxy
    kwargs["http_client"] = openai.DefaultHttpxClient(**http)
    return OpenAI(**kwargs)


def _app_headers(request):
    # Some relay firewalls ban the SDK's OpenAI/Python user agent and X-Stainless fingerprint (issue #59)
    for key in [k for k in request.headers if k.lower().startswith("x-stainless-")]:
        del request.headers[key]
    request.headers["User-Agent"] = USER_AGENT


def _close_stream(stream):
    close = getattr(stream, "close", None)
    if close is None:
        return
    try:
        close()
    except Exception as e:
        log.debug(f"Translation stream close failed: {e}")


def _close_client(client):
    try:
        client.close()
    except Exception as e:
        log.debug(f"Translator client close failed: {e}")


class _ClientUsers:
    """In-flight call count for a client shared by a translator and its clones."""

    def __init__(self):
        self._lock = threading.Lock()
        self._active = 0
        self._retired = False
        self._closed = False

    def enter(self) -> bool:
        with self._lock:
            if self._closed:
                return False
            self._active += 1
            return True

    def leave(self) -> bool:
        with self._lock:
            self._active -= 1
            return self._due()

    def retire(self) -> bool:
        with self._lock:
            self._retired = True
            return self._due()

    def _due(self) -> bool:
        if self._retired and not self._active and not self._closed:
            self._closed = True
            return True
        return False


class RepetitionError(Exception):
    """Model output contains a repetition loop."""


class ThinkingBudgetError(Exception):
    """Empty completion that still consumed completion tokens."""


def format_translate_error(exc, *, model="", api_base="", timeout=None) -> str:
    """Bracketed diagnostic. Never includes the API key or the raw exception text."""
    from urllib.parse import urlsplit

    host = ""
    if api_base:
        try:
            host = urlsplit(str(api_base)).hostname or ""
        except ValueError:
            host = ""
    status = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    if status is None and response is not None:
        status = getattr(response, "status_code", None)
    exc_name = type(exc).__name__
    timeout_names = {
        "APITimeoutError",
        "TimeoutError",
        "TimeoutException",
        "ReadTimeout",
        "ConnectTimeout",
        "WriteTimeout",
        "PoolTimeout",
    }
    is_timeout = isinstance(exc, TimeoutError) or exc_name in timeout_names
    if is_timeout:
        seconds = _format_timeout_seconds(timeout)
        head = f"timeout {seconds}s" if seconds is not None else "timeout"
    elif status:
        head = f"HTTP {status}"
    else:
        head = exc_name
    parts = [f"error: {head}"]
    if model:
        parts.append(f"model={model}")
    if host:
        parts.append(f"host={host}")
    return "[" + " ".join(parts) + "]"


def _format_timeout_seconds(timeout):
    if timeout is None:
        return None
    try:
        value = float(timeout)
    except (TypeError, ValueError):
        return None
    if value.is_integer():
        return str(int(value))
    return str(value)


_OVERRIDE_KEYS = (
    "temperature",
    "top_p",
    "max_tokens",
    "frequency_penalty",
    "presence_penalty",
    "seed",
)


# Per-provider request shapes that turn thinking/reasoning off. Thinking
# left ON silently burns the whole max_tokens budget on reasoning and the
# completion comes back empty (issue #38), which the UI then renders as
# untranslated same-language text.
#   deepseek: DeepSeek API, Volcano Ark, Zhipu GLM (nested thinking object)
#   qwen:     DashScope/Model Studio, SiliconFlow (flat enable_thinking)
#   vllm:     self-hosted vLLM/SGLang (chat template kwarg)
#   openai:   OpenAI GPT-5.1+/Grok 4.3+ (reasoning_effort=none)
#   minimal:  original OpenAI GPT-5/-mini/-nano, which cannot go below minimal
#   off:      send nothing (non-thinking models, LM Studio, Ollama /v1)
THINKING_STYLES = ("auto", "deepseek", "qwen", "vllm", "openai", "minimal", "off")

_NESTED_THINKING_MODELS = ("deepseek", "glm")
_NESTED_THINKING_ENDPOINTS = ("deepseek", "volces", "api.z.ai", "bigmodel")
_OPENAI_ENDPOINTS = ("api.openai.com", "openai.azure.com")
_PARAMLESS_ENDPOINTS = ("api.x.ai", "api.anthropic.com")
_OPENAI_MODEL_RE = re.compile(r"(?:^|/)(?:gpt-(\d+)(?:\.(\d+))?|o\d)")
DEEPSEEK_MODEL = "deepseek-flash"
_DEEPSEEK_RETIRED = ("deepseek-chat", "deepseek-reasoner")


def is_openai_endpoint(api_base) -> bool:
    endpoint = str(api_base or "").lower()
    return any(m in endpoint for m in _OPENAI_ENDPOINTS)


def _openai_reasoning_style(model_id: str) -> str:
    # Non-reasoning ids reject reasoning_effort, so only GPT-5+ reasoning models get one.
    m = _OPENAI_MODEL_RE.search(model_id)
    if not m or m.group(1) is None or "chat" in model_id:
        return "off"
    version = (int(m.group(1)), int(m.group(2) or 0))
    if version < (5, 0):
        return "off"
    return "minimal" if version == (5, 0) else "openai"


def _rejects_temperature(api_base, model, style) -> bool:
    if not is_openai_endpoint(api_base):
        return False
    m = _OPENAI_MODEL_RE.search(str(model or "").lower())
    return style == "minimal" or bool(m and m.group(1) is None)


def migrate_deepseek_models(settings: dict | None) -> bool:
    """Move official DeepSeek entries off the retired deepseek-chat/-reasoner ids."""
    changed = False
    for m in (settings or {}).get("models") or []:
        if "api.deepseek.com" in str(m.get("api_base", "")).lower() and m.get("model") in _DEEPSEEK_RETIRED:
            m["model"] = DEEPSEEK_MODEL
            if m.get("thinking_style") in (None, "off"):
                m["thinking_style"] = "auto"
            changed = True
    return changed


def resolve_thinking_style(style, api_base, model) -> str:
    """Resolve a thinking_style setting to a concrete provider style.

    "auto" guesses from the endpoint/model id. Official OpenAI endpoints get
    reasoning_effort only for GPT-5+ reasoning ids; xAI/Anthropic get "off"
    because they reject unknown request parameters.
    """
    if style in THINKING_STYLES and style != "auto":
        return style
    endpoint = str(api_base or "").lower()
    model_id = str(model or "").lower()
    if any(m in model_id for m in _NESTED_THINKING_MODELS) or any(
        m in endpoint for m in _NESTED_THINKING_ENDPOINTS
    ):
        return "deepseek"
    if any(m in endpoint for m in _OPENAI_ENDPOINTS):
        return _openai_reasoning_style(model_id)
    if any(m in endpoint for m in _PARAMLESS_ENDPOINTS):
        return "off"
    return "qwen"


def thinking_disable_body(style: str) -> dict:
    """Request-body fragment that disables thinking for a concrete style."""
    if style == "deepseek":
        return {"thinking": {"type": "disabled"}}
    if style == "qwen":
        return {"enable_thinking": False}
    if style == "vllm":
        return {"chat_template_kwargs": {"enable_thinking": False}}
    if style == "openai":
        return {"reasoning_effort": "none"}
    if style == "minimal":
        return {"reasoning_effort": "minimal"}
    return {}


class Translator:
    def __init__(
        self,
        api_base,
        api_key,
        model,
        target_language="zh",
        max_tokens=256,
        temperature=0.3,
        streaming=True,
        system_prompt=None,
        proxy="none",
        no_system_role=False,
        no_think=False,
        json_response=False,
        timeout=10,
        overrides=None,
        extra_body=None,
        thinking_style=None,
    ):
        self._client = make_openai_client(api_base, api_key, proxy, timeout=timeout)
        self._client_args = (api_base, api_key, proxy)
        self._users = _ClientUsers()
        self._api_base = api_base or ""
        self._no_system_role = no_system_role
        if thinking_style is None:
            # legacy configs only carry the no_think bool
            thinking_style = "auto" if no_think else "off"
        self._thinking_style = resolve_thinking_style(
            thinking_style, api_base, model
        )
        self._json_response = json_response
        if self._thinking_style != "off":
            log.info(
                f"Translator: thinking disabled for {model} via "
                f"{self._thinking_style} style "
                f"({thinking_disable_body(self._thinking_style)})"
            )
        if json_response:
            log.info(f"Translator: json_response enabled for {model}")
        self._model = model
        self._target_language = target_language
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._streaming = streaming
        self._timeout = timeout
        self._overrides = {k: v for k, v in (overrides or {}).items() if v is not None}
        self._extra_body = dict(extra_body) if extra_body else {}
        if self._overrides:
            log.info(f"Translator overrides: {self._overrides}")
        if self._extra_body:
            log.info(f"Translator extra_body keys: {sorted(self._extra_body)}")
        self._system_prompt_template = system_prompt or DEFAULT_PROMPT
        self._context_turns = 0
        self._history = []  # (source_text, translated_text)
        self._last_prompt_tokens = 0
        self._last_completion_tokens = 0
        self._stream_usage = True

    @property
    def last_usage(self):
        """(prompt_tokens, completion_tokens) of the last call."""
        return self._last_prompt_tokens, self._last_completion_tokens

    def set_target_language(self, target_language: str):
        self._target_language = target_language

    def set_timeout(self, timeout: int):
        self._timeout = timeout
        self._client = self._client.copy(timeout=timeout)

    def close(self):
        """Close the HTTP client once in-flight calls, clones' included, finish."""
        if self._users.retire():
            _close_client(self._client)

    @contextlib.contextmanager
    def _call_client(self):
        if not self._users.enter():
            # called after close() already ran: use a one-off client
            client = make_openai_client(*self._client_args, timeout=self._timeout)
            try:
                yield client
            finally:
                _close_client(client)
            return
        try:
            yield self._client
        finally:
            if self._users.leave():
                _close_client(self._client)

    def set_context_turns(self, n: int):
        self._context_turns = n
        if n == 0:
            self._history.clear()

    def _format_context(self) -> str:
        if self._context_turns <= 0 or not self._history:
            return ""
        lines = []
        for src, tgt in self._history[-self._context_turns:]:
            lines.append(f"Source: {src}")
            lines.append(f"Translation: {tgt}")
            lines.append("")
        return "\n".join(lines).rstrip()

    @classmethod
    def from_model(cls, model: dict, target_language="zh", system_prompt=None, timeout=10,
                   max_tokens=256, temperature=0.3, context_turns=0):
        """Build a translator from a saved model entry (user_settings.json `models`)."""
        t = cls(
            api_base=model["api_base"],
            api_key=model["api_key"],
            model=model["model"],
            target_language=target_language,
            max_tokens=max_tokens,
            temperature=temperature,
            streaming=model.get("streaming", True),
            system_prompt=model.get("system_prompt") or system_prompt,
            proxy=model.get("proxy", "none"),
            no_system_role=model.get("no_system_role", False),
            no_think=model.get("no_think", True),
            thinking_style=model.get("thinking_style"),
            json_response=model.get("json_response", False),
            timeout=timeout,
            overrides=model.get("overrides"),
            extra_body=model.get("extra_body"),
        )
        t.set_context_turns(model.get("context_turns", context_turns))
        return t

    def with_target_language(self, target_language: str) -> "Translator":
        """Clone with another target language. Shares the client and has no history."""
        t = copy.copy(self)
        t._target_language = target_language
        t._overrides = dict(self._overrides)
        t._extra_body = dict(self._extra_body)
        t._context_turns = 0
        t._history = []
        t._last_prompt_tokens = 0
        t._last_completion_tokens = 0
        return t

    def _build_system_prompt(self, source_lang):
        src = LANGUAGE_DISPLAY.get(source_lang, source_lang)
        tgt = LANGUAGE_DISPLAY.get(self._target_language, self._target_language)
        try:
            prompt = self._system_prompt_template.format(
                source_lang=src,
                target_lang=tgt,
                context=self._format_context(),
            )
        except (KeyError, IndexError, ValueError) as e:
            log.warning(f"Bad prompt template, falling back to default: {e}")
            prompt = DEFAULT_PROMPT.format(source_lang=src, target_lang=tgt)
        if self._json_response:
            prompt += '\nRespond in JSON format: {"t": "translated text"}'
        return prompt

    def _build_messages(self, system_prompt, text):
        if self._no_system_role:
            msgs = [{"role": "user", "content": f"{system_prompt}\n{text}"}]
        else:
            msgs = [{"role": "system", "content": system_prompt}]
            if (
                self._context_turns > 0
                and self._history
                and "{context}" not in self._system_prompt_template
            ):
                for src, tgt in self._history[-self._context_turns:]:
                    msgs.append({"role": "user", "content": src})
                    msgs.append({"role": "assistant", "content": tgt})
            msgs.append({"role": "user", "content": text})
        return msgs

    def _append_history(self, text, result):
        if self._context_turns > 0 and result:
            self._history.append((text, result))
            max_keep = self._context_turns + 2
            if len(self._history) > max_keep:
                self._history = self._history[-self._context_turns:]

    def _build_request_kwargs(self, system_prompt, text, stream=False):
        kwargs = dict(
            model=self._model,
            messages=self._build_messages(system_prompt, text),
            max_tokens=self._max_tokens,
            temperature=self._temperature,
        )
        if _rejects_temperature(self._api_base, self._model, self._thinking_style):
            del kwargs["temperature"]
        for k in _OVERRIDE_KEYS:
            if k in self._overrides:
                kwargs[k] = self._overrides[k]
        if is_openai_endpoint(self._api_base):
            kwargs["max_completion_tokens"] = kwargs.pop("max_tokens")
        extra_body = thinking_disable_body(self._thinking_style)
        if self._extra_body:
            extra_body.update(self._extra_body)
        if extra_body:
            kwargs["extra_body"] = extra_body
        if self._json_response:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "translation",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {"t": {"type": "string"}},
                        "required": ["t"],
                        "additionalProperties": False,
                    },
                },
            }
        if stream:
            kwargs["stream"] = True
        return kwargs

    def translate(self, text: str, source_language: str = "en"):
        system_prompt = self._build_system_prompt(source_language)
        with self._call_client() as client:
            if self._streaming:
                result = self._translate_streaming(client, system_prompt, text)
            else:
                result = self._translate_sync(client, system_prompt, text)
        if self._check_repetition(result):
            raise RepetitionError(result)
        self._append_history(text, result)
        return result

    def translate_iter(self, text: str, source_language: str = "en"):
        """Yield accumulated partial text while streaming; the last value is the final result.

        Non-streaming and json_response modes yield only the final result.
        """
        with self._call_client() as client:
            yield from self._iter_translation(client, text, source_language)

    def _iter_translation(self, client, text, source_language):
        system_prompt = self._build_system_prompt(source_language)
        if not self._streaming:
            result = self._translate_sync(client, system_prompt, text)
            self._append_history(text, result)
            yield result
            return

        self._last_prompt_tokens = 0
        self._last_completion_tokens = 0
        stream = self._open_stream(client, system_prompt, text)

        deadline = time.monotonic() + self._timeout
        chunks = []
        try:
            for chunk in stream:
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"Translation exceeded {self._timeout}s total timeout"
                    )
                if hasattr(chunk, "usage") and chunk.usage:
                    self._last_prompt_tokens = chunk.usage.prompt_tokens or 0
                    self._last_completion_tokens = chunk.usage.completion_tokens or 0
                if chunk.choices:
                    delta = chunk.choices[0].delta
                    if delta.content:
                        chunks.append(delta.content)
                        if not self._json_response:
                            yield "".join(chunks)
        finally:
            _close_stream(stream)
        result = "".join(chunks).strip()
        if self._json_response:
            result = self._extract_json_translation(result)
        self._warn_if_thinking_burned(result)
        if self._check_repetition(result):
            raise RepetitionError(result)
        self._append_history(text, result)
        yield result

    def _extract_json_translation(self, raw: str) -> str:
        """The "t" field of a JSON reply, else the raw text."""
        try:
            data = json.loads(raw)
            if isinstance(data, dict) and "t" in data:
                return data["t"]
        except (json.JSONDecodeError, TypeError):
            pass
        return raw

    def _warn_if_thinking_burned(self, result: str):
        """Diagnose empty completions caused by an unclosed thinking mode."""
        if result or self._last_completion_tokens <= 0:
            return
        log.warning(
            f"Empty translation but {self._last_completion_tokens} completion "
            "tokens were used - the model likely spent the whole max_tokens "
            "budget on reasoning; pick the correct thinking style for this "
            f"provider in the model edit dialog (current: {self._thinking_style})"
        )
        raise ThinkingBudgetError(
            f"[error: empty completion, check thinking_style ({self._thinking_style})]"
        )

    @staticmethod
    def _check_repetition(text: str) -> bool:
        if not text or len(text) < 40:
            return False
        for plen in range(8, len(text) // 2 + 1):
            if text[plen:plen * 2] == text[:plen]:
                return True
        return False

    def _translate_sync(self, client, system_prompt, text):
        kwargs = self._build_request_kwargs(system_prompt, text, stream=False)
        resp = client.chat.completions.create(**kwargs)
        self._last_prompt_tokens = 0
        self._last_completion_tokens = 0
        if resp.usage:
            self._last_prompt_tokens = resp.usage.prompt_tokens or 0
            self._last_completion_tokens = resp.usage.completion_tokens or 0
        result = (resp.choices[0].message.content or "").strip()
        if self._json_response:
            result = self._extract_json_translation(result)
        self._warn_if_thinking_burned(result)
        return result

    def _open_stream(self, client, system_prompt, text):
        kwargs = self._build_request_kwargs(system_prompt, text, stream=True)
        create = client.chat.completions.create
        if not self._stream_usage:
            return create(**kwargs)
        try:
            return create(**kwargs, stream_options={"include_usage": True})
        except openai.BadRequestError as exc:
            stream = create(**kwargs)
            self._stream_usage = False
            log.info(f"Provider rejected stream_options, sending without it from now on: {exc}")
            return stream

    def _translate_streaming(self, client, system_prompt, text):
        self._last_prompt_tokens = 0
        self._last_completion_tokens = 0
        stream = self._open_stream(client, system_prompt, text)

        deadline = time.monotonic() + self._timeout
        chunks = []
        try:
            for chunk in stream:
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"Translation exceeded {self._timeout}s total timeout"
                    )
                if hasattr(chunk, "usage") and chunk.usage:
                    self._last_prompt_tokens = chunk.usage.prompt_tokens or 0
                    self._last_completion_tokens = chunk.usage.completion_tokens or 0
                if chunk.choices:
                    delta = chunk.choices[0].delta
                    if delta.content:
                        chunks.append(delta.content)
        finally:
            _close_stream(stream)
        result = "".join(chunks).strip()
        if self._json_response:
            result = self._extract_json_translation(result)
        self._warn_if_thinking_burned(result)
        return result
