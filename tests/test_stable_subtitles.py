import os
from unittest.mock import MagicMock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

main = pytest.importorskip("main")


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


def _app(stable, fail=False):
    app = MagicMock()
    app._stable_subtitles = stable
    app._translator = _Translator(fail)
    app._target_language = "en"
    app._subwin.isVisible.return_value = True
    app._compute_cost.return_value = 0.0
    app._translate_count = app._total_prompt_tokens = app._total_completion_tokens = app._asr_count = 0
    app._show_translate_error = lambda *a: main.LiveTranslateApp._show_translate_error(app, *a)
    app._format_translate_error = lambda e: "[timeout]"
    return app


def _subwin_calls(app):
    return [(c[0], c[1]) for c in app._subwin.method_calls if c[0] in ("upsert_original", "update_translation")]


def test_realtime_streams_partials():
    app = _app(stable=False)
    main.LiveTranslateApp._translate_async(app, 1, "こんにちは", "ja")
    app._overlay.update_streaming.assert_called()
    assert ("update_translation", (1, "en", "Hel")) in _subwin_calls(app)
    assert all(name != "upsert_original" for name, _ in _subwin_calls(app))


def test_stable_shows_final_once_with_original():
    app = _app(stable=True)
    main.LiveTranslateApp._translate_async(app, 1, "こんにちは", "ja")
    app._overlay.update_streaming.assert_not_called()
    app._overlay.update_translation.assert_called_once_with(1, "Hello", pytest.approx(0, abs=1e4))
    assert _subwin_calls(app) == [
        ("update_translation", (1, "en", "Hello")),
        ("upsert_original", (1, "こんにちは")),
    ]


def test_stable_error_keeps_original():
    app = _app(stable=True, fail=True)
    main.LiveTranslateApp._translate_async(app, 2, "テスト", "ja")
    assert _subwin_calls(app) == [
        ("update_translation", (2, "en", "[timeout]")),
        ("upsert_original", (2, "テスト")),
    ]
