import threading
from unittest.mock import MagicMock

import numpy as np

import main
from local_agreement import HypothesisBuffer, tokenize


def _app():
    app = MagicMock()
    app._asr_stabilization = "agreement"
    app._stable_subtitles = False
    app._interim_pending = ""
    app._prompt_context = ""
    app._speech_started_at = None
    app._tentative_shown = False
    app._interim_active = False
    app._agreement = HypothesisBuffer()
    app._overlay = MagicMock()
    app._subwin = None
    app._panel = None
    app._vad_lock = threading.Lock()
    app._vad = MagicMock()
    app._uses_agreement = lambda: app._asr_stabilization != "legacy"
    app._clear_tentative_display = lambda: main.LiveTranslateApp._clear_tentative_display(app)
    app._get_segmenter = main.LiveTranslateApp._get_segmenter
    app._split_sentences = lambda text, lang="en", comma_fallback=True: main.LiveTranslateApp._split_sentences(
        app, text, lang, comma_fallback
    )
    app._is_short_utterance = main.LiveTranslateApp._is_short_utterance
    app._agreement_taken_text = lambda source, parts: main.LiveTranslateApp._agreement_taken_text(
        app, source, parts
    )
    app._process_segment_text = MagicMock()
    app._log_speech_latency = lambda kind: main.LiveTranslateApp._log_speech_latency(app, kind)
    return app


def test_commit_uses_word_end_and_leaves_the_tail():
    app = _app()
    words = [
        {"word": " Hello", "start": 0.0, "end": 0.4},
        {"word": " world.", "start": 0.4, "end": 0.9},
        {"word": " This", "start": 0.9, "end": 1.2},
        {"word": " stays", "start": 1.2, "end": 1.6},
    ]
    tokens = tokenize("Hello world. This stays")
    app._agreement.insert(tokens, words)
    app._agreement.insert(tokens, words)
    audio = np.zeros(16000 * 3, dtype=np.float32)
    ok = main.LiveTranslateApp._commit_agreement_hold(app, "en", 40.0, audio, False)
    assert ok is True
    sent = app._process_segment_text.call_args[0][0]
    assert "Hello" in sent and "world" in sent
    assert "stays" not in sent
    app._vad.trim_front.assert_called_once()
    trim_samples = app._vad.trim_front.call_args[0][0]
    assert trim_samples == int(round(0.9 * 16000))
    assert "stays" in app._agreement.confirmed_text() or "This" in app._agreement.pending_text()


def test_final_flush_merges_short_pending_and_sends_the_rest():
    app = _app()
    app._interim_pending = "Hi"
    app._agreement.insert(tokenize("there now"))
    app._agreement.flush()
    audio = np.zeros(16000, dtype=np.float32)
    ok = main.LiveTranslateApp._commit_agreement_hold(app, "en", 10.0, audio, True)
    assert ok is True
    sent = app._process_segment_text.call_args[0][0]
    assert sent.startswith("Hi")
    assert "there" in sent
    app._vad.trim_front.assert_not_called()


def test_stable_mode_does_not_show_tentative_text():
    app = _app()
    app._stable_subtitles = True
    app._agreement.insert(tokenize("not yet"))
    main.LiveTranslateApp._show_agreement_tentative(app)
    app._overlay.update_tentative.assert_called_with("")


def test_realtime_tentative_includes_the_unconfirmed_tail():
    app = _app()
    app._agreement.insert(tokenize("hello there"))
    main.LiveTranslateApp._show_agreement_tentative(app)
    shown = app._overlay.update_tentative.call_args[0][0]
    assert "hello" in shown and "there" in shown


def test_final_segment_is_not_split_at_commas():
    app = _app()
    text = "He told us he had climbed this mountain every Sunday for 30 years, rain, or shine."
    app._agreement.insert(tokenize(text))
    app._agreement.flush()
    audio = np.zeros(16000 * 5, dtype=np.float32)
    assert main.LiveTranslateApp._commit_agreement_hold(app, "en", 10.0, audio, True)
    sent = [c[0][0] for c in app._process_segment_text.call_args_list]
    assert len(sent) == 1 and sent[0].endswith("or shine.")


def test_final_segment_still_splits_at_sentence_ends():
    app = _app()
    app._agreement.insert(tokenize("Check the forecast first. But do not let it decide your day for you."))
    app._agreement.flush()
    audio = np.zeros(16000 * 5, dtype=np.float32)
    assert main.LiveTranslateApp._commit_agreement_hold(app, "en", 10.0, audio, True)
    assert app._process_segment_text.call_count == 2
