import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QCoreApplication
from PySide6.QtGui import QFontMetrics
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from subtitle_window import TENTATIVE_SENTENCE_ID, SubtitleWindow


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _window(qapp):
    win = SubtitleWindow({"auto_hide_timeout": 0, "sentences": 1})
    win._min_display_ms = 0
    win._refresh_timer.setInterval(0)
    return win


def _pump(qapp):
    qapp.processEvents()
    QCoreApplication.sendPostedEvents()


def test_upsert_original_shows_source_before_translation(qapp):
    win = _window(qapp)
    win.upsert_original(1, "hello")
    _pump(qapp)

    assert win._sentences == [
        {"id": 1, "original": "hello", "translations": {}}
    ]
    assert win._text_widgets[0]._text == "hello"
    assert win._text_widgets[1]._text == ""


def test_translation_updates_keep_original_and_same_sentence(qapp):
    win = _window(qapp)
    win.upsert_original(1, "hello")
    win.update_translation(1, "zh", "你")
    win.update_translation(1, "zh", "你好")
    _pump(qapp)

    assert len(win._sentences) == 1
    assert win._sentences[0]["original"] == "hello"
    assert win._sentences[0]["translations"]["zh"] == "你好"
    assert win._text_widgets[0]._text == "hello"
    assert win._text_widgets[1]._text == "你好"


def test_failed_translation_keeps_original(qapp):
    win = _window(qapp)
    win.upsert_original(3, "keep me")
    win.update_translation(3, "zh", "[error: HTTP 500 model=m host=api.example.com]")
    _pump(qapp)

    sentence = win._sentences[0]
    assert sentence["id"] == 3
    assert sentence["original"] == "keep me"
    assert sentence["translations"]["zh"].startswith("[")
    assert sentence["translations"]["zh"].endswith("]")
    assert win._text_widgets[0]._text == "keep me"
    assert win._text_widgets[1]._text.startswith("[")


def test_min_display_delays_sentence_switch_not_translation_updates(qapp):
    win = _window(qapp)
    win._min_display_ms = 200
    win.upsert_original(1, "first")
    win.update_translation(1, "zh", "第一")
    _pump(qapp)

    win.upsert_original(2, "second")
    win.update_translation(1, "zh", "第一句")
    win.update_translation(2, "en", "pending")
    _pump(qapp)

    assert [s["id"] for s in win._sentences] == [1]
    assert win._sentences[0]["original"] == "first"
    assert win._sentences[0]["translations"]["zh"] == "第一句"
    assert win._text_widgets[0]._text == "first"
    assert win._pending_sentence["id"] == 2
    assert win._pending_sentence["translations"]["en"] == "pending"

    QTest.qWait(250)
    assert [s["id"] for s in win._sentences] == [2]
    assert win._sentences[0]["original"] == "second"
    assert win._sentences[0]["translations"]["en"] == "pending"


def test_translation_arriving_before_original_is_kept(qapp):
    win = _window(qapp)
    win.update_translation(4, "zh", "先到")
    win.upsert_original(4, "later")
    _pump(qapp)

    assert win._sentences[0]["original"] == "later"
    assert win._sentences[0]["translations"]["zh"] == "先到"
    assert win._text_widgets[1]._text == "先到"


def test_tentative_id_stays_on_the_original_line(qapp):
    win = _window(qapp)
    win.upsert_original(TENTATIVE_SENTENCE_ID, "partial words")
    _pump(qapp)
    assert win._text_widgets[0]._text == "partial words"
    assert win._text_widgets[1]._text == ""

    win.upsert_original(1, "hello")
    _pump(qapp)
    assert [s["id"] for s in win._sentences] == [1, TENTATIVE_SENTENCE_ID]
    assert win._text_widgets[0]._text == "hello | partial words"
    assert "partial" not in win._text_widgets[1]._text

    win.upsert_original(TENTATIVE_SENTENCE_ID, "words")
    _pump(qapp)
    assert win._text_widgets[0]._text == "hello | words"

    win.upsert_original(TENTATIVE_SENTENCE_ID, "")
    _pump(qapp)
    assert [s["id"] for s in win._sentences] == [1]
    assert win._text_widgets[0]._text == "hello"


def _animated_window(qapp, duration=60):
    lines = [
        {"type": "original", "entry_animation": "fade", "exit_animation": "fade", "animation_duration": duration},
        {"type": "translation", "lang": "zh", "entry_animation": "slide_up", "exit_animation": "slide_up",
         "animation_duration": duration},
    ]
    win = SubtitleWindow({"auto_hide_timeout": 0, "sentences": 1, "lines": lines})
    win._min_display_ms = 0
    win._refresh_timer.setInterval(0)
    return win


def test_streaming_partials_do_not_restart_animations(qapp):
    win = _animated_window(qapp)
    win.upsert_original(1, "hello")
    win.update_translation(1, "zh", "你")
    _pump(qapp)
    QTest.qWait(150)
    orig, tl = win._text_widgets
    assert orig._anim_kind is None and tl._anim_kind is None

    for partial in ("你好", "你好，世", "你好，世界"):
        win.update_translation(1, "zh", partial)
        _pump(qapp)
        assert tl._anim_kind is None
        assert tl._content_opacity_val == 1.0
        assert orig._anim_kind is None
    assert tl._text == "你好，世界"


def test_new_sentence_exits_once_then_enters(qapp):
    win = _animated_window(qapp)
    win.upsert_original(1, "first")
    _pump(qapp)
    QTest.qWait(150)
    orig = win._text_widgets[0]

    win.upsert_original(2, "second")
    _pump(qapp)
    assert orig._anim_kind == "out"
    group = orig._anim_group
    win.upsert_original(TENTATIVE_SENTENCE_ID, "more")
    _pump(qapp)
    assert orig._anim_group is group
    QTest.qWait(200)
    assert orig._text == "second | more"
    assert orig._anim_kind is None
    assert orig._content_opacity_val == 1.0


def test_tentative_growth_updates_in_place(qapp):
    win = _animated_window(qapp)
    win.upsert_original(TENTATIVE_SENTENCE_ID, "partial")
    _pump(qapp)
    QTest.qWait(150)
    orig = win._text_widgets[0]
    win.upsert_original(TENTATIVE_SENTENCE_ID, "partial words")
    _pump(qapp)
    assert orig._anim_kind is None
    win.upsert_original(1, "partial words done.")
    _pump(qapp)
    assert orig._anim_kind is None
    win.upsert_original(TENTATIVE_SENTENCE_ID, "")
    _pump(qapp)
    assert orig._anim_kind is None
    assert orig._text == "partial words done."


def test_streaming_partials_are_coalesced(qapp, monkeypatch):
    win = SubtitleWindow({"auto_hide_timeout": 0, "sentences": 1})
    win._min_display_ms = 0
    win.upsert_original(1, "hello")
    _pump(qapp)
    tw = win._text_widgets[1]
    calls = []
    real = tw.set_text
    monkeypatch.setattr(tw, "set_text", lambda text, animate=True: (calls.append(text), real(text, animate)))

    text = ""
    for ch in "streaming partial translation":
        text += ch
        win.update_translation(1, "zh", text)
        _pump(qapp)
    assert len(calls) <= 1
    QTest.qWait(120)
    assert len(calls) <= 2
    assert tw._text == text


def test_new_sentence_renders_without_waiting(qapp):
    win = SubtitleWindow({"auto_hide_timeout": 0, "sentences": 1})
    win._min_display_ms = 0
    win.upsert_original(1, "hello")
    win.update_translation(1, "zh", "partial")
    win.upsert_original(2, "next")
    assert win._text_widgets[0]._text == "next"
    assert not win._refresh_timer.isActive()


def test_split_text_wraps_within_width(qapp):
    win = _window(qapp)
    tw = win._text_widgets[0]
    text = "This is a fairly long subtitle line that needs to wrap across several lines " * 3
    lines = tw.split_text(text)
    assert len(lines) > 1
    assert " ".join(lines).split() == text.split()
    fm = QFontMetrics(tw._font)
    assert all(fm.horizontalAdvance(line) <= tw.width() for line in lines)


def test_dpr_change_drops_text_cache(qapp):
    from PySide6.QtCore import QEvent

    win = _window(qapp)
    win.upsert_original(1, "hello")
    _pump(qapp)
    tw = win._text_widgets[0]
    tw._render_text_pixmap()
    assert tw._text_cache is not None
    QCoreApplication.sendEvent(tw, QEvent(QEvent.Type.DevicePixelRatioChange))
    assert tw._text_cache is None



def test_shows_original_follows_enabled_lines(qapp):
    win = SubtitleWindow({"auto_hide_timeout": 0, "lines": [
        {"type": "original", "enabled": False},
        {"type": "translation", "lang": "", "enabled": True},
    ]})
    assert win.shows_original() is False
    win._settings["lines"][0]["enabled"] = True
    assert win.shows_original() is True
    win.close()
