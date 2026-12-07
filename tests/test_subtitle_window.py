import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QCoreApplication
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from subtitle_window import SubtitleWindow


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _window(qapp):
    win = SubtitleWindow({"auto_hide_timeout": 0, "sentences": 1})
    win._min_display_ms = 0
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
