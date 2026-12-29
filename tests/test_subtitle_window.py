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


def _fm(qapp, size=20):
    from PySide6.QtGui import QFont
    return QFontMetrics(QFont("Microsoft YaHei UI", size))


@pytest.mark.parametrize("text", [
    "当时心想「真的假的？」，没想到居然成了，大家觉得呢？",
    "「えっ、マジで？」って思ったけど、意外といけた。ちょっと待って！",
    "The price went from $1,299 to $849 at https://store.example.com/deals today, honestly insane.",
    "오늘은 정말 좋은 날씨네요 다들 즐거운 하루 보내세요",
])
def test_wrap_text_respects_line_break_rules(qapp, text):
    from subtitle_window import _NO_END, _NO_START, wrap_text
    fm = _fm(qapp)
    for width in (120, 180, 260):
        lines = wrap_text(text, fm, width)
        assert "".join(lines).replace(" ", "") == text.replace(" ", "")
        for i, line in enumerate(lines):
            assert fm.horizontalAdvance(line) <= width or " " not in line
            if i:
                assert line[0] not in _NO_START
            if i < len(lines) - 1:
                assert line[-1] not in _NO_END
        parts = {part for line in lines for part in line.split()}
        for word in text.split():
            if word.isascii() and fm.horizontalAdvance(word) <= width:
                assert word in parts, (word, lines)


def test_balance_lines_fixes_orphan(qapp):
    from subtitle_window import balance_lines, wrap_text
    fm = _fm(qapp)
    text = "接下来我打算在新地图上和大家一起打排位赛冲分。"
    width = fm.horizontalAdvance(text[:-2]) + 1
    assert len(wrap_text(text, fm, width)[-1]) <= 2
    balanced = balance_lines(text, fm, width)
    assert len(balanced) == 2 and len(balanced[-1]) > 2


def _layout_window(qapp, **layout):
    win = SubtitleWindow({"auto_hide_timeout": 0, "sentences": 1, "window_width": 400, **layout})
    win._min_display_ms = 0
    win._refresh_timer.setInterval(0)
    return win


LONG = "This is a very long subtitle sentence that keeps going and going so it needs several lines to fit in"


def test_wrap_mode_keeps_the_last_lines(qapp):
    win = _layout_window(qapp, layout_mode="wrap", max_lines=2, overflow_keep="tail", fixed_height=True, grow="up")
    tw = win._text_widgets[0]
    win.upsert_original(1, LONG)
    _pump(qapp)
    assert len(tw._wrapped_lines) == 2 and LONG.endswith(tw._wrapped_lines[-1])


def test_ellipsis_mode_marks_cut(qapp):
    win = _layout_window(qapp, layout_mode="ellipsis", max_lines=1, overflow_keep="tail", fixed_height=True)
    tw = win._text_widgets[0]
    win.upsert_original(1, LONG)
    _pump(qapp)
    assert len(tw._wrapped_lines) == 1 and tw._wrapped_lines[0].startswith("...")
    win.apply_settings({**win._settings, "overflow_keep": "head"})
    _pump(qapp)
    assert win._text_widgets[0]._wrapped_lines[0].endswith("...")


def test_shrink_mode_scales_font_down_to_floor(qapp):
    win = _layout_window(qapp, layout_mode="shrink", max_lines=2, fixed_height=True)
    tw = win._text_widgets[0]
    win.upsert_original(1, LONG[:70])
    _pump(qapp)
    assert tw._draw_font.pointSizeF() < tw._font.pointSizeF()
    assert tw._draw_font.pointSizeF() >= tw._font.pointSizeF() * 0.7 - 0.01
    assert len(tw._wrapped_lines) <= 2


def test_fixed_height_window_does_not_resize(qapp):
    win = _layout_window(qapp, layout_mode="wrap", max_lines=2, fixed_height=True, grow="up")
    h = win.height()
    for i, text in enumerate(["hi", LONG, "ok", LONG[:40]]):
        win.upsert_original(i + 1, text)
        _pump(qapp)
        assert win.height() == h


def test_auto_height_grows_up_and_shrinks_late(qapp):
    win = _layout_window(qapp, layout_mode="wrap", max_lines=3, fixed_height=False, grow="up")
    win.move(100, 500)
    bottom = win.y() + win.height()
    win.upsert_original(1, LONG)
    _pump(qapp)
    win._height_anim.setCurrentTime(1000)
    _pump(qapp)
    assert win.y() + win.height() == bottom
    tall = win.height()
    win.upsert_original(2, "short")
    _pump(qapp)
    assert win.height() == tall and win._shrink_timer.isActive()
    win._shrink_timer.timeout.emit()
    win._height_anim.setCurrentTime(1000)
    _pump(qapp)
    assert win.height() < tall and win.y() + win.height() == bottom


def test_rollup_keeps_history_lines(qapp):
    win = _layout_window(qapp, layout_mode="rollup", max_lines=3, fixed_height=True)
    tw = win._text_widgets[0]
    for i, text in enumerate(["first line", "second line", "third line", "fourth line"]):
        win.upsert_original(i + 1, text)
        _pump(qapp)
    assert tw._wrapped_lines == ["second line", "third line", "fourth line"]


def test_old_settings_keep_legacy_layout(qapp):
    from subtitle_window import layout_options, _merge_settings, DEFAULT_SUBTITLE_WIN_SETTINGS
    legacy = layout_options(_merge_settings(DEFAULT_SUBTITLE_WIN_SETTINGS, {"window_width": 900}))
    assert legacy == {"mode": "wrap", "max_lines": 0, "keep": "tail", "fixed": False, "grow": "center"}
    fresh = layout_options(_merge_settings(DEFAULT_SUBTITLE_WIN_SETTINGS, None))
    assert fresh["fixed"] and fresh["max_lines"] == 2 and fresh["grow"] == "up"


def test_rollup_translation_history_survives_new_sentence(qapp):
    win = _layout_window(qapp, layout_mode="rollup", max_lines=3, fixed_height=True, lines=[
        {"type": "translation", "lang": "zh"}])
    tw = win._text_widgets[0]
    win.upsert_original(1, "a")
    win.update_translation(1, "zh", "first")
    _pump(qapp)
    win.upsert_original(2, "b")
    _pump(qapp)
    win.update_translation(2, "zh", "second")
    _pump(qapp)
    assert tw._wrapped_lines == ["first", "second"]
    win.clear()
    assert tw._history == []


def test_settings_widget_applies_layout_preset(qapp):
    from subtitle_settings import SubtitleSettingsWidget
    w = SubtitleSettingsWidget({"window_width": 800})
    assert w._collect()["max_lines"] == 0
    w._layout_mode.setCurrentIndex(w._layout_mode.findData("rollup"))
    data = w._collect()
    assert data["layout_mode"] == "rollup" and data["max_lines"] == 3 and data["fixed_height"] is True
    assert not w._overflow_row.isEnabled()
    assert w._preview._win._settings["layout_mode"] == "rollup"
    w._preview.hide()


@pytest.mark.parametrize("grow", ["up", "center", "down"])
def test_startup_restores_saved_position_without_height_shift(qapp, grow):
    cfg = {
        "auto_hide_timeout": 0,
        "sentences": 1,
        "window_width": 400,
        "layout_mode": "wrap",
        "max_lines": 0,
        "fixed_height": False,
        "grow": grow,
        "window_x": 180,
        "window_y": 320,
    }
    win = SubtitleWindow(cfg)
    assert (win.x(), win.y()) == (180, 320)
    assert (win.saved_position().x(), win.saved_position().y()) == (180, 320)


def test_apply_settings_moves_window_when_position_changes(qapp):
    cfg = {
        "auto_hide_timeout": 0,
        "sentences": 1,
        "window_width": 400,
        "layout_mode": "wrap",
        "max_lines": 0,
        "fixed_height": False,
        "grow": "up",
        "window_x": 150,
        "window_y": 400,
    }
    win = SubtitleWindow(cfg)
    win._min_display_ms = 0
    win._refresh_timer.setInterval(0)
    emitted = []
    win.position_changed.connect(lambda: emitted.append((win.x(), win.y())))

    win.apply_settings({**cfg, "window_x": 220, "window_y": 340})
    assert (win.x(), win.y()) == (220, 340)
    assert (win.saved_position().x(), win.saved_position().y()) == (220, 340)
    assert emitted == []

    # Growing up keeps bottom edge stable and does not overwrite saved_position.
    bottom = win.y() + win.height()
    win.upsert_original(1, LONG)
    _pump(qapp)
    win._height_anim.setCurrentTime(1000)
    _pump(qapp)
    assert win.y() < 340
    assert win.y() + win.height() == bottom
    assert (win.saved_position().x(), win.saved_position().y()) == (220, 340)
    assert emitted == []

    # Unrelated settings change must not jump the grown window back to base y.
    win.apply_settings({**win._settings, "line_spacing": 10})
    assert win.y() + win.height() == bottom


def test_grow_up_clamps_to_screen_top_and_recovers(qapp):
    geo = qapp.primaryScreen().geometry()
    win = _layout_window(
        qapp,
        layout_mode="wrap",
        max_lines=0,
        fixed_height=False,
        grow="up",
        window_x=100,
        window_y=geo.top() + 20,
    )
    start_y = win.y()
    base_bottom = start_y + win.height()
    win.upsert_original(1, LONG * 4)
    _pump(qapp)
    win._height_anim.setCurrentTime(1000)
    _pump(qapp)
    assert win.y() == geo.top()
    assert win.saved_position().y() == start_y

    win.upsert_original(2, "short")
    _pump(qapp)
    win._shrink_timer.timeout.emit()
    win._height_anim.setCurrentTime(1000)
    _pump(qapp)
    assert win.y() == start_y
    assert win.y() + win.height() == base_bottom


def test_grow_down_clamps_to_screen_bottom_and_recovers(qapp):
    geo = qapp.primaryScreen().geometry()
    probe = _layout_window(qapp, layout_mode="wrap", max_lines=0, fixed_height=False, grow="down")
    start_y = geo.top() + geo.height() - probe.height() - 10
    win = _layout_window(
        qapp,
        layout_mode="wrap",
        max_lines=0,
        fixed_height=False,
        grow="down",
        window_x=100,
        window_y=start_y,
    )
    assert win.y() == start_y
    win.upsert_original(1, LONG)
    _pump(qapp)
    win._height_anim.setCurrentTime(1000)
    _pump(qapp)
    assert win.y() + win.height() <= geo.top() + geo.height()
    assert win.y() < start_y
    assert win.y() >= geo.top()
    assert win.saved_position().y() == start_y

    win.upsert_original(2, "short")
    _pump(qapp)
    win._shrink_timer.timeout.emit()
    win._height_anim.setCurrentTime(1000)
    _pump(qapp)
    assert win.y() == start_y
