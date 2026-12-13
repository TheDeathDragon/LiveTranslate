import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QSize, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from subtitle_overlay import SubtitleOverlay


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def ov(qapp):
    w = SubtitleOverlay()
    yield w
    w.close()
    w.deleteLater()


def test_message_states(ov):
    ov._on_add_message(1, "10:00:00", "こんにちは", "ja", 100.0)
    msg = ov._messages[1]
    assert msg._state == "pending"
    msg.update_streaming("你")
    assert msg._state == "streaming"
    ov._on_update_translation(1, "你好", 300.0)
    assert msg._state == "done"
    assert "你好" in msg._main.text()
    ov._on_add_message(2, "10:00:01", "你好", "zh", 90.0)
    ov._on_update_translation(2, "", 0.0)
    assert ov._messages[2]._state == "same"
    assert not ov._messages[2]._sub.isVisibleTo(ov._messages[2])


def test_error_text_strips_brackets(ov):
    ov._on_add_message(1, "t", "x", "ja", 1.0)
    ov._on_update_translation(1, "[HTTP 401]", 0.0)
    text = ov._messages[1]._main.text()
    assert "HTTP 401" in text and "[HTTP" not in text


def test_trim_and_fade(ov):
    ov._max_messages = 5
    for i in range(1, 9):
        ov._on_add_message(i, "t", f"o{i}", "ja", 1.0)
    assert sorted(ov._messages) == [4, 5, 6, 7, 8]
    assert ov._messages[8]._fade == 0.0
    assert ov._messages[4]._fade > ov._messages[7]._fade


def test_options_emit_once(ov):
    seen = []
    ov.option_toggled.connect(lambda n, v: seen.append((n, v)))
    ov.set_option("auto_scroll", False)
    ov.set_option("auto_scroll", False)
    ov.set_option("taskbar", True)
    assert seen == [("auto_scroll", False), ("taskbar", True)]
    assert ov.option("taskbar") is True


def test_chip_and_language_signals(ov):
    got = []
    ov.target_language_changed.connect(lambda c: got.append(("tgt", c)))
    ov.source_language_changed.connect(lambda c: got.append(("src", c)))
    ov.model_switch_requested.connect(lambda i: got.append(("model", i)))
    ov.set_models([{"name": "A"}, {"name": "B"}], 0)
    ov._pick_target("en")
    ov._pick_source("ja")
    ov._pick_model(1)
    assert got == [("tgt", "en"), ("src", "ja"), ("model", 1)]
    assert "B" in ov._chip.text() and "en" in ov._chip.text()


def test_mode_and_clear(ov):
    modes = []
    ov.mode_changed.connect(modes.append)
    ov.toggle_mode()
    assert ov._compact and modes == ["compact"]
    ov.set_mode("full")
    assert not ov._compact and modes == ["compact"]
    ov._on_add_message(1, "t", "o", "ja", 1.0)
    ov._on_clear()
    assert ov._messages == {}
    assert ov._empty.isVisibleTo(ov)


def test_export_text(ov):
    ov._on_add_message(1, "10:00", "a", "ja", 1.0)
    ov._on_update_translation(1, "b", 1.0)
    ov._on_add_message(2, "10:01", "c", "ja", 1.0)
    assert ov.export_text("translation") == "[10:00] b\n"
    assert ov.export_text("original") == "[10:00] a\n[10:01] c\n"
    assert "  -> b" in ov.export_text("both")


def test_apply_style_schemes(ov):
    for scheme in ("default", "nord", "custom"):
        for mode in ("dark", "light"):
            ov.apply_style({"scheme": scheme, "overlay_mode": mode, "bg_color": "#ffffff"})
    ov.apply_style({"preset": "light"})
    assert ov._tk["is_dark"] is False


def test_update_tentative_is_one_pending_line(ov):
    ov.update_tentative("hello there")
    msg = ov._tentative
    assert msg is not None
    assert msg._state == "tentative"
    assert not msg._main.isVisible()
    assert "hello there" in msg._sub.text()
    assert msg._sub.color() == ov._tk["meta"]
    assert "..." not in msg._main.text()
    ov._on_add_message(1, "t", "done sentence", "en", 10.0)
    assert ov._msg_layout.indexOf(msg) > ov._msg_layout.indexOf(ov._messages[1])
    ov.update_tentative("there")
    assert ov._tentative is msg
    assert "there" in msg._sub.text()
    assert "hello" not in msg._sub.text()
    ov.update_tentative("")
    assert ov._tentative is None
    ov.update_tentative("again")
    ov._on_clear()
    assert ov._tentative is None
    assert ov._messages == {}


def test_anki_request_uses_selection(ov):
    got = []
    ov.anki_requested.connect(lambda *a: got.append(a))
    ov._on_add_message(1, "12:34", "昨日を振り返る", "ja", 1.0)
    ov._on_update_translation(1, "回顾昨天", 1.0)
    msg = ov._messages[1]
    msg._send_to_anki()
    msg._sub.setSelection(3, 4)
    msg._send_to_anki()
    assert got[0] == ("", "昨日を振り返る", "回顾昨天", "12:34")
    assert got[1][0] == "振り返る"


def test_clear_emits_cleared(ov, qapp):
    hits = []
    ov.cleared.connect(lambda: hits.append(1))
    ov.clear_signal.emit()
    qapp.processEvents()
    assert hits == [1]


def test_auto_scroll_follows_late_growth(ov, qapp):
    from PySide6.QtCore import QElapsedTimer

    def settle(ms=500):
        t = QElapsedTimer()
        t.start()
        while t.elapsed() < ms:
            qapp.processEvents()

    ov.resize(360, 240)
    ov.show()
    for i in range(6):
        ov._on_add_message(i, "t", f"line {i}", "en", 1.0)
        ov._on_update_translation(i, "short", 1.0)
    settle()
    ov._on_add_message(9, "t", "start", "en", 1.0)
    ov._on_update_streaming(9, "a")
    ov._on_update_streaming(9, "a " * 120)
    settle()
    sb = ov._scroll.verticalScrollBar()
    assert sb.maximum() > 0
    assert sb.value() == sb.maximum()
    sb.setValue(0)
    ov._messages[9].update_streaming("b " * 200)
    settle()
    assert sb.value() == 0


def test_hover_meta_does_not_rewrap_message(ov, qapp):
    from PySide6.QtGui import QEnterEvent
    ov.resize(420, 400)
    ov.show()
    ov._on_add_message(1, "10:00:00", "This is a long original sentence that has to wrap over several lines here", "en", 80.0)
    ov._on_update_translation(1, "这是一句很长的译文，需要在悬浮窗里换成好几行才能显示完整的内容", 300.0)
    qapp.processEvents()
    msg = ov._messages[1]
    before = (msg._main.height(), msg._sub.height(), msg._sub.width())
    qapp.sendEvent(msg, QEnterEvent(QPointF(5, 5), QPointF(5, 5), QPointF(5, 5)))
    qapp.processEvents()
    msg._meta._anim.setCurrentTime(msg._meta._anim.duration())
    qapp.processEvents()
    assert msg._meta.isVisible() and msg._meta.height() > 0
    assert (msg._main.height(), msg._sub.height(), msg._sub.width()) == before
    qapp.sendEvent(msg, QEvent(QEvent.Type.Leave))
    msg._meta._anim.setCurrentTime(msg._meta._anim.duration())
    qapp.processEvents()
    assert not msg._meta.isVisible()


def test_schemes_keep_readable_contrast():
    import theme
    for name, modes in theme.SCHEMES.items():
        for mode, p in modes.items():
            assert theme.contrast(p["text"], p["bg"]) >= 7.0, (name, mode)
            assert theme.contrast(p["dim"], p["bg"]) >= 4.5, (name, mode)
            assert theme.contrast(p["meta"], p["bg"]) >= 3.0, (name, mode)


def test_retired_scheme_migrates():
    import theme
    assert theme.migrate_style({"scheme": "kanagawa"})["scheme"] in theme.SCHEMES
    assert theme.migrate_style({"preset": "one_dark"})["scheme"] in theme.SCHEMES


def test_old_messages_fade_only_to_contrast_floor(ov):
    import theme
    from subtitle_overlay import _FADE_FLOOR
    ov.apply_style({"scheme": "catppuccin", "overlay_mode": "light"})
    ov._on_add_message(1, "t", "orig", "ja", 1.0)
    ov._on_update_translation(1, "译文", 1.0)
    msg = ov._messages[1]
    msg.set_fade(0.9)
    for key, floor in _FADE_FLOOR.items():
        assert theme.contrast(msg._color(key), ov._tk["bg"]) >= floor - 0.05


def _mouse(target, kind, x, y):
    pos = QPointF(x, y)
    left = Qt.MouseButton.LeftButton
    none = Qt.MouseButton.NoButton
    button = none if kind == QEvent.Type.MouseMove else left
    buttons = none if kind == QEvent.Type.MouseButtonRelease else left
    event = QMouseEvent(kind, pos, pos, button, buttons, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(target, event)


@pytest.fixture
def screens(monkeypatch):
    from unittest.mock import Mock

    screens = [Mock() for _ in range(3)]
    screens[0].availableGeometry.return_value = QRect(0, 0, 1200, 900)
    screens[1].availableGeometry.return_value = QRect(1200, 0, 800, 600)
    screens[2].availableGeometry.return_value = QRect(-1000, -200, 1000, 800)
    app = Mock()
    app.screens.return_value = screens
    app.primaryScreen.return_value = screens[0]
    app.screenAt.side_effect = lambda p: next((s for s in screens if s.availableGeometry().contains(p)), None)
    monkeypatch.setattr("subtitle_overlay.QApplication", app)
    return screens


def test_drag_preserves_size_across_screens_and_delayed_resize(ov, screens):
    ov.resize(750, 520)
    ov.move(50, 50)
    ov.show()
    _mouse(ov._header, QEvent.Type.MouseButtonPress, 60, 60)
    for x, y in [(1150, 100), (1300, 100), (-800, -100)]:
        _mouse(ov._header, QEvent.Type.MouseMove, x, y)
        assert ov.geometry() == QRect(x - 10, y - 10, 750, 520)
    ov.resize(625, 433)
    assert ov.size() == QSize(750, 520)
    _mouse(ov._header, QEvent.Type.MouseMove, -400, 800)  # Gap between displays.
    assert ov.pos() == QPoint(-810, -110)
    _mouse(ov._header, QEvent.Type.MouseButtonRelease, -800, -100)
    ov.resize(900, 624)
    assert ov.size() == QSize(750, 520)


def test_grip_changes_both_dimensions_and_limits_oversized_resizes(ov, screens):
    ov.move(100, 100)
    ov.show()
    _mouse(ov._grip, QEvent.Type.MouseButtonPress, 660, 520)
    _mouse(ov._grip, QEvent.Type.MouseMove, 5000, 5000)
    assert ov.size() == QSize(960, 720)
    _mouse(ov._grip, QEvent.Type.MouseMove, 720, 550)
    _mouse(ov._grip, QEvent.Type.MouseButtonRelease, 720, 550)
    assert ov.size() == QSize(620, 450)
    ov.resize(744, 540)
    assert ov.size() == QSize(620, 450)


def test_restore_preserves_cross_screen_geometry(ov, screens):
    ov.restore_geometry(1140, 90, 900, 700)
    assert ov.geometry() == QRect(1140, 90, 900, 700)


@pytest.mark.parametrize("x, y, width, height", [
    (1300, 100, 20000, 16000),
    (50000, 50000, 900, 700),
    (None, None, "invalid", None),
    (10**12, -10**12, 10**12, 10**12),
])
def test_restore_recovers_invalid_geometry(ov, screens, x, y, width, height):
    ov.restore_geometry(x, y, width, height)
    screen = screens[1] if x == 1300 else screens[0]
    bounds = screen.availableGeometry()
    assert bounds.contains(ov.geometry())
    assert ov.width() <= bounds.width() * 4 // 5
    assert ov.height() <= bounds.height() * 4 // 5


def test_compact_mode_changes_height_without_losing_preferred_size(ov):
    ov.resize(560, 400)
    ov.show()
    ov.toggle_mode()
    ov._mode_anim.setCurrentTime(ov._mode_anim.duration())
    assert ov.size() == QSize(560, 160)
    ov.resize(672, 192)
    assert ov.size() == QSize(560, 160)
    ov.toggle_mode()
    ov._mode_anim.setCurrentTime(ov._mode_anim.duration())
    assert ov.size() == QSize(560, 400)
