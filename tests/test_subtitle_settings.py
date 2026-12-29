import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication, QDialog
from qfluentwidgets import PushButton, SpinBox

from subtitle_settings import LineEditDialog, SubtitleSettingsWidget
from subtitle_window import DEFAULT_SUBTITLE_WIN_SETTINGS, _merge_settings


def _app():
    return QApplication.instance() or QApplication([])


def _wait(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def _sample():
    return {
        "enabled": True,
        "sentences": 3,
        "window_width": 800,
        "line_spacing": 4,
        "window_x": 120,
        "window_y": 80,
        "bg_color": "#A1B2C3",
        "bg_opacity": 76,
        "bg_image": "backgrounds/demo.png",
        "border_radius": 6,
        "auto_hide_timeout": 0,
        "auto_hide_animation": "none",
        "auto_hide_duration": 800,
        "click_through": True,
        "lines": [
            {
                "type": "original",
                "enabled": False,
                "font_family": "Not A Real Font",
                "font_size": 18,
                "color": "#ABCDEF",
                "opacity": 200,
                "outline_enabled": False,
                "outline_color": "#010203",
                "outline_width": 4,
                "align": "left",
                "bg_image": "a/b.png",
                "entry_animation": "slide_up",
                "exit_animation": "fade",
                "animation_duration": 480,
            },
            {
                "type": "translation",
                "lang": "ja",
                "enabled": True,
                "font_family": "Microsoft YaHei",
                "font_size": 28,
                "color": "#FFD700",
                "opacity": 255,
                "outline_enabled": True,
                "outline_color": "#000000",
                "outline_width": 2,
                "align": "right",
                "bg_image": "",
                "entry_animation": "none",
                "exit_animation": "none",
                "animation_duration": 300,
            },
        ],
    }


def test_settings_round_trip():
    _app()
    src = _sample()
    widget = SubtitleSettingsWidget()
    assert widget.layout().contentsMargins().left() == 0
    assert widget.layout().contentsMargins().top() == 0
    widget.update_settings(src)
    got = widget.get_settings()
    assert got == _merge_settings(DEFAULT_SUBTITLE_WIN_SETTINGS, src)


def test_editing_line_emits_settings_changed(monkeypatch):
    _app()

    def _accept(self):
        self.findChild(SpinBox, "line-font-size").setValue(42)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(LineEditDialog, "exec", _accept)
    widget = SubtitleSettingsWidget()
    widget.resize(900, 700)
    widget.show()
    _app().processEvents()
    before = widget.get_settings()["lines"][0]
    seen = []
    widget.settings_changed.connect(seen.append)
    button = widget.findChild(PushButton, "line-edit-0")
    assert button is not None
    button.click()
    _wait(400)
    assert seen
    edited = seen[-1]["lines"][0]
    assert edited["font_size"] == 42
    assert {k: v for k, v in edited.items() if k != "font_size"} == {
        k: v for k, v in before.items() if k != "font_size"
    }
    assert seen[-1]["lines"][1] == widget.get_settings()["lines"][1]


def test_line_enable_toggle_keeps_card():
    _app()
    widget = SubtitleSettingsWidget()
    widget.update_settings(_sample())
    cards = list(widget._line_rows)
    seen = []
    widget.settings_changed.connect(seen.append)
    widget._set_enabled(0, False)
    _wait(400)
    assert list(widget._line_rows) == cards
    assert widget.get_settings()["lines"][0]["enabled"] is False
    assert seen and seen[-1]["lines"][0]["enabled"] is False


def test_set_position_syncs_spinboxes_without_emitting():
    _app()
    widget = SubtitleSettingsWidget(_sample())
    seen = []
    widget.settings_changed.connect(seen.append)
    widget.set_position(345, 678)
    _wait(300)
    assert widget._x.value() == 345
    assert widget._y.value() == 678
    assert seen == []
    assert widget.get_settings()["window_x"] == 345
    assert widget.get_settings()["window_y"] == 678
