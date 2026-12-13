import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

import control_panel
import main


@pytest.mark.parametrize("button", ["minBtn", "closeBtn"])
def test_panel_drags_after_minimize_or_close(monkeypatch, button):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(control_panel, "_save_settings", lambda data: None)
    monkeypatch.setattr(control_panel, "_load_saved_settings", lambda: None)
    base = {"asr_engine": "sherpa", "hub": "ms", "asr_device": "cpu",
            "models": [{"name": "m", "api_base": "http://127.0.0.1:9/v1", "api_key": "k", "model": "m"}],
            "active_model": 0}
    panel = control_panel.ControlPanel(main.load_config(), saved_settings=base)
    try:
        panel.show()
        app.processEvents()
        bar = panel.titleBar
        btn = getattr(bar, button)
        # Real minimize calls Win32 APIs that fail on the offscreen platform
        btn.clicked.disconnect()
        btn.clicked.connect(panel.hide)
        QTest.mouseClick(btn, Qt.LeftButton)
        app.processEvents()
        panel.show()
        app.processEvents()
        assert bar.canDrag(QPoint(bar.width() // 2, bar.height() // 2))
    finally:
        panel.deleteLater()
        app.processEvents()
