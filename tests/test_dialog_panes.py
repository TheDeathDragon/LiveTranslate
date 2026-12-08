import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QObject, QEvent
from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])

from dialogs import ModelDownloadDialog, _ModelLoadDialog


class _Spy(QObject):
    def __init__(self):
        super().__init__()
        self.windows = []

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Type.Show and obj.isWidgetType() and obj.isWindow():
            self.windows.append(type(obj).__name__)
        return False


def test_progress_panes_never_show_as_separate_windows():
    spy = _Spy()
    app.installEventFilter(spy)
    try:
        load = _ModelLoadDialog("Loading demo")
        down = ModelDownloadDialog([{"name": "demo", "type": "x"}])
    finally:
        app.removeEventFilter(spy)
    assert spy.windows == []
    load.deleteLater()
    down.deleteLater()
