import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QElapsedTimer
from PySide6.QtWidgets import QApplication, QWidget

import control_panel

_GPU = {"driver": 13040, "gpus": [{"index": 0, "name": "GPU", "memory": 12 << 30, "cc": (8, 9)}]}


def _settle(ms=600):
    timer = QElapsedTimer()
    timer.start()
    while timer.elapsed() < ms:
        QApplication.processEvents()


def _dialog(info):
    QApplication.instance() or QApplication([])
    host = QWidget()
    return host, control_panel._WhisperRuntimeDialog(host, info=info)


def test_success_closes_and_reports_installed():
    host, dlg = _dialog(_GPU)
    assert dlg.variant() == "cuda"
    results = []
    dlg.finished.connect(results.append)
    dlg._on_finished(True, "")
    _settle()
    assert dlg.installed
    assert results == [dlg.DialogCode.Accepted]
    host.deleteLater()


def test_cancel_and_failure_keep_or_close_dialog():
    host, dlg = _dialog({})
    assert dlg.variant() == "cpu"
    assert dlg._combo.count() == 1
    dlg._on_finished(False, "boom")
    assert not dlg.installed and "boom" in dlg._status.text()
    results = []
    dlg.finished.connect(results.append)
    dlg.reject()
    _settle()
    assert results == [dlg.DialogCode.Rejected]
    host.deleteLater()
