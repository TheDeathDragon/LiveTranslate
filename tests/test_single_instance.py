import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

import paths
import single_instance

app = QApplication.instance() or QApplication([])


def _wait(ms):
    loop = QEventLoop()
    QTimer.singleShot(ms, loop.quit)
    loop.exec()


def test_second_instance_wakes_the_first(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "app_data_dir", lambda: tmp_path)
    first = single_instance.SingleInstance()
    woken = []
    first.activated.connect(lambda: woken.append(True))
    assert first.acquire()

    second = single_instance.SingleInstance()
    assert not second.acquire(wait_ms=100)
    _wait(200)
    assert woken

    first.release()
    third = single_instance.SingleInstance()
    assert third.acquire(wait_ms=100)
    third.release()
