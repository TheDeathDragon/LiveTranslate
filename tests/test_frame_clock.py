import sys

import pytest
from PySide6.QtCore import QAbstractAnimation, QEventLoop, QVariantAnimation
from PySide6.QtWidgets import QApplication

import frame_clock

app = QApplication.instance() or QApplication([])


def _ticks(duration=300):
    a = QVariantAnimation()
    a.setStartValue(0.0)
    a.setEndValue(1.0)
    a.setDuration(duration)
    values = []
    a.valueChanged.connect(values.append)
    loop = QEventLoop()
    a.finished.connect(loop.quit)
    a.start()
    assert a.state() == QAbstractAnimation.State.Running
    loop.exec()
    return values


@pytest.mark.skipif(sys.platform != "win32", reason="Qt6Core export is Windows-only")
def test_global_timer_follows_refresh_rate(monkeypatch):
    monkeypatch.setattr(frame_clock, "refresh_rate", lambda: 240.0)
    assert frame_clock.apply_rate()
    try:
        values = _ticks()
        assert values[-1] == 1.0
        assert len(values) > 40
    finally:
        monkeypatch.setattr(frame_clock, "refresh_rate", lambda: 60.0)
        frame_clock.apply_rate()


def test_frame_interval(monkeypatch):
    for hz, ms in ((240.0, 4), (165.0, 6), (60.0, 16)):
        monkeypatch.setattr(frame_clock, "refresh_rate", lambda hz=hz: hz)
        assert frame_clock.frame_interval() == ms
