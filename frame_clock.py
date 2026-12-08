"""Run Qt animations at the display refresh rate.

Qt's animation timer ticks every 16 ms, so every QPropertyAnimation (ours and
qfluentwidgets') runs at about 60 fps even on 144-240 Hz screens. PySide6 does
not bind the timer, but Qt6Core exports QUnifiedTimer::setTimingInterval; it
is private API, so a missing symbol leaves the default rate.
"""

import ctypes
import logging
import os
import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication

log = logging.getLogger("LiveTranslate.FrameClock")

_MIN_HZ = 60.0
_MAX_HZ = 360.0
_set_interval = None


def refresh_rate() -> float:
    rates = [s.refreshRate() for s in QGuiApplication.screens()]
    return min(max(max(rates, default=_MIN_HZ), _MIN_HZ), _MAX_HZ)


def frame_interval() -> int:
    return max(1, int(1000 / refresh_rate()))


def _bind():
    if sys.platform != "win32":
        return None
    import PySide6

    path = os.path.join(os.path.dirname(PySide6.__file__), "Qt6Core.dll")
    try:
        core = ctypes.WinDLL(path if os.path.isfile(path) else "Qt6Core.dll")
        instance = getattr(core, "?instance@QUnifiedTimer@@SAPEAV1@XZ")
        setter = getattr(core, "?setTimingInterval@QUnifiedTimer@@QEAAXH@Z")
    except (OSError, AttributeError):
        return None
    instance.restype = ctypes.c_void_p
    setter.argtypes = [ctypes.c_void_p, ctypes.c_int]
    setter.restype = None

    def apply(ms):
        timer = instance()
        if timer:
            setter(timer, ms)
        return bool(timer)

    return apply


def apply_rate() -> bool:
    """Set the GUI thread's animation timer to the current refresh rate."""
    global _set_interval
    if _set_interval is None:
        _set_interval = _bind() or False
    if not _set_interval:
        return False
    ms = frame_interval()
    ok = _set_interval(ms)
    if ok:
        log.info(f"Animation timer: {ms} ms ({refresh_rate():.0f} Hz)")
    return ok


def install() -> None:
    """Call once on the GUI thread after QApplication exists."""
    if not apply_rate():
        log.info("Animation timer: Qt default (16 ms)")
    app = QGuiApplication.instance()
    app.screenAdded.connect(lambda _s: apply_rate())
    app.screenRemoved.connect(lambda _s: apply_rate())
    _install_fluent_fps()


def _install_fluent_fps() -> None:
    """qfluentwidgets' wheel smoothing uses its own timer hard-coded to 60 fps."""
    from qfluentwidgets.common.smooth_scroll import SmoothScrollEngineBase

    if getattr(SmoothScrollEngineBase, "_frame_clock", False):
        return
    init = SmoothScrollEngineBase.__init__

    def __init__(self, *args, **kwargs):
        init(self, *args, **kwargs)
        self.fps = round(refresh_rate())
        self.smoothMoveTimer.setTimerType(Qt.TimerType.PreciseTimer)

    SmoothScrollEngineBase.__init__ = __init__
    SmoothScrollEngineBase._frame_clock = True
