import os
import queue
import threading
from unittest.mock import MagicMock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

main = pytest.importorskip("main")


def _asr_app(client):
    app = main.LiveTranslateApp.__new__(main.LiveTranslateApp)
    app._asr_lock = threading.Lock()
    app._asr_ready = True
    app._asr = client
    app._asr_type = "sherpa"
    app._funasr_model_key = None
    app._asr_error_count = 2
    app._asr_restart_count = 1
    app._apply_pending_asr_settings = lambda *a: None
    app._log_mem_after_asr = lambda *a: None
    app._recover_asr_worker = MagicMock()
    return app


class _Client:
    def __init__(self, on_transcribe):
        self._on_transcribe = on_transcribe

    def transcribe(self, audio, **kwargs):
        return self._on_transcribe()


def test_result_of_current_worker_is_used():
    app = _asr_app(None)
    app._asr = _Client(lambda: {"text": "hi"})
    result, asr_ms = app._run_asr(main.np.zeros(1600, dtype=main.np.float32), "segment")
    assert result == {"text": "hi"} and asr_ms > 0
    assert app._asr_error_count == 0


def test_result_of_replaced_worker_is_dropped():
    app = _asr_app(None)

    def transcribe():
        app._asr = object()
        return {"text": "stale"}

    app._asr = _Client(transcribe)
    assert app._run_asr(main.np.zeros(1600, dtype=main.np.float32), "segment") == (None, 0.0)
    assert app._asr_error_count == 2


def test_exit_of_replaced_worker_is_dropped_without_recovery():
    app = _asr_app(None)

    def transcribe():
        app._asr = None
        raise main.ASRWorkerExited("stopped")

    app._asr = _Client(transcribe)
    assert app._run_asr(main.np.zeros(1600, dtype=main.np.float32), "segment") == (None, 0.0)
    app._recover_asr_worker.assert_not_called()


def test_exit_of_current_worker_still_recovers():
    app = _asr_app(None)

    def transcribe():
        raise main.ASRWorkerExited("crashed")

    client = _Client(transcribe)
    app._asr = client
    with pytest.raises(main.ASRWorkerExited):
        app._run_asr(main.np.zeros(1600, dtype=main.np.float32), "segment")
    app._recover_asr_worker.assert_called_once_with(client, "crashed")


class _LockCheckingVAD:
    def __init__(self, lock):
        self._lock = lock
        self.calls = []

    def _record(self, name):
        self.calls.append((name, self._lock.locked()))

    def update_settings(self, settings):
        self._record("update_settings")

    def flush(self):
        self._record("flush")

    def _reset(self):
        self._record("_reset")


def test_settings_change_touches_vad_under_its_lock():
    app = main.LiveTranslateApp.__new__(main.LiveTranslateApp)
    app._vad_lock = threading.Lock()
    app._vad = _LockCheckingVAD(app._vad_lock)
    app._audio = MagicMock(_device_name="old")
    app._overlay = None
    app._on_settings_changed({"vad_threshold": 0.4, "audio_device": "new"})
    assert app._vad.calls == [("update_settings", True), ("flush", True), ("_reset", True)]


def test_stop_does_not_block_on_a_full_asr_queue():
    app = MagicMock()
    app._asr_queue = queue.Queue(maxsize=1)
    app._asr_queue.put(("vad_flush", None))
    app._mem_snapshot = lambda: {"rss": 0.0, "gpu_alloc": 0.0, "gpu_reserved": 0.0}
    app._mem_baseline_mb = 0.0
    app._mem_asr_call_count = 0
    app._asr_count = 0
    app._mem_periodic_timer = None
    done = threading.Event()

    def run():
        main.LiveTranslateApp.stop(app)
        done.set()

    threading.Thread(target=run, daemon=True).start()
    assert done.wait(5), "stop() blocked putting the sentinel on a full queue"
    app._shutdown_asr_worker.assert_called_once()


def test_memory_warning_is_delivered_on_the_gui_thread():
    from PySide6.QtCore import QCoreApplication, QEventLoop, QTimer

    app = QCoreApplication.instance() or QCoreApplication([])
    gui_thread = threading.get_ident()
    seen = []
    loop = QEventLoop()

    def on_warning(rss_mb):
        seen.append((rss_mb, threading.get_ident()))
        loop.quit()

    relay = main._MemoryWarningRelay(on_warning)
    worker = threading.Thread(target=relay.fired.emit, args=(4096.0,))
    worker.start()
    worker.join()
    QTimer.singleShot(3000, loop.quit)
    loop.exec()
    assert app is not None
    assert seen == [(4096.0, gui_thread)]
