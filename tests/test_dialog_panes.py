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


def test_download_log_keeps_only_worker_lines_and_shows_size(monkeypatch, tmp_path):
    import logging
    import threading
    import time

    import dialogs
    from PySide6.QtCore import QElapsedTimer

    other = logging.getLogger("LiveTranslate.Other")
    worker = logging.getLogger("LiveTranslate.Worker")
    gate = threading.Event()

    def fake_download(engine, model_size=None, hub="ms", proxy="system", cancel=None):
        worker.info("worker line")
        (tmp_path / "blob").write_bytes(b"x" * 600_000)
        gate.wait(5)

    monkeypatch.setattr(logging.getLogger("LiveTranslate"), "level", logging.INFO)
    monkeypatch.setattr(dialogs, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(dialogs, "download_asr", fake_download)
    dlg = ModelDownloadDialog([{"name": "demo", "type": "whisper-tiny", "estimated_bytes": 1_000_000}])
    timer = QElapsedTimer()
    timer.start()
    while timer.elapsed() < 1500 and dlg._detail.text() != "1 / 1 MB":
        other.info("translation line")
        app.processEvents()
        time.sleep(0.02)
    texts = " ".join(str(e) for e in dlg._log_view._entries)
    assert "worker line" in texts
    assert "translation line" not in texts
    assert dlg._size_bar.isVisibleTo(dlg) and dlg._size_bar.value() == 600
    assert not dlg._log_view.isVisibleTo(dlg)
    gate.set()
    dlg._download_thread.join(2)
    dlg.deleteLater()


def test_fluent_dialog_fits_content_below_title_bar():
    from PySide6.QtCore import QTimer
    from qfluentwidgets import BodyLabel, PrimaryPushButton

    import ui_kit

    dlg = ui_kit.FluentDialog(None, "Demo")
    dlg.body.addWidget(BodyLabel("hello"))
    ok = PrimaryPushButton("OK")
    ok.clicked.connect(dlg.accept)
    dlg.add_buttons(ok)
    dlg.adjustSize()
    assert dlg.titleBar.titleLabel.text() == "Demo"
    assert not dlg.titleBar.minBtn.isVisibleTo(dlg) and not dlg.titleBar.maxBtn.isVisibleTo(dlg)
    assert dlg.size().toTuple() != (500, 500)
    assert dlg.footer.geometry().top() > dlg.titleBar.height()
    QTimer.singleShot(0, ok.click)
    assert dlg.exec() == 1


def test_message_replaces_native_box(monkeypatch):
    import ui_kit

    seen = []
    monkeypatch.setattr(ui_kit.FluentDialog, "exec", lambda self: seen.append(self.windowTitle()) or 1)
    ui_kit.message(None, "Error", "boom", "OK")
    assert seen == ["Error"]


def test_log_toggle_grows_by_log_height_once():
    down = ModelDownloadDialog([{"name": "demo", "type": "x"}])
    down._kick.stop()
    down.show()
    for _ in range(10):
        app.processEvents()
    before = down.height()
    down._show_log(True)
    for _ in range(10):
        app.processEvents()
    assert down.height() == before + down._log_view.height() + 8
    down._show_log(False)
    for _ in range(10):
        app.processEvents()
    assert down.height() == before
    down.close()
    down.deleteLater()


def test_whats_new_does_not_block_an_outer_nested_loop(monkeypatch):
    import time

    import changelog
    import dialogs
    from PySide6.QtCore import QEventLoop, QTimer

    monkeypatch.setattr(changelog, "load", lambda lang: [("2026-12-08", ["New: detail"])])
    shown = []
    loop = QEventLoop()
    QTimer.singleShot(10, lambda: shown.append(dialogs.show_whats_new("1.0.0")))
    QTimer.singleShot(200, loop.quit)
    guard = QTimer()
    guard.setSingleShot(True)
    guard.timeout.connect(lambda: [w.close() for w in app.topLevelWidgets() if isinstance(w, dialogs.ChangelogDialog)])
    guard.start(3000)
    started = time.perf_counter()
    loop.exec()
    assert time.perf_counter() - started < 1.5
    assert shown and shown[0].isVisible() and not shown[0].isModal()
    shown[0].close()
