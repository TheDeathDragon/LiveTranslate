import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import control_panel
import main
import updater


def _panel(monkeypatch):
    QApplication.instance() or QApplication([])
    saves = []
    monkeypatch.setattr(control_panel, "_save_settings", lambda data: saves.append(dict(data)))
    monkeypatch.setattr(control_panel, "_load_saved_settings", lambda: None)
    base = {"asr_engine": "sherpa", "hub": "ms", "asr_device": "cpu",
            "models": [{"name": "m", "api_base": "http://127.0.0.1:9/v1", "api_key": "k", "model": "m"}],
            "active_model": 0}
    return control_panel.ControlPanel(main.load_config(), saved_settings=base), saves


def test_downloaded_update_applies_only_after_quit(monkeypatch):
    panel, _ = _panel(monkeypatch)
    applied, requested = [], []
    monkeypatch.setattr(updater, "apply_update", lambda info: applied.append(info))
    panel.quit_requested.connect(requested.append)
    try:
        info = updater.UpdateInfo("9.9.9", "stable", raw=object())
        panel._on_update_downloaded(info)
        assert applied == []
        assert len(requested) == 1
        requested[0]()
        assert applied == [info]
    finally:
        panel.deleteLater()


def test_failed_handover_reports_instead_of_raising(monkeypatch):
    panel, _ = _panel(monkeypatch)
    shown, requested = [], []

    def fail(info):
        raise OSError("locked")

    monkeypatch.setattr(updater, "apply_update", fail)
    monkeypatch.setattr(control_panel, "message", lambda parent, title, text: shown.append(text))
    panel.quit_requested.connect(requested.append)
    try:
        panel._on_update_downloaded(updater.UpdateInfo("9.9.9", "stable", raw=object()))
        requested[0]()
        assert shown and "locked" in shown[0]
    finally:
        panel.deleteLater()


class _Yes:
    def __init__(self, *args, **kwargs):
        self.yesButton = type("B", (), {"setText": lambda self, text: None})()

    def exec(self):
        return True


def test_delete_all_waits_for_shutdown(monkeypatch):
    panel, _ = _panel(monkeypatch)
    deleted, requested = [], []
    monkeypatch.setattr(control_panel, "MessageBox", _Yes)
    monkeypatch.setattr(control_panel, "delete_storage_entry", lambda e: deleted.append(e["path"]))
    panel.quit_requested.connect(requested.append)
    try:
        panel._cache_entries = [{"path": "a", "size": 1}, {"path": "b", "size": 2}]
        panel._delete_all_and_exit()
        assert deleted == []
        assert len(requested) == 1
        requested[0]()
        assert deleted == ["a", "b"]
    finally:
        panel.deleteLater()


def test_uninstall_starts_after_shutdown(monkeypatch, tmp_path):
    import subprocess

    panel, _ = _panel(monkeypatch)
    started, requested = [], []
    exe = tmp_path / "Update.exe"
    monkeypatch.setattr(control_panel, "MessageBox", _Yes)
    monkeypatch.setattr(control_panel, "uninstaller", lambda: exe)
    monkeypatch.setattr(subprocess, "Popen", lambda argv, **kw: started.append(argv))
    panel.quit_requested.connect(requested.append)
    try:
        panel._uninstall()
        assert started == []
        requested[0]()
        assert started == [[str(exe), "uninstall"]]
    finally:
        panel.deleteLater()


def test_flush_pending_saves_debounced_edits_without_applying(monkeypatch):
    panel, saves = _panel(monkeypatch)
    applied = []
    panel.settings_changed.connect(applied.append)
    panel.model_changed.connect(applied.append)
    try:
        panel.flush_pending()
        assert saves == []
        panel._prompt_edit.setPlainText("Translate tersely into {target_language}.")
        panel._timeout_spin.setValue(panel._timeout_spin.value() + 1)
        assert panel._prompt_debounce.isActive()
        assert panel._save_timer.isActive()
        panel.flush_pending()
        assert not panel._prompt_debounce.isActive()
        assert not panel._save_timer.isActive()
        assert saves and saves[-1]["system_prompt"].startswith("Translate tersely")
        assert saves[-1]["timeout"] == panel._timeout_spin.value()
        assert applied == []
    finally:
        panel.deleteLater()


def test_overlay_flush_pending_emits_pending_position():
    from subtitle_overlay import SubtitleOverlay

    QApplication.instance() or QApplication([])
    ov = SubtitleOverlay()
    seen = []
    ov.position_changed.connect(lambda: seen.append(True))
    try:
        ov.flush_pending()
        assert seen == []
        ov._pos_save_timer.start()
        ov.flush_pending()
        assert seen == [True]
        assert not ov._pos_save_timer.isActive()
    finally:
        ov.deleteLater()
