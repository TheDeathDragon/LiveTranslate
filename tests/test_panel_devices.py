import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

import audio_capture
import control_panel
import main


def _panel(monkeypatch, saved, outs, ins):
    QApplication.instance() or QApplication([])
    calls = []
    monkeypatch.setattr(control_panel, "_save_settings", lambda _data: None)
    monkeypatch.setattr(control_panel, "_load_saved_settings", lambda: None)
    monkeypatch.setattr(audio_capture, "list_output_devices", lambda: calls.append("out") or list(outs))
    monkeypatch.setattr(audio_capture, "list_input_devices", lambda: calls.append("in") or list(ins))
    base = {"asr_engine": "sherpa", "hub": "ms", "asr_device": "cpu",
            "models": [{"name": "m", "api_base": "http://127.0.0.1:9/v1", "api_key": "k", "model": "m"}],
            "active_model": 0}
    panel = control_panel.ControlPanel(main.load_config(), saved_settings={**base, **saved})
    return panel, calls


def test_devices_enumerate_only_when_recognition_page_opens(monkeypatch):
    panel, calls = _panel(monkeypatch, {"audio_device": "Speakers", "mic_device": "default"}, ["Speakers", "HDMI"], ["Mic"])
    try:
        assert calls == []
        assert panel._audio_device.currentData() == "Speakers"
        assert panel._mic_device.currentData() == "__default__"
        panel.switchTo(panel._asr_page)
        QApplication.processEvents()
        assert calls == ["out", "in"]
        assert panel._audio_device.findData("HDMI") >= 0
        assert panel._mic_device.findData("Mic") >= 0
        assert panel._audio_device.currentData() == "Speakers"
        panel._apply_settings()
        assert panel.get_settings()["audio_device"] == "Speakers"
    finally:
        panel.close()


def test_missing_saved_device_is_kept(monkeypatch):
    panel, _ = _panel(monkeypatch, {"audio_device": "USB DAC"}, ["Speakers"], [])
    try:
        panel._load_devices()
        assert panel._audio_device.currentData() == "USB DAC"
        assert panel._audio_device.findData("Speakers") >= 0
    finally:
        panel.close()


def test_accent_and_theme_switches_do_not_crash(monkeypatch):
    import theme

    panel, _ = _panel(monkeypatch, {}, [], [])
    try:
        panel.switchTo(panel._asr_page)
        QApplication.processEvents()
        style = QApplication.instance().style()
        for key in list(theme.ACCENTS)[:4]:
            panel._on_accent_changed(key)
            QApplication.processEvents()
        for mode in ("dark", "light", "system"):
            theme.apply_app_theme({**panel._current_settings, "theme_mode": mode})
            QApplication.processEvents()
        assert QApplication.instance().style() is style
    finally:
        panel.close()


def test_max_speech_defaults_to_auto_and_keeps_fixed(monkeypatch):
    for saved, expected in (({}, "auto"), ({"max_speech_mode": "fixed", "max_speech_duration": 3.0}, "fixed")):
        panel, _ = _panel(monkeypatch, saved, [], [])
        try:
            panel._apply_settings()
            assert panel.get_settings()["max_speech_mode"] == expected
            assert panel._max_speech.isEnabled() == (expected == "fixed")
        finally:
            panel.deleteLater()
            QApplication.processEvents()


def test_device_row_hidden_for_cpu_only_sherpa(monkeypatch):
    for gpu in (False, True):
        monkeypatch.setattr(control_panel.ControlPanel, "_sherpa_has_gpu", staticmethod(lambda gpu=gpu: gpu))
        panel, _ = _panel(monkeypatch, {}, [], [])
        try:
            assert panel._row_device.isHidden() == (not gpu)
        finally:
            panel.deleteLater()
            QApplication.processEvents()
    panel, _ = _panel(monkeypatch, {"asr_engine": "remote-whisper", "remote_asr_url": "http://127.0.0.1:9"}, [], [])
    try:
        assert panel._row_device.isHidden()
    finally:
        panel.deleteLater()
        QApplication.processEvents()
