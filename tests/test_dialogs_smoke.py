import logging
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QDialog

_APP = QApplication.instance() or QApplication([])

import dialogs
from dialogs import ModelDownloadDialog, ModelEditDialog, SetupWizardDialog, _ModelLoadDialog
from log_window import LogView, LogWindow


def _stop_downloads(monkeypatch):
    monkeypatch.setattr(dialogs, "download_silero", lambda **_k: None)
    monkeypatch.setattr(dialogs, "download_asr", lambda *_a, **_k: None)


def test_dialogs_construct(monkeypatch):
    _stop_downloads(monkeypatch)

    edit = ModelEditDialog()
    assert edit.windowTitle()
    edit.close()

    wizard = SetupWizardDialog()
    wizard._auto_timer.stop()
    assert wizard._download_btn.isEnabled()
    assert wizard._cancel_btn.isEnabled()
    assert not wizard._proxy_fold.body.isVisibleTo(wizard)
    wizard._proxy_fold.set_open(True)
    assert wizard._proxy_fold.body.isVisibleTo(wizard)
    wizard.reject()

    choice = dialogs.TranslationSetupDialog()
    choice._pick("local")
    assert choice.choice == "local"

    download = ModelDownloadDialog(
        [{"name": "Silero", "type": "silero-vad"}], hub="ms", proxy="none"
    )
    download._kick.stop()
    assert download._status.text()
    assert download._cancel_btn.isEnabled()
    download.reject()

    loading = _ModelLoadDialog("Loading demo")
    loading.show()
    _APP.processEvents()
    assert "Loading demo" in loading._status.text()
    assert loading._bar.isVisible()
    loading.reject()


def test_model_edit_round_trip():
    source = {
        "name": "demo",
        "api_base": "http://127.0.0.1:1234/v1",
        "api_key": "sk-test",
        "model": "demo-model",
        "proxy": "http://127.0.0.1:7890",
        "no_system_role": True,
        "thinking_style": "qwen",
        "streaming": False,
        "json_response": True,
        "context_turns": 3,
        "input_price": 1.25,
        "output_price": 2.5,
        "overrides": {
            "temperature": 0.2,
            "top_p": 0.95,
            "max_tokens": 512,
            "frequency_penalty": 0.1,
            "presence_penalty": -0.1,
            "seed": 7,
        },
        "extra_body": {"thinking": {"type": "disabled"}, "note": "中文"},
    }
    dialog = ModelEditDialog(None, source)
    assert dialog._fold._open is False
    assert dialog.get_data() == source
    dialog.close()

    base = {
        "name": "n",
        "api_base": "http://x/v1",
        "api_key": "k",
        "model": "m",
        "proxy": "none",
    }
    assert ModelEditDialog(None, base).get_data() == base
    system = {**base, "proxy": "system"}
    assert ModelEditDialog(None, system).get_data() == system

    legacy = ModelEditDialog(None, {**base, "no_think": False}).get_data()
    assert legacy["thinking_style"] == "off"
    assert "no_think" not in legacy


def test_model_edit_extra_body_error_is_inline():
    dialog = ModelEditDialog(None, {"name": "n", "api_base": "b", "api_key": "k", "model": "m"})
    dialog.show()
    _APP.processEvents()
    dialog._adv_extra_body.setPlainText("[]")
    dialog._on_accept()
    _APP.processEvents()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert dialog._extra_error.isVisible()
    assert dialog._fold._open is True

    dialog._adv_extra_body.setPlainText('{"ok": true}')
    dialog._on_accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.get_data()["extra_body"] == {"ok": True}
    dialog.close()


def test_model_edit_local_args_validation_and_visibility():
    cloud = ModelEditDialog(None, {"name": "c", "api_base": "b", "api_key": "k", "model": "m"})
    assert cloud._adv_local_args is None
    cloud.close()

    local = ModelEditDialog(
        None,
        {"name": "Local Hy", "api_base": "", "api_key": "local", "model": "hy-mt3-7b", "local": "hy-mt3-7b"},
    )
    assert local._adv_local_args is not None
    local.show()
    _APP.processEvents()

    local._adv_local_args.setText("--port 8080")
    local._on_accept()
    _APP.processEvents()
    assert local.result() != QDialog.DialogCode.Accepted
    assert local._local_args_error.isVisible()
    assert local._fold._open is True

    local._adv_local_args.setText('-ngl "unclosed')
    local._on_accept()
    _APP.processEvents()
    assert local.result() != QDialog.DialogCode.Accepted
    assert local._local_args_error.isVisible()

    local._adv_local_args.setText("-ngl 10 -c 4096")
    local._on_accept()
    assert local.result() == QDialog.DialogCode.Accepted
    assert local.get_data()["local_args"] == "-ngl 10 -c 4096"
    local.close()


def test_logview_append_and_filter():
    view = LogView()
    view.append("keep info", logging.INFO)
    view.append("hide debug", logging.DEBUG)
    view.append("ASR [ja] hello", logging.INFO)
    view.append("bad error", logging.ERROR)

    text = view.visible_text()
    assert "keep info" in text
    assert "hide debug" not in text
    assert "ASR [ja] hello" in text

    view.set_min_level(logging.ERROR)
    assert view.visible_text().strip() == "bad error"

    view.set_query("nomatch")
    assert view.visible_text().strip() == ""
    view.set_query("bad")
    assert "bad error" in view.visible_text()

    view.set_min_level(0)
    view.set_query("debug")
    assert "hide debug" in view.visible_text()

    view.clear()
    assert view.visible_text().strip() == ""
    view.close()


def test_log_window_handler():
    window = LogWindow()
    window.log_signal.emit("ping", logging.WARNING)
    assert "ping" in window._view.visible_text()
    handler = window.get_handler()
    assert handler.level == logging.DEBUG
    window.close()
