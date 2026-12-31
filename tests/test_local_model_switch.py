import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import control_panel
import main


class _Server:
    def __init__(self, gate=None):
        self.started = []
        self.stopped = 0
        self.gate = gate
        self.base_url = "http://127.0.0.1:1/v1"

    def start(self, model_id):
        if self.gate:
            self.gate.wait(5)
        self.started.append(model_id)

    def stop(self):
        self.stopped += 1


def _app(server):
    app = main.LiveTranslateApp.__new__(main.LiveTranslateApp)
    app._local_server = server
    app._model_lock = threading.Lock()
    app._translator = None
    app._model_gen = 0
    app._active_local = None
    app._overlay = None
    app.applied = []
    app._apply_model = app.applied.append
    return app


def _join():
    for th in threading.enumerate():
        if th is not threading.current_thread() and th.daemon and th.name.startswith("Thread-"):
            th.join(5)


def test_cloud_model_stops_local_server():
    app = _app(_Server())
    app._on_model_changed({"name": "c", "model": "m", "api_base": "x"})
    assert app._local_server.stopped == 1
    assert app.applied[0]["api_base"] == "x"


def test_local_model_starts_server_and_uses_its_url():
    app = _app(_Server())
    app._on_model_changed({"name": "l", "model": "hy", "api_base": "", "local": "hy"})
    _join()
    assert app._local_server.started == ["hy"]
    assert app.applied[0]["api_base"] == "http://127.0.0.1:1/v1"


def test_local_model_forwards_local_args():
    seen = []

    class _ArgsServer(_Server):
        def start(self, model_id, **kwargs):
            seen.append((model_id, kwargs))

    app = _app(_ArgsServer())
    app._on_model_changed(
        {"name": "l", "model": "hy", "api_base": "", "local": "hy", "local_args": "-ngl 10 -c 4096"}
    )
    _join()
    assert seen == [("hy", {"extra_args": "-ngl 10 -c 4096"})]


def test_stale_local_start_is_dropped():
    gate = threading.Event()
    app = _app(_Server(gate))
    app._on_model_changed({"name": "l", "model": "hy", "api_base": "", "local": "hy"})
    app._on_model_changed({"name": "c", "model": "m", "api_base": "x"})
    gate.set()
    _join()
    assert [m["api_base"] for m in app.applied] == ["x"]
    assert app._local_server.stopped == 2


@pytest.fixture
def pipeline(monkeypatch):
    for name in ("AudioCapture", "VADProcessor", "TranscriptWriter", "ThreadPoolExecutor", "Translator"):
        monkeypatch.setattr(main, name, MagicMock())
    app = main.LiveTranslateApp(main.load_config())
    app._target_language = "zh"
    app._overlay = MagicMock()
    app._subwin = MagicMock()
    app._subwin.get_target_languages.return_value = {"zh", "ja"}
    return app


def test_no_implicit_provider_without_saved_models(monkeypatch):
    panel = SimpleNamespace(_config=main.load_config())
    monkeypatch.setattr(control_panel, "_load_saved_settings", lambda: {})
    settings = control_panel.ControlPanel._init_settings(panel, {})
    assert not settings["models"]


@pytest.mark.parametrize("stable", [False, True])
def test_asr_before_model_selection_keeps_original(pipeline, stable):
    pipeline._stable_subtitles = stable
    pipeline._emit_message("Early caption", "en", 10)
    pipeline._emit_message("同语种", "zh", 10)
    pipeline._tl_executor.submit.assert_not_called()
    pipeline._overlay.update_translation.assert_any_call(1, "", 0)
    pipeline._subwin.upsert_original.assert_any_call(1, "Early caption")
    pipeline._transcript.finalize_no_translation.assert_any_call(1)
    main.Translator.assert_not_called()


@pytest.mark.parametrize("fail", [False, True])
def test_local_start_drops_previous_provider_immediately(pipeline, fail):
    gate = threading.Event()
    server = pipeline._local_server = _Server(gate)
    if fail:
        server.start = MagicMock(side_effect=RuntimeError("unavailable"))
    previous = pipeline._translator = MagicMock()
    pipeline._on_model_changed({"name": "local", "model": "hy", "local": "hy"})
    try:
        pipeline._emit_message("Loading", "en", 10)
        pipeline._tl_executor.submit.assert_not_called()
        previous.close.assert_called_once()
    finally:
        gate.set()
        _join()
    pipeline._emit_message("Next", "en", 10)
    if fail:
        pipeline._tl_executor.submit.assert_not_called()
        main.Translator.from_model.assert_not_called()
    else:
        assert main.Translator.from_model.call_args.args[0]["api_base"] == server.base_url
        pipeline._tl_executor.submit.assert_called_once()


@pytest.mark.parametrize("language", ["en", "zh"])
def test_queued_captions_never_switch_providers(pipeline, language):
    pipeline._translator = MagicMock()
    pipeline._emit_message("Test", language, 10)
    fn, *args = pipeline._tl_executor.submit.call_args.args
    new = pipeline._translator = MagicMock()
    pipeline._tl_executor.submit.reset_mock()
    pipeline._tl_executor.submit.side_effect = AssertionError
    fn(*args)
    new.translate_iter.assert_not_called()
    new.with_target_language.assert_not_called()
    pipeline._tl_executor.submit.assert_not_called()
