import threading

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


def test_stale_local_start_is_dropped():
    gate = threading.Event()
    app = _app(_Server(gate))
    app._on_model_changed({"name": "l", "model": "hy", "api_base": "", "local": "hy"})
    app._on_model_changed({"name": "c", "model": "m", "api_base": "x"})
    gate.set()
    _join()
    assert [m["api_base"] for m in app.applied] == ["x"]
    assert app._local_server.stopped == 2
