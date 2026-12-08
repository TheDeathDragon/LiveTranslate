import vad_processor
from vad_processor import VADProcessor


def _failing_vad(monkeypatch):
    calls = []

    def fail(self):
        calls.append(1)
        self.mode = "energy"

    monkeypatch.setattr(VADProcessor, "_init_silero", fail)
    return VADProcessor(), calls


def test_failed_silero_is_not_retried_on_every_save(monkeypatch):
    vad, calls = _failing_vad(monkeypatch)
    assert calls == [1] and vad.mode == "energy"
    for _ in range(3):
        vad.update_settings({"vad_mode": "silero", "vad_threshold": 0.4})
    assert calls == [1]
    assert vad.mode == "energy"
    assert vad.threshold == 0.4


def test_silero_is_retried_when_requested_mode_changes(monkeypatch):
    vad, calls = _failing_vad(monkeypatch)
    vad.update_settings({"vad_mode": "disabled"})
    assert vad.mode == "disabled"
    vad.update_settings({"vad_mode": "silero"})
    assert calls == [1, 1]


def test_energy_fallback_when_no_backend_loads(monkeypatch):
    monkeypatch.setattr(vad_processor.OnnxSilero, "__init__", _raise)
    monkeypatch.setattr(VADProcessor, "_load_torch_silero", _raise)
    vad = VADProcessor()
    assert vad.mode == "energy"
    assert vad._silero_backend is None


def _raise(*_args, **_kwargs):
    raise RuntimeError("unavailable")
