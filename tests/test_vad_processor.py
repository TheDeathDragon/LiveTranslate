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


def _scripted_vad(monkeypatch, mode):
    import numpy as np

    monkeypatch.setattr(VADProcessor, "_init_silero", lambda self: None)
    vad = VADProcessor(min_speech_duration=1.0, max_speech_duration=6.0)
    vad.threshold = 0.5
    vad.update_settings({"max_speech_mode": mode, "max_speech_duration": 6.0, "min_speech_duration": 1.0})
    chunk = np.zeros(512, dtype=np.float32)

    def feed(confidences):
        for c in confidences:
            vad._get_confidence = lambda _chunk, c=c: c
            vad.process_chunk(chunk)

    return vad, feed


def _seconds(seconds, value):
    return [value] * round(seconds / 0.032)


def _max_seconds(vad):
    return vad.max_speech_samples / vad.sample_rate


def test_auto_max_follows_short_phrases(monkeypatch):
    vad, feed = _scripted_vad(monkeypatch, "auto")
    assert _max_seconds(vad) == vad_processor.AUTO_MAX_START
    for _ in range(12):
        feed(_seconds(2.0, 0.9) + _seconds(1.2, 0.05))
    assert 3.0 <= _max_seconds(vad) <= 4.0


def test_auto_max_settles_for_continuous_speech(monkeypatch):
    vad, feed = _scripted_vad(monkeypatch, "auto")
    feed((_seconds(0.9, 0.9) + _seconds(0.1, 0.3)) * 60)
    assert abs(_max_seconds(vad) - vad_processor.AUTO_MAX_CONTINUOUS) < 0.1


def test_fixed_max_ignores_speech_and_auto_survives_saves(monkeypatch):
    vad, feed = _scripted_vad(monkeypatch, "fixed")
    for _ in range(12):
        feed(_seconds(2.0, 0.9) + _seconds(1.2, 0.05))
    assert _max_seconds(vad) == 6.0
    vad.update_settings({"max_speech_mode": "auto"})
    learned = _max_seconds(vad)
    assert 3.0 <= learned <= 4.0
    vad.update_settings({"max_speech_mode": "auto", "max_speech_duration": 6.0})
    assert _max_seconds(vad) == learned
    vad.update_settings({"max_speech_mode": "fixed"})
    assert _max_seconds(vad) == 6.0
