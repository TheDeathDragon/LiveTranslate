import threading

import audio_capture


def test_default_device_change_requests_restart(monkeypatch):
    monkeypatch.setattr(audio_capture, "DEVICE_CHECK_INTERVAL", 0.01)
    cap = audio_capture.AudioCapture.__new__(audio_capture.AudioCapture)
    cap._pa = None
    cap._device_name = None
    cap._current_device_name = "Speakers (Old) [Loopback]"
    cap._restart_event = threading.Event()
    cap._watch_stop = threading.Event()
    monkeypatch.setattr(audio_capture.AudioCapture, "_query_current_default", staticmethod(lambda: "Headphones (New)"))
    t = threading.Thread(target=cap._watch_default_device, daemon=True)
    t.start()
    assert cap._restart_event.wait(1.0)
    cap._watch_stop.set()
    t.join(1.0)
    assert not t.is_alive()


def test_configured_device_is_not_polled(monkeypatch):
    monkeypatch.setattr(audio_capture, "DEVICE_CHECK_INTERVAL", 0.01)
    cap = audio_capture.AudioCapture.__new__(audio_capture.AudioCapture)
    cap._pa = None
    cap._device_name = "Speakers (Old)"
    cap._current_device_name = "Speakers (Old) [Loopback]"
    cap._restart_event = threading.Event()
    cap._watch_stop = threading.Event()
    calls = []
    monkeypatch.setattr(audio_capture.AudioCapture, "_query_current_default", staticmethod(lambda: calls.append(1)))
    t = threading.Thread(target=cap._watch_default_device, daemon=True)
    t.start()
    assert not cap._restart_event.wait(0.1)
    cap._watch_stop.set()
    t.join(1.0)
    assert not calls
