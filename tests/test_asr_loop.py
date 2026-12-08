import queue

import main


def test_asr_loop_survives_a_failing_segment():
    app = main.LiveTranslateApp.__new__(main.LiveTranslateApp)
    app._running = True
    app._asr_queue = queue.Queue()
    app._interim_active = True
    handled, resets = [], []

    def process(segment):
        if segment == "bad":
            raise FileNotFoundError("rules")
        handled.append(segment)

    app._process_interim_final = process
    app._reset_interim_state = lambda: resets.append(True)
    for item in (("vad_flush", "bad"), ("vad_flush", "ok"), None):
        app._asr_queue.put(item)
    app._asr_loop()
    assert handled == ["ok"]
    assert len(resets) == 2
