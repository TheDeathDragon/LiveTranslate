import logging
import threading
import time

import pytest

import download_worker
from local_mt import DownloadCancelled


def test_child_error_is_raised_with_its_message():
    with pytest.raises(RuntimeError, match="Invalid local faster-whisper model"):
        download_worker.run("whisper", "nope", "hf", "system", threading.Event())


def test_cancel_terminates_the_child_quickly():
    cancel = threading.Event()
    cancel.set()
    start = time.monotonic()
    with pytest.raises(DownloadCancelled):
        download_worker.run("whisper", "nope", "hf", "system", cancel)
    assert time.monotonic() - start < 10


def test_pipe_stream_turns_progress_bars_into_lines():
    sent = []

    class Conn:
        def send(self, msg):
            sent.append(msg)

    stream = download_worker._PipeStream(Conn())
    stream.write("Fetching 6 files:  17%|\x1b[32m#\x1b[0m| 1/6\rFetching 6 files: 33%")
    stream.write("|##| 2/6\n")
    assert [m[3] for m in sent] == ["Fetching 6 files:  17%|#| 1/6", "Fetching 6 files: 33%|##| 2/6"]
    assert all(m[1] == logging.INFO for m in sent)
