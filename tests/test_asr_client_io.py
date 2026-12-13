import multiprocessing as mp
import threading

from asr_client import ASRClient, ASRWorkerExited


class _FakeProcess:
    pid = 4242

    def __init__(self):
        self.exitcode = None
        self.exited = threading.Event()

    def is_alive(self):
        return self.exitcode is None

    def join(self, timeout=None):
        self.exited.wait(timeout)

    def terminate(self):
        self.exitcode = -15
        self.exited.set()

    def exit(self, code=0):
        self.exitcode = code
        self.exited.set()


def _client(shutdown_timeout=5.0):
    parent, child = mp.Pipe(duplex=True)
    client = ASRClient({"engine_type": "fake"}, request_timeout=10.0, shutdown_timeout=shutdown_timeout)
    process = _FakeProcess()
    client._conn = parent
    client._process = process
    client._status = "ready"
    return client, child, process


def _run(fn, out):
    def target():
        try:
            out.append(fn())
        except BaseException as exc:
            out.append(exc)

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread


def test_shutdown_does_not_wait_for_or_steal_inflight_reply():
    client, child, process = _client()
    result = []
    requester = _run(lambda: client.transcribe([0.0]), result)
    msg = child.recv()
    assert msg["type"] == "transcribe"

    stopper = _run(client.shutdown, [])
    assert child.poll(2.0), "shutdown blocked behind the in-flight transcribe"
    assert child.recv()["type"] == "shutdown"

    child.send({"id": msg["id"], "ok": True, "type": "result", "payload": {"text": "hi"}})
    child.send({"id": "x", "ok": True, "type": "shutdown"})
    process.exit(0)
    requester.join(5)
    stopper.join(5)
    assert result == [{"text": "hi"}]
    assert client._conn is None and client.status == "stopped"


def test_reply_sent_right_before_exit_is_still_read():
    client, child, process = _client()
    result = []
    requester = _run(lambda: client.transcribe([0.0]), result)
    msg = child.recv()
    child.send({"id": msg["id"], "ok": True, "type": "result", "payload": {"text": "last"}})
    process.exit(0)
    requester.join(5)
    assert result == [{"text": "last"}]


def test_pipe_close_waits_for_the_active_reader():
    client, child, process = _client()
    client._io_busy = True
    client.terminate()
    assert client._conn is not None
    client._end_io()
    assert client._conn is None and client._process is None


def test_inflight_request_ends_when_worker_is_killed_during_shutdown():
    client, child, process = _client(shutdown_timeout=0.2)
    result = []
    requester = _run(lambda: client.transcribe([0.0]), result)
    child.recv()
    client.shutdown()
    requester.join(5)
    assert not requester.is_alive()
    assert isinstance(result[0], ASRWorkerExited)
    assert process.exitcode == -15
    assert client._conn is None and client.status == "stopped"


def test_worker_pipe_closing_mid_request_raises_worker_exited():
    client, child, process = _client()
    result = []
    requester = _run(lambda: client.transcribe([0.0]), result)
    child.recv()
    child.close()
    requester.join(5)
    assert isinstance(result[0], ASRWorkerExited)
