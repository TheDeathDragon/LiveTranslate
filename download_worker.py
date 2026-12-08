"""Model downloads in a child process, so cancel and quit can stop them mid-file.

Hub clients (huggingface_hub with hf_xet, ModelScope) cannot be interrupted from
another thread; terminating the process can. Partial files are resumed next time.
"""

import logging
import multiprocessing as mp
import re
import sys
import threading

log = logging.getLogger("LiveTranslate.Download")

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class _PipeHandler(logging.Handler):
    def __init__(self, conn):
        super().__init__()
        self._conn = conn

    def emit(self, record):
        try:
            self._conn.send(("log", record.levelno, record.name, record.getMessage()))
        except Exception:
            pass


class _PipeStream:
    """stdout/stderr of the child (progress bars) as log lines."""

    def __init__(self, conn):
        self._conn = conn
        self._buf = ""

    def write(self, text):
        self._buf += _ANSI_RE.sub("", text)
        *lines, self._buf = re.split(r"[\r\n]", self._buf)
        for line in lines:
            if line.strip():
                try:
                    self._conn.send(("log", logging.INFO, log.name, line.strip()))
                except Exception:
                    pass
        return len(text)

    def flush(self):
        pass

    def isatty(self):
        return False


def child_main(conn, engine, model_size, hub, proxy):
    sys.stdout = sys.stderr = _PipeStream(conn)
    root = logging.getLogger()
    root.setLevel(logging.WARNING)
    root.addHandler(_PipeHandler(conn))
    logging.getLogger("LiveTranslate").setLevel(logging.INFO)
    try:
        import model_manager

        model_manager.apply_cache_env()
        model_manager._download_asr(engine, model_size, hub, proxy)
        conn.send(("done", ""))
    except BaseException as exc:
        conn.send(("error", str(exc) or type(exc).__name__))


def _start(process) -> None:
    # Spawn re-imports __main__ in the child; use this module so it skips main.py (Qt, torch).
    main_module = sys.modules.get("__main__")
    sys.modules["__main__"] = sys.modules[__name__]
    try:
        process.start()
    finally:
        if main_module is not None:
            sys.modules["__main__"] = main_module


def run(engine, model_size, hub, proxy, cancel: threading.Event) -> None:
    from asr_client import windowless_python
    from local_mt import DownloadCancelled, _kill_with_parent

    ctx = mp.get_context("spawn")
    recv, send = ctx.Pipe(duplex=False)
    process = ctx.Process(
        target=child_main, args=(send, engine, model_size, hub, proxy), name=f"Download-{engine}", daemon=True
    )
    executable = windowless_python()
    if executable:
        ctx.set_executable(executable)
    _start(process)
    send.close()
    _kill_with_parent(process)
    result = None
    try:
        while result is None:
            if cancel.is_set():
                raise DownloadCancelled("download cancelled")
            if not recv.poll(0.2):
                if not process.is_alive() and not recv.poll(0):
                    break
                continue
            try:
                msg = recv.recv()
            except EOFError:
                break
            if msg[0] == "log":
                logging.getLogger(msg[2]).log(msg[1], msg[3])
            else:
                result = msg
    finally:
        if process.is_alive():
            process.terminate()
        process.join(5)
        recv.close()
    if result is None:
        raise RuntimeError(f"download process exited with code {process.exitcode}")
    if result[0] == "error":
        raise RuntimeError(result[1])
