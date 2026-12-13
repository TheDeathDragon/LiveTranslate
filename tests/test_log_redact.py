import io
import logging
import os
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from log_window import RedactFilter, redact


def test_redact_keys_bearer_and_userinfo():
    text = (
        "Error code: 401 - {'message': 'Incorrect API key provided: sk-proj-AbC123_xyz-987654'} "
        "Authorization: Bearer eyJhbGciOi.JIUzI1NiJ9-abc "
        "base=https://user:p4ss@proxy.example.com:8080/v1 "
        "home=C:\\Users\\alice\\models"
    )
    out = redact(text)
    assert "sk-proj-AbC123" not in out and "sk-***" in out
    assert "eyJhbGciOi" not in out and "Bearer ***" in out
    assert "user:p4ss" not in out and "https://***@proxy.example.com:8080/v1" in out
    assert "C:\\Users\\alice\\models" in out


def test_redact_leaves_plain_text():
    text = "Translate: sk-short https://api.deepseek.com/v1 task-runner"
    assert redact(text) == text


def test_filter_masks_args_and_traceback():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    handler.addFilter(RedactFilter())
    logger = logging.getLogger("test_log_redact")
    logger.propagate = False
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    try:
        logger.info("api_base=%s", "http://admin:secret@10.0.0.2/v1")
        try:
            raise RuntimeError("bad key sk-abcdefghijklmnop")
        except RuntimeError as e:
            logger.error(f"Translate error: {e}", exc_info=True)
    finally:
        logger.removeHandler(handler)
    out = stream.getvalue()
    assert "admin:secret" not in out
    assert "http://***@10.0.0.2/v1" in out
    assert "sk-abcdefghijklmnop" not in out
    assert "Traceback" in out and "RuntimeError: bad key sk-***" in out


def test_benchmark_failure_uses_safe_error(monkeypatch):
    import benchmark

    class _Boom:
        @staticmethod
        def from_model(*a, **k):
            raise RuntimeError("401 key sk-abcdefghijklmnop rejected")

    monkeypatch.setattr(benchmark, "Translator", _Boom)
    lines = []
    done = threading.Event()

    def _collect(text):
        lines.append(text)
        if text == "__DONE__":
            done.set()

    model = {"name": "m", "model": "x-model", "api_base": "https://u:p@api.example.com/v1"}
    benchmark.run_benchmark([model], "en", "zh", 5, "", _collect)
    assert done.wait(5)
    out = "\n".join(lines)
    assert "sk-abcdefghijklmnop" not in out and "u:p@" not in out
    assert "[error: RuntimeError model=x-model host=api.example.com]" in out
