import sys

import pytest

import asr_client


@pytest.mark.skipif(sys.platform != "win32", reason="Windows console handling")
def test_windowless_python_only_without_console():
    assert asr_client.windowless_python(has_console=True) is None
    exe = asr_client.windowless_python(has_console=False)
    assert exe is None or exe.lower().endswith("pythonw.exe")


def test_frozen_build_keeps_its_executable(monkeypatch):
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert asr_client.windowless_python(has_console=False) is None
