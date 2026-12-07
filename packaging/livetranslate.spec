# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller onedir build for Velopack. Models and user data are not bundled."""

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

project = Path(SPECPATH).resolve().parent
sys.path.insert(0, str(project))

datas = [
    (str(project / "config.yaml"), "."),
    (str(project / "i18n"), "i18n"),
]
for package in ("qfluentwidgets", "qframelesswindow", "silero_vad", "funasr_nano"):
    datas += collect_data_files(package)

binaries = []
for package in ("torch", "ctranslate2", "onnxruntime", "av", "soundfile"):
    binaries += collect_dynamic_libs(package)

hiddenimports = [
    "updater",
    "paths",
    "velopack",
    "truststore",
    "asr_worker",
    "asr_client",
    "asr_engine",
    "asr_funasr",
    "asr_sensevoice",
    "asr_funasr_nano",
    "asr_anime_whisper",
    "funasr_nano",
    "funasr_nano.model",
    "funasr_nano.ctc",
    "funasr_nano.tools",
    "funasr_nano.tools.utils",
    "yasbd",
    "yasbd.pysbd_adapter",
    "silero_vad",
    "qfluentwidgets._rc",
    "qfluentwidgets._rc.resource",
    "qframelesswindow",
    "ctranslate2",
    "tokenizers",
    "tiktoken_ext",
    "tiktoken_ext.openai_public",
    "pyaudiowpatch",
    "win32api",
    "win32con",
    "win32gui",
]
hiddenimports += collect_submodules("qfluentwidgets")
hiddenimports += collect_submodules("qframelesswindow")

excludes = [
    "PyQt6",
    "PyQt5",
    "PySide2",
    "pytest",
    "IPython",
    "notebook",
    "tkinter",
    "matplotlib",
    "tests",
]

a = Analysis(
    [str(project / "main.py")],
    pathex=[str(project)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[str(Path(SPECPATH) / "pyi_rth_freeze.py")],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="LiveTranslate",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="LiveTranslate",
)
