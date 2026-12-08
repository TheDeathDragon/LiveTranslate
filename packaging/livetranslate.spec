# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller onedir for the torch-free Velopack build.

Models and llama.cpp are downloaded into the data dir at runtime.
"""

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules

project = Path(SPECPATH).resolve().parent
sys.path.insert(0, str(project))
icon = project / ".tmp" / "icon" / "app.ico"

datas = [
    (str(project / "config.yaml"), "."),
    (str(project / "i18n"), "i18n"),
]
for package in ("qfluentwidgets", "qframelesswindow", "sherpa_onnx", "onnxruntime"):
    try:
        datas += collect_data_files(package)
    except Exception:
        pass

binaries = []
for package in ("onnxruntime", "sherpa_onnx", "pyaudiowpatch"):
    try:
        binaries += collect_dynamic_libs(package)
    except Exception:
        pass

hiddenimports = [
    "updater",
    "paths",
    "app_icon",
    "changelog",
    "velopack",
    "truststore",
    "asr_worker",
    "asr_client",
    "asr_sherpa",
    "sherpa_onnx",
    "onnxruntime",
    "yasbd",
    "yasbd.pysbd_adapter",
    "qfluentwidgets._rc",
    "qfluentwidgets._rc.resource",
    "qframelesswindow",
    "pyaudiowpatch",
    "win32api",
    "win32con",
    "win32gui",
    "darkdetect",
]
hiddenimports += collect_submodules("qfluentwidgets")
hiddenimports += collect_submodules("qframelesswindow")
hiddenimports += collect_submodules("sherpa_onnx")
hiddenimports += collect_submodules("yasbd")

excludes = [
    "torch",
    "torchaudio",
    "torchvision",
    "funasr",
    "transformers",
    "faster_whisper",
    "ctranslate2",
    "modelscope",
    "silero_vad",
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
    # yasbd lists rules/*.py on disk and extends its __path__ with utils/
    module_collection_mode={"yasbd": "py"},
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
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    icon=str(icon) if icon.exists() else None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="LiveTranslate",
)
