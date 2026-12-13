"""On-demand Whisper runtime for the torch-free build.

faster-whisper needs no PyTorch, only CTranslate2 + tokenizers. The installer
leaves them out; this module downloads pinned PyPI wheels into
``<MODELS_DIR>/runtime/`` (``whisper/`` packages, ``cuda/bin/`` cuBLAS and
cuDNN DLLs) and puts them on the import and DLL paths.
"""

from __future__ import annotations

import ctypes
import json
import logging
import os
import shutil
import sys
import threading
import zipfile
from collections.abc import Callable
from pathlib import Path

from model_manager import MODELS_DIR

log = logging.getLogger("LiveTranslate.Runtime")

PYPI = "https://files.pythonhosted.org/packages/"
PYPI_MIRRORS = (
    "https://pypi.tuna.tsinghua.edu.cn/packages/",
    "https://mirrors.aliyun.com/pypi/packages/",
)

# (filename, path under /packages/, sha256, size, members to extract or None for all)
PACKS = {
    "whisper": {
        "version": "fw1.2.1-ct4.7.1",
        "wheels": [
            ("faster_whisper-1.2.1-py3-none-any.whl",
             "05/99/49ee85903dee060d9f08297b4a342e5e0bcfca2f027a07b4ee0a38ab13f9",
             "79a66ad50688c0b794dd501dc340a736992a6342f7f95e5811be60b5224a26a7", 1118909, None),
            ("ctranslate2-4.7.1-cp312-cp312-win_amd64.whl",
             "4a/f4/d23dbfb9c62cb642c114a30f05d753ba61d6ffbfd8a3a4012fe85a073bcb",
             "d0f734dc3757118094663bdaaf713f5090c55c1927fb330a76bb8b84173940e8", 18844949, None),
            ("tokenizers-0.22.2-cp39-abi3-win_amd64.whl",
             "65/71/0670843133a43d43070abeb1949abfdef12a86d490bea9cd9e18e37c5ff7",
             "c9ea31edff2968b44a88f97d784c2f16dc0729b8b143ed004699ebca91f05c48", 2747786, None),
            ("tqdm-4.67.3-py3-none-any.whl",
             "16/e1/3079a9ff9b8e11b846c6ac5c8b5bfb7ff225eee721825310c91b3b50304f",
             "ee1e4c0e59148062281c49d80b25b67771a127c85fc9676d3be5f243206826bf", 78374, None),
        ],
        "marker": "faster_whisper/__init__.py",
    },
    "cuda": {
        "version": "cublas12.8.4.1-cudnn9.10.2.21",
        "wheels": [
            ("nvidia_cublas_cu12-12.8.4.1-py3-none-win_amd64.whl",
             "70/61/7d7b3c70186fb651d0fbd35b01dbfc8e755f69fd58f817f3d0f642df20c3",
             "47e9b82132fa8d2b4944e708049229601448aaad7e6f296f630f2d1a32de35af", 567544208,
             ("cublas64_12.dll", "cublasLt64_12.dll")),
            ("nvidia_cudnn_cu12-9.10.2.21-py3-none-win_amd64.whl",
             "3d/90/0bd6e586701b3a890fd38aa71c387dab4883d619d6e5ad912ccbd05bfd67",
             "c6288de7d63e6cf62988f0923f96dc339cea362decb1bf5b3141883392a7d65e", 692992268,
             ("cudnn*64_9.dll",)),
        ],
        "marker": "bin/cublas64_12.dll",
    },
}

MIN_DRIVER = 12000
MIN_CC = (5, 0)

_lock = threading.Lock()
_activated = set()
_dll_dirs = []


def runtime_dir() -> Path:
    return MODELS_DIR / "runtime"


def pack_dir(pack: str) -> Path:
    return runtime_dir() / pack


def pack_size(pack: str) -> int:
    return sum(w[3] for w in PACKS[pack]["wheels"])


def _manifest_path() -> Path:
    return runtime_dir() / "manifest.json"


def _read_manifest() -> dict:
    try:
        data = json.loads(_manifest_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_manifest(data: dict) -> None:
    path = _manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def installed(pack: str) -> bool:
    if _read_manifest().get(pack) != PACKS[pack]["version"]:
        return False
    return (pack_dir(pack) / PACKS[pack]["marker"]).is_file()


def activate() -> None:
    """Expose installed packs to imports (and DLL loading on Windows)."""
    if installed("whisper") and "whisper" not in _activated:
        # Appended so a dev venv's own packages keep priority.
        sys.path.append(str(pack_dir("whisper")))
        _activated.add("whisper")
    if sys.platform == "win32" and installed("cuda") and "cuda" not in _activated:
        bin_dir = str(pack_dir("cuda") / "bin")
        _dll_dirs.append(os.add_dll_directory(bin_dir))
        # ctranslate2 loads cuBLAS/cuDNN with the default search order, which ignores add_dll_directory.
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
        _activated.add("cuda")


_UNSET = object()
_nvidia = _UNSET


def detect_nvidia(refresh: bool = False) -> dict | None:
    """CUDA driver version and devices in CUDA order, or None without a usable driver."""
    global _nvidia
    if _nvidia is _UNSET or refresh:
        _nvidia = _query_nvidia()
    return _nvidia


def _query_nvidia() -> dict | None:
    if sys.platform != "win32":
        return None
    try:
        cuda = ctypes.WinDLL("nvcuda.dll")
    except OSError:
        return None
    c_int = ctypes.c_int
    try:
        if cuda.cuInit(0) != 0:
            return None
        driver, count = c_int(), c_int()
        cuda.cuDriverGetVersion(ctypes.byref(driver))
        cuda.cuDeviceGetCount(ctypes.byref(count))
        gpus = []
        for i in range(count.value):
            dev = c_int()
            if cuda.cuDeviceGet(ctypes.byref(dev), i) != 0:
                continue
            name = ctypes.create_string_buffer(256)
            cuda.cuDeviceGetName(name, 256, dev)
            mem = ctypes.c_size_t()
            cuda.cuDeviceTotalMem_v2(ctypes.byref(mem), dev)
            major, minor = c_int(), c_int()
            cuda.cuDeviceGetAttribute(ctypes.byref(major), 75, dev)
            cuda.cuDeviceGetAttribute(ctypes.byref(minor), 76, dev)
            gpus.append({
                "index": i,
                "name": name.value.decode("utf-8", "replace"),
                "memory": mem.value,
                "cc": (major.value, minor.value),
            })
    except (AttributeError, OSError):
        return None
    return {"driver": driver.value, "gpus": gpus}


def cuda_devices() -> list[str]:
    """Device combo entries for CUDA GPUs usable by the installed runtime."""
    if not installed("cuda"):
        return []
    info = detect_nvidia()
    if not info or info["driver"] < MIN_DRIVER:
        return []
    return [f"cuda:{g['index']} ({g['name']})" for g in info["gpus"] if g["cc"] >= MIN_CC]


def recommend(info=_UNSET) -> dict:
    """Pick CUDA when an NVIDIA GPU and driver can run it, else CPU; suggest a model size."""
    info = detect_nvidia() if info is _UNSET else info
    gpus = [g for g in (info or {}).get("gpus", []) if g["cc"] >= MIN_CC]
    if info and info["driver"] >= MIN_DRIVER and gpus:
        gpu = max(gpus, key=lambda g: g["memory"])
        gb = gpu["memory"] / 1024 ** 3
        model = "large-v3-turbo" if gb >= 6 else "medium" if gb >= 3 else "small"
        return {"variant": "cuda", "gpu": gpu, "device": f"cuda:{gpu['index']} ({gpu['name']})", "model": model}
    reason = "no_gpu"
    if info and info["gpus"] and info["driver"] < MIN_DRIVER:
        reason = "old_driver"
    elif info and info["gpus"]:
        reason = "old_gpu"
    return {"variant": "cpu", "gpu": None, "device": "cpu", "model": "small", "reason": reason}


def _sources(rel: str, hub: str) -> list[str]:
    pypi = [PYPI + rel]
    mirrors = [m + rel for m in PYPI_MIRRORS]
    return mirrors + pypi if hub == "ms" else pypi + mirrors


def _extract(wheel: Path, dest: Path, members) -> None:
    import fnmatch

    from local_mt import _extract_zip

    if members is None:
        _extract_zip(wheel, dest)
        return
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(wheel) as bundle:
        for info in bundle.infolist():
            base = info.filename.rsplit("/", 1)[-1]
            if info.filename.endswith(".dll") and any(fnmatch.fnmatch(base, m) for m in members):
                with bundle.open(info) as src, (dest / base).open("wb") as out:
                    shutil.copyfileobj(src, out, 1024 * 1024)


def install(
    packs,
    progress: Callable[[int, int, str], None] | None = None,
    cancel: threading.Event | None = None,
    proxy: str = "system",
    hub: str = "ms",
) -> None:
    """Download, verify and unpack packs; progress is reported over all of them."""
    from local_mt import DownloadCancelled, download

    todo = [p for p in packs if not installed(p)]
    total = sum(pack_size(p) for p in todo)
    root = runtime_dir()
    root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(root).free
    if free < total * 3:
        raise OSError(f"not enough disk space in {root}: {free / 1024 ** 3:.1f} GB free, "
                      f"{total * 3 / 1024 ** 3:.1f} GB needed")
    done_bytes = 0
    with _lock:
        for pack in todo:
            spec = PACKS[pack]
            staging = root / f".{pack}.staging"
            shutil.rmtree(staging, ignore_errors=True)
            wheels = []
            for filename, rel, sha256, size, _members in spec["wheels"]:
                if cancel is not None and cancel.is_set():
                    raise DownloadCancelled("download cancelled")
                base = done_bytes

                def report(d, _n, source, base=base):
                    if progress is not None:
                        progress(base + d, total, source)

                log.info(f"Downloading {filename}")
                wheels.append(download(
                    _sources(f"{rel}/{filename}", hub), root / "downloads" / filename,
                    sha256=sha256, size=size, progress=report, cancel=cancel, proxy=proxy,
                ))
                done_bytes += size
            target_root = staging / "bin" if pack == "cuda" else staging
            for path, wheel in zip(wheels, spec["wheels"]):
                _extract(path, target_root, wheel[4])
            final = pack_dir(pack)
            shutil.rmtree(final, ignore_errors=True)
            os.replace(staging, final)
            data = _read_manifest()
            data[pack] = spec["version"]
            _write_manifest(data)
            for path in wheels:
                path.unlink(missing_ok=True)
            log.info(f"Runtime pack installed: {pack} ({spec['version']})")
    activate()
