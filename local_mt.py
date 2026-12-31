"""One-click local translation backend (llama.cpp llama-server).

Weights and the server live under ``<MODELS_DIR>/llm/``:
``bin/<tag>-<variant>/`` for the server, ``gguf/<model-id>/`` for GGUF files,
and ``manifest.json`` for what is installed.

Public API:
- installed() -> list[dict]
- install(model_id, variant=None, progress=None, cancel=None, proxy="system") -> dict
- LocalServer
- model_entry(model_id, base_url) -> dict
- detect_variant() -> "vulkan" | "cpu"
- download(sources, dest, ...): resumable multi-source downloader
"""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import json
import logging
import os
import shlex
import socket
import subprocess
import sys
import shutil
import threading
import time
import zipfile
from collections.abc import Callable
from ctypes import wintypes
from datetime import datetime, timezone
from pathlib import Path

import httpx

from model_manager import MODELS_DIR
from paths import logs_dir

log = logging.getLogger("LiveTranslate.LocalMT")

LLAMA_TAG = "b13075"
SERVER_ID = "llama.cpp"
GITHUB_CONNECT_TIMEOUT = 8.0
GITHUB_MIRROR_PREFIXES = (
    "",
    "https://gh-proxy.com/",
    "https://ghproxy.net/",
)

SERVER_VARIANTS = {
    "vulkan": {
        "asset": f"llama-{LLAMA_TAG}-bin-win-vulkan-x64.zip",
        "sha256": "0718320b14f690a9c4efc7aae168eb72c3032860ac6b59b550a7a059c520b7be",
        "size": 38723506,
    },
    "cpu": {
        "asset": f"llama-{LLAMA_TAG}-bin-win-cpu-x64.zip",
        "sha256": "f4f91398056d28d5259419f683599221972bb3ca5dc062109cccb3e6b003d93b",
        "size": 25641680,
    },
}

_HY_PROMPT = "Translate the following segment into {target_lang}, without additional explanation.\n"
_HY3_PROMPT = (
    "Translate the following text into {target_lang}. Note that you should only output "
    "the translated result without any additional explanation:\n"
)
_HY_SAMPLING = {"temperature": 0.7, "top_k": 20, "top_p": 0.6, "repeat_penalty": 1.05}


def _mirrors(filename: str, hf_repo: str, ms_repo: str = "") -> tuple:
    urls = [f"https://www.modelscope.cn/models/{ms_repo}/resolve/master/{filename}"] if ms_repo else []
    urls += [f"https://{host}/{hf_repo}/resolve/main/{filename}" for host in ("hf-mirror.com", "huggingface.co")]
    return tuple(urls)


MODELS = {
    "hy-mt3-1.8b": {
        "name": "Hy-MT3 1.8B",
        "filename": "Hy-MT3-1.8B-Q4_K_M.gguf",
        "version": "Q4_K_M",
        "sha256": "bae6e591103654ff43ef0de7d1492f6e6df1f955505f6bb2cc52e86fc399a942",
        "size": 1348432160,
        "urls": _mirrors("Hy-MT3-1.8B-Q4_K_M.gguf", "tencent/Hy-MT3-1.8B-GGUF", "Tencent-Hunyuan/Hy-MT3-1.8B-GGUF"),
        "prompt": _HY3_PROMPT,
        "sampling": _HY_SAMPLING,
    },
    "hy-mt3-7b": {
        "name": "Hy-MT3 7B",
        "filename": "Hy-MT3-7B-Q4_K_M.gguf",
        "version": "Q4_K_M",
        "sha256": "e08a5098918c6615e1a84fbe714637237bfdc832e17761bdde4bb65878eb17c9",
        "size": 5145531232,
        "urls": _mirrors("Hy-MT3-7B-Q4_K_M.gguf", "tencent/Hy-MT3-7B-GGUF", "Tencent-Hunyuan/Hy-MT3-7B-GGUF"),
        "prompt": _HY3_PROMPT,
        "sampling": _HY_SAMPLING,
    },
    "hy-mt1.5-1.8b": {
        "name": "HY-MT1.5 1.8B",
        "filename": "HY-MT1.5-1.8B-Q4_K_M.gguf",
        "version": "Q4_K_M",
        "sha256": "4383ac0c3c8e476de98ff979c2a3f069f8c4fb385e7860cf2d28da896cc477c7",
        "size": 1133080512,
        "urls": _mirrors("HY-MT1.5-1.8B-Q4_K_M.gguf", "tencent/HY-MT1.5-1.8B-GGUF", "Tencent-Hunyuan/HY-MT1.5-1.8B-GGUF"),
        "prompt": _HY_PROMPT,
        "sampling": _HY_SAMPLING,
    },
    "galtransl-v4-4b": {
        "name": "GalTransl v4 4B",
        "filename": "Galtransl-v4-4B-2601-Q5_K_S.gguf",
        "version": "Q5_K_S",
        "sha256": "2458cd336abc86d91f37df1a4375d59b96d32012fe6382c8265e640e84cea204",
        "size": 2823707232,
        "urls": _mirrors("Galtransl-v4-4B-2601-Q5_K_S.gguf", "SakuraLLM/GalTransl-v4-4B-2601"),
    },
    "sakura-14b-v2.0": {
        "name": "Sakura 14B v2.0 (ja->zh)",
        "filename": "sakura-14b-qwen3-v2.0beta1-iq4xs.gguf",
        "version": "IQ4_XS",
        "sha256": "5598266d5de45630227c9dff0d231a43378485863e9513cc5719dbb2722b5bf0",
        "size": 8180360480,
        "urls": _mirrors("sakura-14b-qwen3-v2.0beta1-iq4xs.gguf", "SakuraLLM/Sakura-14B-Qwen3-v2.0beta1-GGUF"),
        "prompt": "将下面的日文文本翻译成中文：",
        "sampling": {"temperature": 0.1, "top_p": 0.3},
    },
}

_lock = threading.Lock()
_USER_AGENT = "LiveTranslate/local-mt"
MANAGED_ARGS = frozenset({"-m", "--model", "--host", "--port", "--alias"})
_NGL_FLAGS = frozenset({"-ngl", "--gpu-layers", "--n-gpu-layers"})
_CTX_FLAGS = frozenset({"-c", "--ctx-size"})
_GPU_OOM_MARKERS = (
    "erroroutofdevicememory",
    "unable to allocate vulkan",
    "failed to allocate vulkan",
    "out of device memory",
    "failed to fit params to free device memory",
)


class InvalidArgsError(ValueError):
    def __init__(self, message: str, *, managed_flag: str | None = None):
        super().__init__(message)
        self.managed_flag = managed_flag


def parse_extra_args(raw: str | list[str] | tuple[str, ...] | None) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            tokens = shlex.split(text)
        except ValueError as exc:
            raise InvalidArgsError(str(exc)) from exc
    else:
        tokens = [str(tok) for tok in raw if str(tok)]
    for tok in tokens:
        flag = tok.split("=", 1)[0]
        if flag in MANAGED_ARGS:
            raise InvalidArgsError(f"managed flag cannot be overridden: {flag}", managed_flag=flag)
    return tokens


def _has_flag(args: tuple[str, ...] | list[str], flags: frozenset[str]) -> bool:
    return any(tok.split("=", 1)[0] in flags for tok in args)


def _has_explicit_ngl(args: tuple[str, ...] | list[str]) -> bool:
    return _has_flag(args, _NGL_FLAGS)


def _is_gpu_oom(text: str) -> bool:
    lower = text.lower()
    return any(marker in lower for marker in _GPU_OOM_MARKERS)


class DownloadError(Exception):
    pass


class ChecksumError(DownloadError):
    pass


class DownloadCancelled(Exception):
    pass


class ServerError(Exception):
    pass


def llm_dir() -> Path:
    return MODELS_DIR / "llm"


def _manifest_path() -> Path:
    return llm_dir() / "manifest.json"


def _log_file() -> Path:
    return logs_dir() / "llama-server.log"


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_manifest() -> dict:
    path = _manifest_path()
    if not path.is_file():
        return {"items": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"items": []}
    if not isinstance(data, dict) or not isinstance(data.get("items"), list):
        return {"items": []}
    return data


def _write_manifest(data: dict) -> None:
    path = _manifest_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _files_present(item: dict) -> bool:
    root = llm_dir()
    files = item.get("files") or []
    return bool(files) and all((root / rel).is_file() for rel in files)


def installed() -> list[dict]:
    return [item for item in _read_manifest()["items"] if _files_present(item)]


def _upsert(item: dict) -> None:
    data = _read_manifest()
    kept = [
        current
        for current in data["items"]
        if not (
            current.get("id") == item["id"] and current.get("variant") == item.get("variant")
        )
    ]
    kept.append(item)
    _write_manifest({"items": kept})


def _find_item(item_id: str, variant: str | None) -> dict | None:
    for item in _read_manifest()["items"]:
        if item.get("id") == item_id and item.get("variant") == variant and _files_present(item):
            return item
    return None


def detect_variant() -> str:
    if sys.platform == "win32" and _windows_gpu_present():
        return "vulkan"
    return "cpu"


def _windows_gpu_present() -> bool:
    class DISPLAY_DEVICEW(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("DeviceName", wintypes.WCHAR * 32),
            ("DeviceString", wintypes.WCHAR * 128),
            ("StateFlags", wintypes.DWORD),
            ("DeviceID", wintypes.WCHAR * 128),
            ("DeviceKey", wintypes.WCHAR * 128),
        ]

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    user32.EnumDisplayDevicesW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        ctypes.POINTER(DISPLAY_DEVICEW),
        wintypes.DWORD,
    ]
    user32.EnumDisplayDevicesW.restype = wintypes.BOOL
    index = 0
    while index < 32:
        device = DISPLAY_DEVICEW()
        device.cb = ctypes.sizeof(device)
        if not user32.EnumDisplayDevicesW(None, index, ctypes.byref(device), 0):
            break
        index += 1
        name = device.DeviceString.strip().lower()
        if not name:
            continue
        if "basic display" in name or "basic render" in name or "remote display" in name:
            continue
        return True
    return False


def _mirror_prefixes() -> tuple[str, ...]:
    raw = os.environ.get("LLAMA_CPP_MIRROR_PREFIXES")
    if raw is None:
        return GITHUB_MIRROR_PREFIXES
    return tuple(part.strip() for part in raw.split(","))


def _server_sources(variant: str) -> list[str]:
    spec = SERVER_VARIANTS[variant]
    explicit = spec.get("urls")
    if explicit:
        return list(explicit)
    origin = (
        "https://github.com/ggml-org/llama.cpp/releases/download/"
        f"{LLAMA_TAG}/{spec['asset']}"
    )
    return [f"{prefix}{origin}" for prefix in _mirror_prefixes()]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _cancelled(cancel: threading.Event | None) -> bool:
    return cancel is not None and cancel.is_set()


def _http_client(proxy: str, connect: float, read: float) -> httpx.Client:
    timeout = httpx.Timeout(connect=connect, read=read, write=read, pool=connect)
    kwargs: dict = {
        "follow_redirects": True,
        "timeout": timeout,
        "headers": {"User-Agent": _USER_AGENT},
    }
    if proxy in ("none", "", None):
        kwargs["trust_env"] = False
    elif proxy != "system":
        kwargs["trust_env"] = False
        kwargs["proxy"] = proxy
    return httpx.Client(**kwargs)


def _content_length(response: httpx.Response) -> int:
    value = response.headers.get("Content-Length")
    return int(value) if value and value.isdigit() else 0


def _content_range(value: str) -> tuple[int, int]:
    unit, _, spec = value.partition(" ")
    if unit != "bytes" or "-" not in spec or "/" not in spec:
        raise DownloadError(f"bad content-range: {value}")
    start_s, _, rest = spec.partition("-")
    _end, _, total_s = rest.partition("/")
    total = int(total_s) if total_s.isdigit() else 0
    return int(start_s), total


def _emit(progress, done: int, total: int, source: str) -> None:
    if progress is not None:
        progress(done, total, source)


def download(
    sources,
    dest,
    *,
    sha256: str | None = None,
    size: int | None = None,
    progress: Callable[[int, int, str], None] | None = None,
    cancel: threading.Event | None = None,
    proxy: str = "system",
    chunk_size: int = 1024 * 1024,
    connect_timeout: float = 20.0,
    first_connect_timeout: float | None = None,
    read_timeout: float = 120.0,
) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    if dest.is_file() and sha256 and sha256_file(dest).lower() == sha256.lower():
        part.unlink(missing_ok=True)
        _emit(progress, dest.stat().st_size, size or dest.stat().st_size, "local")
        return dest
    if dest.is_file():
        dest.unlink()
    sources = list(sources)
    if not sources:
        raise DownloadError("no download sources")
    last_checksum: ChecksumError | None = None
    for index, source in enumerate(sources):
        if _cancelled(cancel):
            raise DownloadCancelled("download cancelled")
        connect = connect_timeout
        if index == 0 and first_connect_timeout is not None:
            connect = first_connect_timeout
        try:
            _download_source(
                source,
                dest,
                part,
                sha256=sha256,
                size=size,
                progress=progress,
                cancel=cancel,
                proxy=proxy,
                chunk_size=chunk_size,
                connect_timeout=connect,
                read_timeout=read_timeout,
            )
            return dest
        except DownloadCancelled:
            raise
        except ChecksumError as exc:
            last_checksum = exc
            log.warning("checksum failed for %s: %s", source, exc)
            if index == len(sources) - 1:
                raise
        except (DownloadError, httpx.HTTPError, OSError) as exc:
            log.warning("source failed %s: %s", source, exc)
            if index == len(sources) - 1:
                if last_checksum is not None and index == 0:
                    raise last_checksum
                raise DownloadError(f"all sources failed: {exc}") from exc
    raise DownloadError("all sources failed")


def _download_source(
    source: str,
    dest: Path,
    part: Path,
    *,
    sha256: str | None,
    size: int | None,
    progress,
    cancel: threading.Event | None,
    proxy: str,
    chunk_size: int,
    connect_timeout: float,
    read_timeout: float,
) -> None:
    ranged = part.is_file() and part.stat().st_size > 0
    restarted = False
    while True:
        if _cancelled(cancel):
            raise DownloadCancelled("download cancelled")
        existing = part.stat().st_size if ranged and part.is_file() else 0
        headers = {"Range": f"bytes={existing}-"} if existing else {}
        with _http_client(proxy, connect_timeout, read_timeout) as client:
            with client.stream("GET", source, headers=headers) as response:
                code = response.status_code
                if code == 404:
                    raise DownloadError(f"not found: {source}")
                if code == 416:
                    if size and part.is_file() and part.stat().st_size == size:
                        break
                    part.unlink(missing_ok=True)
                    if restarted or not ranged:
                        raise DownloadError(f"range not satisfiable: {source}")
                    ranged = False
                    restarted = True
                    continue
                if code not in (200, 206):
                    raise DownloadError(f"HTTP {code} for {source}")
                if code == 206:
                    start, total = _content_range(response.headers.get("Content-Range", ""))
                    if start != existing:
                        part.unlink(missing_ok=True)
                        raise DownloadError(f"unexpected content-range from {source}")
                    mode = "ab"
                    done = existing
                else:
                    total = _content_length(response)
                    mode = "wb"
                    done = 0
                if not total:
                    total = size or 0
                with part.open(mode) as handle:
                    for chunk in response.iter_bytes(chunk_size):
                        if _cancelled(cancel):
                            raise DownloadCancelled("download cancelled")
                        if not chunk:
                            continue
                        handle.write(chunk)
                        done += len(chunk)
                        _emit(progress, done, total, source)
                    handle.flush()
                    os.fsync(handle.fileno())
                break
    if _cancelled(cancel):
        raise DownloadCancelled("download cancelled")
    if size and (not part.is_file() or part.stat().st_size != size):
        got = part.stat().st_size if part.is_file() else 0
        raise DownloadError(f"incomplete download for {dest.name}: {got} != {size}")
    if sha256 and sha256_file(part).lower() != sha256.lower():
        part.unlink(missing_ok=True)
        raise ChecksumError(f"sha256 mismatch for {dest.name}")
    os.replace(part, dest)


def _extract_zip(archive: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with zipfile.ZipFile(archive) as bundle:
        for info in bundle.infolist():
            name = info.filename.replace("\\", "/")
            pure = Path(name)
            drive = len(name) >= 2 and name[1] == ":"
            if (
                not name
                or pure.is_absolute()
                or name.startswith(("/", "\\"))
                or ".." in pure.parts
                or drive
            ):
                raise DownloadError(f"unsafe path in archive: {info.filename}")
            target = (root / name).resolve()
            if target != root and root not in target.parents:
                raise DownloadError(f"unsafe path in archive: {info.filename}")
        bundle.extractall(root)


def _server_exe(directory: Path) -> Path | None:
    if not directory.exists():
        return None
    matches = [path for path in directory.rglob("llama-server.exe") if path.is_file()]
    if not matches:
        matches = [path for path in directory.rglob("llama-server") if path.is_file()]
    return matches[0] if matches else None


def _server_dir(variant: str) -> Path:
    return llm_dir() / "bin" / f"{LLAMA_TAG}-{variant}"


def _installed_server(variant: str) -> Path | None:
    exe = _server_exe(_server_dir(variant))
    if exe is not None:
        return exe
    older = sorted(
        (llm_dir() / "bin").glob(f"b*-{variant}"),
        key=lambda d: int(d.name[1:].split("-")[0]) if d.name[1:].split("-")[0].isdigit() else -1,
        reverse=True,
    )
    for directory in older:
        exe = _server_exe(directory)
        if exe is not None:
            return exe
    return None


def _ensure_server(variant: str, progress, cancel, proxy: str) -> Path:
    if variant not in SERVER_VARIANTS:
        raise ValueError(f"unknown variant: {variant}")
    spec = SERVER_VARIANTS[variant]
    directory = _server_dir(variant)
    exe = _server_exe(directory)
    if exe is not None and _find_item(SERVER_ID, variant) is not None:
        _emit(progress, spec["size"], spec["size"], "local")
        return exe
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / spec["asset"]
    download(
        _server_sources(variant),
        archive,
        sha256=spec.get("sha256"),
        size=spec.get("size"),
        progress=progress,
        cancel=cancel,
        proxy=proxy,
        first_connect_timeout=GITHUB_CONNECT_TIMEOUT,
    )
    try:
        _extract_zip(archive, directory)
    finally:
        archive.unlink(missing_ok=True)
    exe = _server_exe(directory)
    if exe is None:
        raise DownloadError("archive does not contain llama-server")
    files = sorted(
        path.relative_to(llm_dir()).as_posix()
        for path in directory.rglob("*")
        if path.is_file()
    )
    _upsert(
        {
            "id": SERVER_ID,
            "kind": "server",
            "version": LLAMA_TAG,
            "variant": variant,
            "files": files,
            "sha256": spec.get("sha256"),
            "size": spec.get("size"),
            "installed_at": _now(),
        }
    )
    for old in (llm_dir() / "bin").glob(f"b*-{variant}"):
        if old != directory:
            shutil.rmtree(old, ignore_errors=True)
    return exe


def _model_path(model_id: str) -> Path:
    spec = MODELS[model_id]
    return llm_dir() / "gguf" / model_id / spec["filename"]


def _ensure_model(model_id: str, progress, cancel, proxy: str) -> dict:
    spec = MODELS[model_id]
    path = _model_path(model_id)
    download(
        spec["urls"],
        path,
        sha256=spec.get("sha256"),
        size=spec.get("size"),
        progress=progress,
        cancel=cancel,
        proxy=proxy,
    )
    item = {
        "id": model_id,
        "kind": "model",
        "version": spec.get("version"),
        "variant": None,
        "files": [path.relative_to(llm_dir()).as_posix()],
        "sha256": spec.get("sha256"),
        "size": path.stat().st_size,
        "installed_at": _now(),
    }
    if _find_item(model_id, None) is None:
        _upsert(item)
    else:
        item = _find_item(model_id, None) or item
    return item


def install(
    model_id: str,
    variant: str | None = None,
    progress: Callable[[int, int, str], None] | None = None,
    cancel: threading.Event | None = None,
    proxy: str = "system",
) -> dict:
    if model_id not in MODELS:
        raise KeyError(model_id)
    chosen = (variant or detect_variant()).lower()
    if chosen not in SERVER_VARIANTS:
        raise ValueError(f"unknown variant: {chosen}")
    with _lock:
        if _cancelled(cancel):
            raise DownloadCancelled("download cancelled")
        _ensure_server(chosen, progress, cancel, proxy)
        return _ensure_model(model_id, progress, cancel, proxy)


def model_entry(model_id: str, base_url: str = "") -> dict:
    spec = MODELS[model_id]
    entry = {
        "name": f"Local {spec['name']}",
        "api_base": base_url,
        "api_key": "local",
        "model": model_id,
        "proxy": "none",
        "thinking_style": "off",
        "streaming": True,
        "json_response": False,
        "local": model_id,
        "context_turns": 0,
    }
    if spec.get("prompt"):
        entry["system_prompt"] = spec["prompt"]
        entry["no_system_role"] = True
    sampling = spec.get("sampling") or {}
    overrides = {k: sampling[k] for k in ("temperature", "top_p") if k in sampling}
    extra = {k: sampling[k] for k in ("top_k", "repeat_penalty") if k in sampling}
    if overrides:
        entry["overrides"] = overrides
    if extra:
        entry["extra_body"] = extra
    return entry


_job = None


def _kill_with_parent(proc: subprocess.Popen) -> None:
    """Put the server in a kill-on-close job so it dies if the app crashes."""
    global _job
    if sys.platform != "win32":
        return
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.OpenProcess.restype = wintypes.HANDLE
        if _job is None:
            job = k32.CreateJobObjectW(None, None)

            class _Limits(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD),
                ]

            class _ExtLimits(ctypes.Structure):
                _fields_ = [
                    ("Basic", _Limits),
                    ("IoInfo", ctypes.c_uint64 * 6),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            info = _ExtLimits()
            info.Basic.LimitFlags = 0x2000
            if not k32.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info)):
                return
            _job = job
        handle = k32.OpenProcess(0x0101, False, proc.pid)
        if handle:
            k32.AssignProcessToJobObject(wintypes.HANDLE(_job), wintypes.HANDLE(handle))
            k32.CloseHandle(wintypes.HANDLE(handle))
    except Exception:
        log.debug("job object setup failed", exc_info=True)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class LocalServer:
    def __init__(self) -> None:
        self._proc: subprocess.Popen | None = None
        self._port: int | None = None
        self._model_id: str | None = None
        self._launch_key: tuple | None = None
        self._log_path: Path | None = None
        self._log_handle = None
        self._lock = threading.RLock()
        self._ready_proc: subprocess.Popen | None = None
        atexit.register(self._stop_at_exit)

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def base_url(self) -> str:
        if not self.running or self._port is None:
            raise RuntimeError("local server is not running")
        return f"http://127.0.0.1:{self._port}/v1"

    def start(
        self,
        model_id: str,
        port: int = 0,
        ctx: int = 2048,
        n_gpu_layers: int | None = None,
        extra_args: str | list[str] | tuple[str, ...] | None = None,
        *,
        command: Callable[[int], list[str]] | list[str] | None = None,
        ready_timeout: float = 180.0,
    ) -> None:
        parsed_extra = tuple(parse_extra_args(extra_args))
        launch_key = (model_id, ctx, n_gpu_layers, parsed_extra)
        with self._lock:
            if self.running and self._launch_key == launch_key:
                proc = self._proc
                if proc is self._ready_proc:
                    return
                used_layers = n_gpu_layers
            else:
                proc, used_layers = self._spawn(model_id, port, ctx, n_gpu_layers, parsed_extra, command)
                self._launch_key = launch_key
            url = f"http://127.0.0.1:{self._port}/health"
        try:
            self._wait_ready(proc, url, ready_timeout)
        except ServerError as exc:
            with self._lock:
                was_active = self._proc is proc
                if was_active:
                    self.stop()
            can_fallback = (
                was_active
                and command is None
                and n_gpu_layers is None
                and used_layers is None
                and not _has_explicit_ngl(parsed_extra)
                and _is_gpu_oom(str(exc))
            )
            if not can_fallback:
                raise
            log.warning(
                "Vulkan GPU memory allocation failed for %s; retrying on CPU (-ngl 0)",
                model_id,
            )
            with self._lock:
                proc, _ = self._spawn(model_id, port, ctx, 0, parsed_extra, None)
                self._launch_key = launch_key
                url = f"http://127.0.0.1:{self._port}/health"
            try:
                self._wait_ready(proc, url, ready_timeout)
            except Exception:
                with self._lock:
                    if self._proc is proc:
                        self.stop()
                raise
        except Exception:
            with self._lock:
                if self._proc is proc:
                    self.stop()
            raise
        with self._lock:
            if self._proc is proc:
                self._ready_proc = proc

    def _spawn(
        self,
        model_id,
        port,
        ctx,
        n_gpu_layers,
        extra_args: tuple[str, ...],
        command,
    ) -> tuple[subprocess.Popen, int | None]:
        if self.running:
            self.stop()
        chosen = port if port else _free_port()
        used_layers: int | None = n_gpu_layers
        if command is None:
            exe, used_layers = self._pick_server(n_gpu_layers)
            model = _model_path(model_id)
            if not model.is_file():
                raise ServerError(f"model is not installed: {model_id}")
            argv = [
                str(exe),
                "-m",
                str(model),
                "--alias",
                model_id,
                "--host",
                "127.0.0.1",
                "--port",
                str(chosen),
            ]
            if not _has_flag(extra_args, _CTX_FLAGS):
                argv.extend(["-c", str(ctx)])
            if used_layers is not None:
                argv.extend(["-ngl", str(used_layers)])
            if extra_args:
                argv.extend(extra_args)
            cwd = str(exe.parent)
        else:
            argv = list(command(chosen) if callable(command) else command)
            cwd = None
        self._open_log()
        assert self._log_handle is not None
        header = f"\n--- {' '.join(argv)} ---\n".encode("utf-8", errors="replace")
        self._log_handle.write(header)
        flags = {}
        if sys.platform == "win32":
            flags["creationflags"] = subprocess.CREATE_NO_WINDOW
        self._port = chosen
        self._model_id = model_id
        try:
            self._proc = subprocess.Popen(
                argv,
                cwd=cwd,
                stdin=subprocess.DEVNULL,
                stdout=self._log_handle,
                stderr=subprocess.STDOUT,
                **flags,
            )
            _kill_with_parent(self._proc)
        except Exception:
            self.stop()
            raise
        return self._proc, used_layers

    def stop(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._ready_proc = None
            self._port = None
            self._model_id = None
            self._launch_key = None
            if proc is not None and proc.poll() is None:
                try:
                    proc.terminate()
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                except OSError:
                    try:
                        proc.kill()
                    except OSError:
                        pass
            handle = self._log_handle
            self._log_handle = None
            if handle is not None:
                handle.close()

    def _stop_at_exit(self) -> None:
        try:
            self.stop()
        except Exception:
            log.debug("local server stop at exit failed", exc_info=True)

    def _pick_server(self, n_gpu_layers: int | None) -> tuple[Path, int | None]:
        if n_gpu_layers is None:
            preferred = detect_variant()
        else:
            preferred = "vulkan" if n_gpu_layers > 0 else "cpu"
        fallback = "cpu" if preferred == "vulkan" else "vulkan"
        for variant in (preferred, fallback):
            exe = _installed_server(variant)
            if exe is None:
                continue
            if variant == "cpu":
                layers = 0
            elif n_gpu_layers is None:
                # Omit -ngl on Vulkan so llama-server's default --fit on / -ngl auto
                # sizes GPU offloading to free VRAM.
                layers = None
            else:
                layers = n_gpu_layers
            return exe, layers
        raise ServerError("llama-server binary is not installed")

    def _open_log(self) -> None:
        if self._log_handle is not None:
            return
        path = _log_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._log_path = path
        self._log_handle = path.open("ab", buffering=0)

    def _log_tail(self, limit: int = 2000) -> str:
        path = self._log_path
        if path is None or not path.is_file():
            return ""
        try:
            data = path.read_bytes()
        except OSError:
            return ""
        return data[-limit:].decode("utf-8", errors="replace")

    def _wait_ready(self, proc: subprocess.Popen, url: str, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        with httpx.Client(trust_env=False, timeout=httpx.Timeout(2.0, connect=1.0)) as client:
            while time.monotonic() < deadline:
                if self._proc is not proc:
                    raise ServerError("llama-server was stopped before it was ready")
                if proc.poll() is not None:
                    raise ServerError(f"llama-server exited ({proc.returncode}): {self._log_tail()}")
                response = None
                try:
                    response = client.get(url)
                except httpx.HTTPError:
                    response = None
                if response is not None and response.status_code == 200:
                    return
                time.sleep(0.2)
        raise ServerError(f"llama-server was not ready within {timeout:.0f}s: {self._log_tail()}")
