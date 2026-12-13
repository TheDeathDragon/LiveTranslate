import os
import contextlib
import logging
from pathlib import Path

from paths import app_data_dir, models_dir

log = logging.getLogger("LiveTranslate.ModelManager")

_PROXY_ENV_KEYS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
)


@contextlib.contextmanager
def _proxy_env(proxy: str):
    """Temporarily route all download backends through a proxy.

    proxy:
        "system" / "" / None -> leave ambient env & OS proxy untouched
        "none"               -> force-disable any proxy for this download
        a URL                -> send urllib/requests/httpx traffic through it

    Covers torch.hub (urllib), huggingface_hub and modelscope (requests),
    which all honor the *_PROXY env vars; urllib additionally gets an explicit
    opener so a previously cached default opener cannot bypass the setting.
    """
    import urllib.request

    if proxy in ("system", "", None):
        yield
        return
    saved_env: dict = {key: os.environ.get(key) for key in _PROXY_ENV_KEYS}
    saved_no_proxy = os.environ.get("NO_PROXY")
    saved_opener = getattr(urllib.request, "_opener", None)
    try:
        if proxy == "none":
            for key in _PROXY_ENV_KEYS:
                os.environ.pop(key, None)
            os.environ["NO_PROXY"] = "*"
            handler = urllib.request.ProxyHandler({})
        else:
            for key in _PROXY_ENV_KEYS:
                os.environ[key] = proxy
            os.environ.pop("NO_PROXY", None)
            handler = urllib.request.ProxyHandler({"http": proxy, "https": proxy})
        urllib.request.install_opener(urllib.request.build_opener(handler))
        log.info(f"Download proxy active: {proxy}")
        yield
    finally:
        for key, value in saved_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        if saved_no_proxy is None:
            os.environ.pop("NO_PROXY", None)
        else:
            os.environ["NO_PROXY"] = saved_no_proxy
        urllib.request.install_opener(saved_opener)

APP_DIR = app_data_dir()
MODELS_DIR = models_dir()

ASR_MODEL_IDS = {
    "sensevoice": "iic/SenseVoiceSmall",
    "funasr-nano": "FunAudioLLM/Fun-ASR-Nano-2512",
    "funasr-mlt-nano": "FunAudioLLM/Fun-ASR-MLT-Nano-2512",
    "anime-whisper": "litagin/anime-whisper",
}

FUNASR_MODEL_PROFILES = {
    "sensevoice-small": {
        "display_name": "SenseVoice Small",
        "family": "sensevoice",
        "legacy_engine": "sensevoice",
        "modelscope_id": "iic/SenseVoiceSmall",
        "huggingface_id": "FunAudioLLM/SenseVoiceSmall",
        "estimated_bytes": 940_000_000,
        "supports_padding": True,
        "supports_language": True,
    },
    "funasr-nano-2512": {
        "display_name": "Fun-ASR-Nano",
        "family": "funasr-nano",
        "legacy_engine": "funasr-nano",
        "modelscope_id": "FunAudioLLM/Fun-ASR-Nano-2512",
        "huggingface_id": "FunAudioLLM/Fun-ASR-Nano-2512",
        # includes the separately-fetched Qwen3-0.6B weights (~1.5GB)
        "estimated_bytes": 3_500_000_000,
        "supports_padding": False,
        "supports_language": True,
    },
    "funasr-mlt-nano-2512": {
        "display_name": "Fun-ASR-MLT-Nano",
        "family": "funasr-nano",
        "legacy_engine": "funasr-mlt-nano",
        "modelscope_id": "FunAudioLLM/Fun-ASR-MLT-Nano-2512",
        "huggingface_id": "FunAudioLLM/Fun-ASR-MLT-Nano-2512",
        # includes the separately-fetched Qwen3-0.6B weights (~1.5GB)
        "estimated_bytes": 3_500_000_000,
        "supports_padding": False,
        "supports_language": True,
    },
}

DEFAULT_FUNASR_MODEL = "sensevoice-small"

FUNASR_LEGACY_ENGINE_ALIASES = {
    "sensevoice": "sensevoice-small",
    "funasr-nano": "funasr-nano-2512",
    "funasr-mlt-nano": "funasr-mlt-nano-2512",
}

DEFAULT_ASR_ENGINE = "sherpa"
DEFAULT_SHERPA_MODEL = "sensevoice-int8"
TORCH_ASR_ENGINES = ("funasr", "anime-whisper")
_SENSEVOICE_INT8_SHA256 = "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51"
_GITHUB_ASR_RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"

SHERPA_MODELS = {
    "sensevoice-int8": {
        "display_name": "SenseVoice int8",
        "kind": "sense_voice",
        "modelscope_ids": [
            "chriscrs/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17",
            "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
        ],
        "huggingface_id": "csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17",
        "github_asset": "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2",
        "model_filename": "model.int8.onnx",
        "tokens_filename": "tokens.txt",
        "allow_patterns": ["model.int8.onnx", "tokens.txt"],
        "sha256": _SENSEVOICE_INT8_SHA256,
        "tokens_sha256": "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
        "estimated_bytes": 239_000_000,
        "min_bytes": 50_000_000,
    },
    "paraformer-zh-int8": {
        "display_name": "Paraformer zh int8",
        "kind": "paraformer",
        "modelscope_ids": [
            "pengzhendong/sherpa-onnx-paraformer-zh-small",
        ],
        "huggingface_id": "csukuangfj/sherpa-onnx-paraformer-zh-small-2024-03-09",
        "github_asset": "sherpa-onnx-paraformer-zh-small-2024-03-09.tar.bz2",
        "model_filename": "model.int8.onnx",
        "model_alternates": ["model.onnx"],
        "tokens_filename": "tokens.txt",
        "allow_patterns": ["model.int8.onnx", "model.onnx", "tokens.txt"],
        "sha256": "3ef6c19369b912f7caf3cef8e545c5ccd1a33d9d7ec792a46668dc41c4b229ec",
        "tokens_sha256": "4b2d964e18b9cf139b473003b6698fb2ed9a2a5ec55b93daa677b28f578897aa",
        "estimated_bytes": 80_000_000,
        "min_bytes": 5_000_000,
    },
}

# HuggingFace ids where the namespace differs from ModelScope
ASR_MODEL_IDS_HF = {
    "sensevoice": "FunAudioLLM/SenseVoiceSmall",
}


def asr_model_id(
    engine_type: str, hub: str = "ms", funasr_model: str | None = None
) -> str:
    """Return the repo id for an engine on the given hub ('ms' or 'hf')."""
    if engine_type == "funasr":
        return funasr_model_id(funasr_model, hub)
    if engine_type in FUNASR_LEGACY_ENGINE_ALIASES:
        return funasr_model_id(FUNASR_LEGACY_ENGINE_ALIASES[engine_type], hub)
    if hub == "hf" and engine_type in ASR_MODEL_IDS_HF:
        return ASR_MODEL_IDS_HF[engine_type]
    return ASR_MODEL_IDS[engine_type]

def normalize_sherpa_model_key(model_key: str | None) -> str:
    if model_key in SHERPA_MODELS:
        return model_key
    return DEFAULT_SHERPA_MODEL


def sherpa_profile(model_key: str | None) -> dict:
    return SHERPA_MODELS[normalize_sherpa_model_key(model_key)]


def sherpa_model_options() -> list[tuple[str, str]]:
    return [(key, profile["display_name"]) for key, profile in SHERPA_MODELS.items()]


def sherpa_display_name(model_key: str | None) -> str:
    return sherpa_profile(model_key)["display_name"]


def sherpa_model_dir(model_key: str | None = None) -> Path:
    return MODELS_DIR / "sherpa" / normalize_sherpa_model_key(model_key)


def torch_available() -> bool:
    try:
        import torch  # noqa: F401
    except Exception:
        return False
    return True


def _module_available(name: str) -> bool:
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def engine_available(engine: str | None) -> bool:
    """False when this process cannot load the engine's packages."""
    if engine_requires_torch(engine):
        return torch_available()
    if engine == "whisper":
        return _module_available("faster_whisper")
    if engine == "sherpa":
        return _module_available("sherpa_onnx")
    return bool(engine)


def engine_requires_torch(engine: str | None) -> bool:
    if engine in FUNASR_LEGACY_ENGINE_ALIASES:
        return True
    return engine in TORCH_ASR_ENGINES


def asr_cache_model(
    engine: str, settings: dict | None = None, whisper_default: str = "medium"
) -> str:
    settings = settings or {}
    resolved, funasr_model = normalize_asr_engine_selection(
        engine, settings.get("funasr_model")
    )
    if resolved == "funasr":
        return funasr_model
    if resolved == "sherpa":
        return normalize_sherpa_model_key(settings.get("sherpa_model"))
    return settings.get("whisper_model_size", whisper_default)


ASR_DISPLAY_NAMES = {
    "funasr": "FunASR",
    "sherpa": "Sherpa",
    "sensevoice": "SenseVoice Small",
    "funasr-nano": "Fun-ASR-Nano",
    "funasr-mlt-nano": "Fun-ASR-MLT-Nano",
    "whisper": "Whisper",
    "anime-whisper": "Anime-Whisper",
    "remote-whisper": "Remote-Whisper",
}

_MODEL_SIZE_BYTES = {
    "silero-vad": 2_000_000,
    "sensevoice": 940_000_000,
    "funasr-nano": 1_050_000_000,
    "funasr-mlt-nano": 1_050_000_000,
    "whisper-tiny": 78_000_000,
    "whisper-base": 148_000_000,
    "whisper-small": 488_000_000,
    "whisper-medium": 1_530_000_000,
    "whisper-large-v3": 3_100_000_000,
    "whisper-large-v3-turbo": 1_620_000_000,
    "anime-whisper": 3_100_000_000,
    "sherpa-sensevoice-int8": 239_000_000,
    "sherpa-paraformer-zh-int8": 80_000_000,
}

_WHISPER_SIZES = ["tiny", "base", "small", "medium", "large-v3", "large-v3-turbo"]
_WHISPER_REPOS = {"large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo"}


def whisper_repo(size: str) -> str:
    """HF repo id faster-whisper resolves a built-in size to."""
    return _WHISPER_REPOS.get(size, f"Systran/faster-whisper-{size}")

_CACHE_MODELS = [
    ("SenseVoice Small", "funasr", "sensevoice-small"),
    ("Fun-ASR-Nano", "funasr", "funasr-nano-2512"),
    ("Fun-ASR-MLT-Nano", "funasr", "funasr-mlt-nano-2512"),
    ("Anime-Whisper", "anime-whisper"),
]


def normalize_funasr_model_key(model_key: str | None) -> str:
    if model_key in FUNASR_MODEL_PROFILES:
        return model_key
    if model_key in FUNASR_LEGACY_ENGINE_ALIASES:
        return FUNASR_LEGACY_ENGINE_ALIASES[model_key]
    return DEFAULT_FUNASR_MODEL


def normalize_asr_engine_selection(
    engine_type: str | None, funasr_model: str | None = None
) -> tuple[str, str]:
    if engine_type in FUNASR_LEGACY_ENGINE_ALIASES:
        return "funasr", FUNASR_LEGACY_ENGINE_ALIASES[engine_type]
    return engine_type or DEFAULT_ASR_ENGINE, normalize_funasr_model_key(funasr_model)


def migrate_funasr_settings(settings: dict | None) -> dict | None:
    if not settings:
        return settings
    engine, model_key = normalize_asr_engine_selection(
        settings.get("asr_engine"), settings.get("funasr_model")
    )
    settings["asr_engine"] = engine
    if engine == "funasr":
        settings["funasr_model"] = model_key
    else:
        settings.setdefault("funasr_model", DEFAULT_FUNASR_MODEL)
    return settings


ASR_MIGRATION_VERSION = 1


def migrate_to_sherpa(settings: dict | None) -> bool:
    """One-time move of FunASR SenseVoice users to the same model on sherpa-onnx.

    Other engines have no sherpa equivalent and stay as they are. Returns True
    when the engine was switched, so the UI can tell the user once.
    """
    if not settings or settings.get("asr_migration", 0) >= ASR_MIGRATION_VERSION:
        return False
    settings["asr_migration"] = ASR_MIGRATION_VERSION
    if settings.get("asr_engine") == "funasr" and settings.get("funasr_model", DEFAULT_FUNASR_MODEL) == "sensevoice-small":
        settings["asr_engine"] = "sherpa"
        settings.setdefault("sherpa_model", DEFAULT_SHERPA_MODEL)
        return True
    return False


def funasr_profile(model_key: str | None) -> dict:
    return FUNASR_MODEL_PROFILES[normalize_funasr_model_key(model_key)]


def funasr_model_options() -> list[tuple[str, str]]:
    return [
        (key, profile["display_name"])
        for key, profile in FUNASR_MODEL_PROFILES.items()
    ]


def funasr_display_name(model_key: str | None) -> str:
    return funasr_profile(model_key)["display_name"]


def funasr_supports_padding(model_key: str | None) -> bool:
    return bool(funasr_profile(model_key).get("supports_padding"))


def funasr_model_id(model_key: str | None, hub: str = "ms") -> str:
    profile = funasr_profile(model_key)
    return profile["huggingface_id"] if hub == "hf" else profile["modelscope_id"]


def _custom_whisper_path(value) -> Path | None:
    if not value or value in _WHISPER_SIZES:
        return None
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = APP_DIR / path
    return path


def is_faster_whisper_model_dir(path) -> bool:
    """True when path looks like a CTranslate2 faster-whisper model directory."""
    if not path:
        return False
    path = Path(path)
    return (
        path.is_dir()
        and (path / "model.bin").is_file()
        and (path / "config.json").is_file()
    )


def resolve_custom_whisper_model(value) -> str | None:
    path = _custom_whisper_path(value)
    if path and is_faster_whisper_model_dir(path):
        return str(path.resolve())
    return None


def _is_builtin_whisper_cache(path: Path) -> bool:
    parts = set(path.parts)
    return any("models--" + whisper_repo(s).replace("/", "--") in parts for s in _WHISPER_SIZES)


def _hf_snapshot_name(path: Path) -> str | None:
    """Return 'org/repo' for .../models--org--repo/snapshots/<hash>."""
    if path.parent.name != "snapshots":
        return None
    repo_dir = path.parent.parent
    if not repo_dir.name.startswith("models--"):
        return None

    encoded = repo_dir.name.removeprefix("models--")
    parts = encoded.split("--", 1)
    if len(parts) != 2 or not all(parts):
        return None
    return f"{parts[0]}/{parts[1]}"


def list_local_faster_whisper_models() -> list[dict]:
    """Scan ./models for user-provided faster-whisper model directories."""
    if not MODELS_DIR.exists():
        return []

    entries = []
    name_counts = {}
    seen = set()
    try:
        model_bins = list(MODELS_DIR.rglob("model.bin"))
    except (OSError, PermissionError):
        return []

    for model_bin in model_bins:
        model_dir = model_bin.parent
        if _is_builtin_whisper_cache(model_dir):
            continue
        if not is_faster_whisper_model_dir(model_dir):
            continue
        try:
            resolved = str(model_dir.resolve())
        except OSError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)

        name = _hf_snapshot_name(model_dir) or model_dir.name
        name_counts[name] = name_counts.get(name, 0) + 1
        if name_counts[name] > 1:
            name = f"{name} ({model_dir.name[:8]})"
        entries.append({"name": name, "path": resolved})

    entries.sort(key=lambda item: item["name"].lower())
    return entries

def local_faster_whisper_display_name(path) -> str | None:
    """Return the same display name used by the local Whisper model selector."""
    resolved = resolve_custom_whisper_model(path)
    if not resolved:
        return None
    for item in list_local_faster_whisper_models():
        if item["path"] == resolved:
            return item["name"]
    return _hf_snapshot_name(Path(resolved)) or Path(resolved).name

def apply_cache_env():
    """Point all model caches to ./models/."""
    resolved = str(MODELS_DIR.resolve())
    os.environ["MODELSCOPE_CACHE"] = os.path.join(resolved, "modelscope")
    os.environ["HF_HOME"] = os.path.join(resolved, "huggingface")
    os.environ["TORCH_HOME"] = os.path.join(resolved, "torch")
    log.info(f"Cache env set: {resolved}")


def _has_silero_pkg() -> bool:
    """True when the silero-vad PyPI package (model bundled in wheel) is installed."""
    import importlib.util

    return importlib.util.find_spec("silero_vad") is not None


def silero_onnx_path() -> Path:
    return MODELS_DIR / "vad" / "silero_vad.onnx"


SILERO_ONNX_SIZE = 2327524
SILERO_ONNX_SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"


def _silero_onnx_ready(path: Path | None = None) -> bool:
    """Same Silero release (v6.2.1) as the silero-vad package, so onnx and torch scores match."""
    path = path or silero_onnx_path()
    try:
        return path.is_file() and path.stat().st_size == SILERO_ONNX_SIZE
    except OSError:
        return False


def is_silero_cached() -> bool:
    if _silero_onnx_ready():
        return True
    if _has_silero_pkg():
        return True
    torch_hub = MODELS_DIR / "torch" / "hub"
    return any(torch_hub.glob("snakers4_silero-vad*")) if torch_hub.exists() else False


def _ms_model_path(org, name):
    """Return the first existing ModelScope cache path, or the default.

    Layouts by SDK version: {org}/{name} = <=1.37 with explicit cache_dir;
    models/{org}/{name} = 1.34~1.37 env-default cache, which >=1.38 keeps
    reusing as legacy even when cache_dir is passed (dots in names written
    as ___ by old SDKs); hub trees = older SDKs; models/{org}--{name}/
    snapshots/{revision} = >=1.38 fresh cache.
    """
    ms_root = MODELS_DIR / "modelscope"
    for sub in (
        ms_root / org / name,
        ms_root / "models" / org / name,
        ms_root / "models" / org / name.replace(".", "___"),
        ms_root / "hub" / "models" / org / name,
        ms_root / "hub" / org / name,
    ):
        if sub.exists():
            return sub
    snap_root = ms_root / "models" / f"{org}--{name}" / "snapshots"
    if snap_root.is_dir():
        snaps = sorted(d for d in snap_root.iterdir() if d.is_dir())
        if snaps:
            return snaps[-1]
    return ms_root / org / name


def _hf_repo_complete(org: str, name: str, min_bytes: int = 50_000_000) -> bool:
    """True if a HuggingFace repo cache exists AND finished downloading.

    A killed/aborted download leaves snapshot entries pointing at missing blobs
    (broken symlinks) or '.incomplete' blobs; treating that as cached makes the
    model load hang. Validate a snapshot where every file resolves (stat follows
    symlinks; a broken link raises) and the resolved bytes are substantial. This
    ignores orphan '.incomplete' blobs left behind by an earlier interrupted run.
    """
    snap_root = MODELS_DIR / "huggingface" / "hub" / f"models--{org}--{name}" / "snapshots"
    if not snap_root.exists():
        return False
    for snap in snap_root.iterdir():
        if not snap.is_dir():
            continue
        total = 0
        broken = False
        for f in snap.rglob("*"):
            if f.is_dir():
                continue
            try:
                total += f.stat().st_size
            except OSError:
                broken = True
                break
        if not broken and total >= min_bytes:
            return True
    return False


def find_named(root: Path, names: list[str]) -> Path | None:
    for name in names:
        direct = root / name
        if direct.is_file():
            return direct
    if not root.exists():
        return None
    wanted = set(names)
    for path in root.rglob("*"):
        if path.is_file() and path.name in wanted:
            return path
    return None


def is_asr_cached(engine_type, model_size="medium", hub="ms") -> bool:
    if engine_type == "sherpa":
        profile = sherpa_profile(model_size)
        root = sherpa_model_dir(model_size)
        names = [profile["model_filename"], *profile.get("model_alternates", [])]
        model = find_named(root, names)
        tokens = find_named(root, [profile["tokens_filename"]])
        if model is None or tokens is None:
            return False
        try:
            return model.stat().st_size >= profile["min_bytes"] and tokens.stat().st_size > 0
        except OSError:
            return False
    if engine_type == "funasr" or engine_type in FUNASR_LEGACY_ENGINE_ALIASES:
        _, model_key = normalize_asr_engine_selection(engine_type, model_size)
        # either hub's cache counts, to avoid redundant downloads
        ms_org, ms_name = funasr_model_id(model_key, "ms").split("/")
        hf_org, hf_name = funasr_model_id(model_key, "hf").split("/")
        if not (
            _ms_model_path(ms_org, ms_name).exists()
            or _hf_repo_complete(hf_org, hf_name)
        ):
            return False
        # Nano's Qwen3-0.6B weights download separately; require them so the
        # download flow, not the deadline-bound worker, fetches them
        if funasr_profile(model_key)["family"] == "funasr-nano":
            model_dir = get_local_model_path(engine_type, hub, funasr_model=model_size)
            if not model_dir or not qwen_weights_present(model_dir):
                return False
        return True
    if engine_type == "anime-whisper":
        # HF-only; an aborted download leaves a snapshot without weights
        model_id = ASR_MODEL_IDS[engine_type]
        org, name = model_id.split("/")
        snap_root = (
            MODELS_DIR / "huggingface" / "hub" / f"models--{org}--{name}" / "snapshots"
        )
        if not snap_root.exists():
            return False
        for snap in snap_root.iterdir():
            if not snap.is_dir():
                continue
            has_weights = any(
                (snap / fn).exists()
                for fn in ("model.safetensors", "pytorch_model.bin")
            )
            has_config = (snap / "config.json").exists()
            if has_weights and has_config:
                return True
        return False
    elif engine_type == "whisper":
        if model_size not in _WHISPER_SIZES:
            return resolve_custom_whisper_model(model_size) is not None
        min_bytes = int(
            _MODEL_SIZE_BYTES.get(f"whisper-{model_size}", 50_000_000) * 0.5
        )
        return _hf_repo_complete(*whisper_repo(model_size).split("/"), min_bytes=min_bytes)
    return True


def get_missing_models(engine, model_size, hub) -> list:
    missing = []
    if not is_silero_cached():
        missing.append(
            {
                "name": "Silero VAD",
                "type": "silero-vad",
                "estimated_bytes": _MODEL_SIZE_BYTES["silero-vad"],
            }
        )
    if not is_asr_cached(engine, model_size, hub):
        if engine == "whisper" and model_size not in _WHISPER_SIZES:
            return missing
        if engine == "sherpa":
            model_key = normalize_sherpa_model_key(model_size)
            profile = sherpa_profile(model_key)
            key = f"sherpa:{model_key}"
            display = profile["display_name"]
            estimated_bytes = profile["estimated_bytes"]
        elif engine == "funasr" or engine in FUNASR_LEGACY_ENGINE_ALIASES:
            _, model_key = normalize_asr_engine_selection(engine, model_size)
            profile = funasr_profile(model_key)
            key = f"funasr:{model_key}"
            display = profile["display_name"]
            estimated_bytes = profile["estimated_bytes"]
        elif engine == "whisper":
            key = engine if engine != "whisper" else f"whisper-{model_size}"
            display = f"Whisper {model_size}"
            estimated_bytes = _MODEL_SIZE_BYTES.get(key, 0)
        else:
            key = engine
            display = ASR_DISPLAY_NAMES.get(engine, engine)
            estimated_bytes = _MODEL_SIZE_BYTES.get(key, 0)
        missing.append(
            {
                "name": display,
                "type": key,
                "estimated_bytes": estimated_bytes,
            }
        )
    return missing


def get_local_model_path(engine_type, hub="ms", funasr_model: str | None = None):
    """Return local snapshot path if model is cached, else None.

    Checks the preferred hub first, then falls back to the other hub.
    """
    if engine_type == "funasr" or engine_type in FUNASR_LEGACY_ENGINE_ALIASES:
        _, model_key = normalize_asr_engine_selection(engine_type, funasr_model)
        ms_org, ms_name = funasr_model_id(model_key, "ms").split("/")
        hf_org, hf_name = funasr_model_id(model_key, "hf").split("/")
    elif engine_type in ASR_MODEL_IDS:
        ms_org, ms_name = asr_model_id(engine_type, "ms").split("/")
        hf_org, hf_name = asr_model_id(engine_type, "hf").split("/")
    else:
        return None

    def _try_ms():
        local = _ms_model_path(ms_org, ms_name)
        return str(local) if local.exists() else None

    def _try_hf():
        snap_dir = (
            MODELS_DIR
            / "huggingface"
            / "hub"
            / f"models--{hf_org}--{hf_name}"
            / "snapshots"
        )
        if snap_dir.exists():
            snaps = sorted(snap_dir.iterdir())
            if snaps:
                return str(snaps[-1])
        return None

    if hub == "ms":
        return _try_ms() or _try_hf()
    else:
        return _try_hf() or _try_ms()


ASR_FALLBACK_ORDER = ("sherpa", "funasr", "whisper", "anime-whisper", "remote-whisper")


def choose_fallback_asr_engine(
    requested_engine: str,
    cached_engines: dict,
    cached_funasr_models=None,
) -> dict | None:
    """Settings to keep after `requested_engine` failed or was cancelled mid-download.

    `cached_engines` maps an engine name to whether is_asr_cached accepts it.
    `cached_funasr_models` lists funasr profiles that are cached, excluding the
    profile whose download just failed. The requested engine is not reused
    unless another funasr profile is available.
    """
    models = [model for model in (cached_funasr_models or []) if model]
    if requested_engine == "funasr" and models:
        return {"asr_engine": "funasr", "funasr_model": models[0]}
    for engine in ASR_FALLBACK_ORDER:
        if engine == requested_engine:
            continue
        if engine == "funasr":
            if not models and not cached_engines.get("funasr"):
                continue
            patch = {"asr_engine": "funasr"}
            if models:
                patch["funasr_model"] = models[0]
            return patch
        if cached_engines.get(engine):
            return {"asr_engine": engine}
    return None


def suggest_fallback_asr_engine(
    requested_engine: str,
    *,
    hub: str = "ms",
    whisper_model: str = "medium",
    funasr_model: str | None = None,
) -> dict | None:
    """Probe the local cache and choose an engine after a failed download."""
    configured = normalize_funasr_model_key(funasr_model)
    exclude = configured if requested_engine == "funasr" else None
    models = [
        key
        for key in FUNASR_MODEL_PROFILES
        if key != exclude and is_asr_cached("funasr", key, hub)
    ]
    cached = {
        "sherpa": any(is_asr_cached("sherpa", key, hub) for key in SHERPA_MODELS),
        "funasr": bool(models)
        or (requested_engine != "funasr" and is_asr_cached("funasr", configured, hub)),
        "whisper": is_asr_cached("whisper", whisper_model, hub),
        "anime-whisper": is_asr_cached("anime-whisper", None, hub),
        "remote-whisper": is_asr_cached("remote-whisper", "", hub),
    }
    return choose_fallback_asr_engine(
        requested_engine, cached, cached_funasr_models=models
    )


_truststore_ready = False


def ensure_download_truststore():
    """Use the OS trust store for model downloads when truststore is installed."""
    global _truststore_ready
    if _truststore_ready:
        return
    _truststore_ready = True
    try:
        import truststore

        truststore.inject_into_ssl()
        log.info("Injected system trust store via truststore")
    except Exception as exc:
        log.info(f"truststore not applied: {exc}")


def _github_release_sources(asset: str) -> list[str]:
    from local_mt import GITHUB_MIRROR_PREFIXES

    origin = f"{_GITHUB_ASR_RELEASE}{asset}"
    return [f"{prefix}{origin}" for prefix in GITHUB_MIRROR_PREFIXES]


def _silero_onnx_sources() -> list[str]:
    from local_mt import GITHUB_MIRROR_PREFIXES

    origins = [
        "https://github.com/snakers4/silero-vad/raw/v6.2.1/src/silero_vad/data/silero_vad.onnx",
        "https://cdn.jsdelivr.net/gh/snakers4/silero-vad@v6.2.1/src/silero_vad/data/silero_vad.onnx",
        f"{_GITHUB_ASR_RELEASE}silero_vad.onnx",
    ]
    sources = []
    for origin in origins:
        for prefix in GITHUB_MIRROR_PREFIXES:
            sources.append(f"{prefix}{origin}")
    return sources


def _download_silero_onnx(proxy: str) -> None:
    dest = silero_onnx_path()
    if _silero_onnx_ready(dest):
        return
    from local_mt import download

    dest.parent.mkdir(parents=True, exist_ok=True)
    if _has_silero_pkg():
        import importlib.util
        import shutil

        bundled = Path(importlib.util.find_spec("silero_vad").origin).parent / "data" / "silero_vad.onnx"
        if bundled.is_file() and bundled.stat().st_size == SILERO_ONNX_SIZE:
            shutil.copyfile(bundled, dest)
            return
    download(_silero_onnx_sources(), dest, sha256=SILERO_ONNX_SHA256, size=SILERO_ONNX_SIZE,
             proxy=proxy, first_connect_timeout=8)
    if not _silero_onnx_ready(dest):
        raise RuntimeError(f"Silero ONNX download is incomplete: {dest}")
    log.info("Silero VAD ONNX downloaded: %s", dest)


def download_silero(proxy: str = "system"):
    ensure_download_truststore()
    try:
        _download_silero_onnx(proxy)
    except Exception:
        if _silero_onnx_ready() or _has_silero_pkg():
            log.warning("Silero ONNX download failed; keeping the existing VAD", exc_info=True)
        else:
            raise
    if _silero_onnx_ready() or _has_silero_pkg():
        return
    if not torch_available():
        raise RuntimeError("Silero VAD ONNX is missing and torch is not installed")
    import torch

    log.info("Downloading Silero VAD...")
    with _proxy_env(proxy):
        try:
            model, _ = torch.hub.load(
                repo_or_dir="snakers4/silero-vad:master",
                model="silero_vad",
                trust_repo=True,
            )
        except Exception as exc:
            if "CERTIFICATE_VERIFY" not in str(exc):
                raise
            log.warning("SSL strict verification failed, retrying with relaxed flags")
            model, _ = _load_silero_relaxed_ssl()
    del model
    log.info("Silero VAD downloaded")


def _load_silero_relaxed_ssl():
    # Python 3.13 enables VERIFY_X509_STRICT by default, rejecting certificates
    # without an Authority Key Identifier (common behind SSL-inspecting proxies).
    import ssl

    import torch

    strict = getattr(ssl, "VERIFY_X509_STRICT", 0)
    original = ssl._create_default_https_context

    def relaxed_context(*args, **kwargs):
        ctx = ssl.create_default_context(*args, **kwargs)
        ctx.verify_flags &= ~strict
        return ctx

    ssl._create_default_https_context = relaxed_context
    try:
        return torch.hub.load(
            repo_or_dir="snakers4/silero-vad:master",
            model="silero_vad",
            trust_repo=True,
            force_reload=True,
        )
    finally:
        ssl._create_default_https_context = original


def qwen_weights_present(model_dir) -> bool:
    """Whether a nano model's embedded Qwen3-0.6B weights are in place.

    Nano repos ship the Qwen3-0.6B config but not its weights. A variant without
    the subdir needs no Qwen weights, so absence of the subdir counts as present.
    """
    qwen_dir = Path(model_dir) / "Qwen3-0.6B"
    if not qwen_dir.is_dir():
        return True
    return any(f.suffix in (".safetensors", ".bin") for f in qwen_dir.iterdir())


def ensure_qwen_weights(model_dir, hub: str = "ms") -> None:
    """Fetch Qwen3-0.6B weights into a nano model's embedded subdir (one-time).

    Kept off the ASR worker startup path: its 180s ready timeout would otherwise
    kill the process mid-download on slow links.
    """
    if qwen_weights_present(model_dir):
        return
    qwen_dir = Path(model_dir) / "Qwen3-0.6B"
    log.info("Downloading Qwen3-0.6B weights (one-time)...")
    if hub == "hf":
        hf_snapshot("Qwen/Qwen3-0.6B", local_dir=str(qwen_dir), ignore_patterns=["*.gguf"])
    else:
        from modelscope import snapshot_download

        snapshot_download("Qwen/Qwen3-0.6B", local_dir=str(qwen_dir), ignore_patterns=["*.gguf"])
    log.info("Qwen3-0.6B weights downloaded")


HF_ENDPOINTS = ("https://huggingface.co", "https://hf-mirror.com")


def _probe_endpoint(endpoint: str, timeout: float) -> bool:
    import httpx

    try:
        r = httpx.head(f"{endpoint}/api/models/Systran/faster-whisper-tiny", timeout=timeout)
        return 200 <= r.status_code < 300
    except httpx.HTTPError:
        return False


def pick_hf_endpoint(timeout: float = 3.0, probe=None) -> str:
    """HF_ENDPOINT override, else the first reachable of huggingface.co / hf-mirror.com."""
    override = os.environ.get("HF_ENDPOINT")
    if override:
        return override.rstrip("/")
    probe = probe or _probe_endpoint
    for ep in HF_ENDPOINTS:
        if probe(ep, timeout):
            return ep
    return HF_ENDPOINTS[-1]


def hf_snapshot(repo_id: str, probe=None, download=None, **kwargs):
    """snapshot_download with an explicit endpoint; retries once on the mirror."""
    if download is None:
        from huggingface_hub import snapshot_download as download
    endpoint = pick_hf_endpoint(probe=probe)
    log.info(f"HuggingFace endpoint: {endpoint}")
    try:
        return download(repo_id=repo_id, endpoint=endpoint, **kwargs)
    except Exception as exc:
        mirror = HF_ENDPOINTS[-1]
        if endpoint == mirror or os.environ.get("HF_ENDPOINT"):
            raise
        log.warning(f"{endpoint} failed ({exc}); retrying via {mirror}")
        return download(repo_id=repo_id, endpoint=mirror, **kwargs)


def _extract_archive(archive: Path, dest: Path) -> None:
    import shutil
    import tarfile

    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    mode = "r:bz2" if archive.name.endswith(".bz2") else "r:*"
    with tarfile.open(archive, mode) as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            name = member.name.replace("\\", "/")
            if name.startswith("/") or ".." in name.split("/"):
                continue
            target = (dest / name).resolve()
            if target != root and root not in target.parents:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source = tar.extractfile(member)
            if source is None:
                continue
            with target.open("wb") as handle:
                shutil.copyfileobj(source, handle)


def _finalize_sherpa_dir(dest: Path, profile: dict) -> None:
    import shutil

    from local_mt import sha256_file

    names = [profile["model_filename"], *profile.get("model_alternates", [])]
    model = find_named(dest, names)
    tokens = find_named(dest, [profile["tokens_filename"]])
    if model is None or tokens is None:
        raise FileNotFoundError(f"incomplete sherpa download in {dest}")
    canonical_tokens = dest / profile["tokens_filename"]
    if tokens.resolve() != canonical_tokens.resolve():
        shutil.copy2(tokens, canonical_tokens)
    kept = model
    if model.name != profile["model_filename"] and profile["model_filename"] not in profile.get(
        "model_alternates", []
    ):
        canonical = dest / profile["model_filename"]
        if model.resolve() != canonical.resolve():
            shutil.copy2(model, canonical)
            kept = canonical
    for path, sha in ((kept, profile.get("sha256")), (canonical_tokens, profile.get("tokens_sha256"))):
        if sha and sha256_file(path).lower() != sha.lower():
            path.unlink(missing_ok=True)
            raise RuntimeError(f"sha256 mismatch for {path.name}")


def _sherpa_from_hf(profile: dict, dest: Path) -> None:
    hf_snapshot(
        profile["huggingface_id"],
        local_dir=str(dest),
        allow_patterns=profile["allow_patterns"],
    )


def _sherpa_modelscope_http(model_id: str, profile: dict, dest: Path, proxy: str) -> None:
    from local_mt import download

    dest.mkdir(parents=True, exist_ok=True)
    files = ((profile["model_filename"], profile.get("sha256")), (profile["tokens_filename"], profile.get("tokens_sha256")))
    for name, sha in files:
        sources = [
            f"https://www.modelscope.cn/models/{model_id}/resolve/master/{name}",
            f"https://modelscope.cn/models/{model_id}/resolve/master/{name}",
        ]
        download(sources, dest / name, sha256=sha, proxy=proxy, first_connect_timeout=8)


def _sherpa_from_modelscope(profile: dict, dest: Path, proxy: str) -> None:
    last: Exception | None = None
    for model_id in profile["modelscope_ids"]:
        try:
            try:
                from modelscope import snapshot_download
            except Exception:
                _sherpa_modelscope_http(model_id, profile, dest, proxy)
            else:
                try:
                    snapshot_download(
                        model_id,
                        local_dir=str(dest),
                        allow_patterns=profile["allow_patterns"],
                    )
                except TypeError:
                    snapshot_download(model_id, local_dir=str(dest))
            return
        except Exception as exc:
            last = exc
            log.warning("ModelScope %s failed: %s", model_id, exc)
    if last is None:
        raise RuntimeError("no ModelScope id for sherpa model")
    raise last


def _sherpa_from_github(profile: dict, dest: Path, proxy: str) -> None:
    from local_mt import download

    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / profile["github_asset"]
    download(
        _github_release_sources(profile["github_asset"]),
        archive,
        proxy=proxy,
        first_connect_timeout=8,
    )
    try:
        _extract_archive(archive, dest)
    finally:
        archive.unlink(missing_ok=True)


def download_sherpa(model_key: str | None, hub: str = "ms", proxy: str = "system") -> str:
    model_key = normalize_sherpa_model_key(model_key)
    profile = sherpa_profile(model_key)
    dest = sherpa_model_dir(model_key)
    if is_asr_cached("sherpa", model_key, hub):
        return str(dest)
    errors = []
    steps = ["ms", "hf", "github"] if hub != "hf" else ["hf", "ms", "github"]
    for step in steps:
        try:
            if step == "ms":
                _sherpa_from_modelscope(profile, dest, proxy)
            elif step == "hf":
                _sherpa_from_hf(profile, dest)
            else:
                _sherpa_from_github(profile, dest, proxy)
            _finalize_sherpa_dir(dest, profile)
            if is_asr_cached("sherpa", model_key, hub):
                (dest / "source.txt").write_text(step, encoding="utf-8")
                log.info("Sherpa model ready: %s via %s", model_key, step)
                return str(dest)
        except Exception as exc:
            log.warning("sherpa %s via %s failed: %s", model_key, step, exc)
            errors.append(f"{step}: {exc}")
    raise RuntimeError(f"Sherpa model {model_key} download failed: {'; '.join(errors)}")


def download_asr(engine, model_size="medium", hub="ms", proxy="system", cancel=None):
    """Download an ASR model; with `cancel`, run in a child process that is killed when it is set."""
    if cancel is not None:
        import download_worker

        download_worker.run(engine, model_size, hub, proxy, cancel)
        return
    _download_asr(engine, model_size, hub, proxy)


def _download_asr(engine, model_size, hub, proxy):
    ensure_download_truststore()
    resolved = str(MODELS_DIR.resolve())
    ms_cache = os.path.join(resolved, "modelscope")
    hf_cache = os.path.join(resolved, "huggingface", "hub")
    with _proxy_env(proxy):
        if engine == "sherpa":
            download_sherpa(model_size, hub=hub, proxy=proxy)
        elif engine == "funasr" or engine in FUNASR_LEGACY_ENGINE_ALIASES:
            _, model_key = normalize_asr_engine_selection(engine, model_size)
            if hub == "ms":
                from modelscope import snapshot_download

                model_id = funasr_model_id(model_key, "ms")
                log.info(f"Downloading {model_id} from ModelScope...")
                snapshot_download(model_id=model_id, cache_dir=ms_cache)
            else:
                model_id = funasr_model_id(model_key, "hf")
                log.info(f"Downloading {model_id} from HuggingFace...")
                hf_snapshot(model_id, cache_dir=hf_cache)
            funasr_dir = get_local_model_path("funasr", hub=hub, funasr_model=model_key)
            neutralize_funasr_requirements(funasr_dir)
            if funasr_dir and funasr_profile(model_key)["family"] == "funasr-nano":
                ensure_qwen_weights(funasr_dir, hub=hub)
        elif engine == "anime-whisper":
            # HF-only
            model_id = ASR_MODEL_IDS[engine]
            log.info(f"Downloading {model_id} from HuggingFace...")
            hf_snapshot(model_id, cache_dir=hf_cache)
        elif engine == "whisper":
            if model_size not in _WHISPER_SIZES:
                raise ValueError(f"Invalid local faster-whisper model: {model_size}")
            model_id = whisper_repo(model_size)
            log.info(f"Downloading {model_id} from HuggingFace...")
            hf_snapshot(model_id, cache_dir=hf_cache)
    log.info(f"ASR model downloaded: {engine}")


def neutralize_funasr_requirements(model_dir) -> None:
    """Skip FunASR's load-time `pip install -r requirements.txt`.

    With trust_remote_code=True, FunASR detects requirements.txt in the model
    dir and runs pip in a subprocess whose output is swallowed (PIPE). On a slow
    or proxy-blocked PyPI this hangs indefinitely with no log output, and it can
    pull heavy unused deps (e.g. gradio). All real deps already live in the venv,
    so rename the file out of the way to make the check miss.
    """
    if not model_dir:
        return
    req = Path(model_dir) / "requirements.txt"
    if req.exists():
        try:
            req.replace(req.with_name("requirements.txt.bundled"))
            log.info(f"Skipped FunASR requirements install: {req}")
        except OSError as exc:
            log.warning(f"Failed to neutralize {req}: {exc}")


def dir_size(path) -> int:
    total = 0
    try:
        for f in Path(path).rglob("*"):
            if f.is_file():
                total += f.stat().st_size
    except (OSError, PermissionError):
        pass
    return total


def format_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024**2:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024**3:
        return f"{size_bytes / (1024**2):.1f} MB"
    else:
        return f"{size_bytes / (1024**3):.2f} GB"


def _storage_root(path: Path) -> Path:
    if path.parent.name == "snapshots":
        return path.parent.parent
    return path


def _in_use_key(settings: dict) -> tuple:
    engine, funasr_model = normalize_asr_engine_selection(
        settings.get("asr_engine", DEFAULT_ASR_ENGINE), settings.get("funasr_model")
    )
    if engine == "funasr":
        return ("funasr", normalize_funasr_model_key(funasr_model))
    if engine == "sherpa":
        return ("sherpa", normalize_sherpa_model_key(settings.get("sherpa_model")))
    if engine == "whisper":
        size = settings.get("whisper_model_size", "medium")
        local = resolve_custom_whisper_model(size)
        return ("whisper-local", local) if local else ("whisper", size)
    return (engine, None)


def scan_storage(settings: dict | None = None) -> list[dict]:
    """Cached models under MODELS_DIR with in-use and duplicate flags.

    Each entry: name, path (deletable root), kind, key, hub, in_use, duplicate.
    A model cached from both hubs keeps the copy matching the current hub;
    the other copy is flagged duplicate.
    """
    from local_mt import llm_dir

    settings = settings or {}
    hub = settings.get("hub", "ms")
    current = _in_use_key(settings)
    hf_base = MODELS_DIR / "huggingface" / "hub"
    torch_base = MODELS_DIR / "torch" / "hub"
    entries = []

    for entry in _CACHE_MODELS:
        name, engine = entry[0], entry[1]
        model_key = entry[2] if len(entry) == 3 else None
        key = (engine, model_key)
        copies = {}
        ms_org, ms_model = asr_model_id(engine, "ms", model_key).split("/")
        ms_path = _ms_model_path(ms_org, ms_model)
        if ms_path.exists():
            copies["ms"] = _storage_root(ms_path)
        hf_org, hf_model = asr_model_id(engine, "hf", model_key).split("/")
        hf_path = hf_base / f"models--{hf_org}--{hf_model}"
        if hf_path.exists():
            copies["hf"] = hf_path
        keep = hub if hub in copies else next(iter(copies), None)
        for h, path in copies.items():
            entries.append({
                "name": name, "path": path, "kind": "asr", "key": key, "hub": h,
                "in_use": key == current and h == keep,
                "duplicate": len(copies) > 1 and h != keep,
            })

    for size in _WHISPER_SIZES:
        hf_path = hf_base / ("models--" + whisper_repo(size).replace("/", "--"))
        if hf_path.exists() and is_asr_cached("whisper", size, "hf"):
            entries.append({
                "name": f"Whisper {size}", "path": hf_path, "kind": "asr", "key": ("whisper", size),
                "hub": "hf", "in_use": current == ("whisper", size), "duplicate": False,
            })

    for item in list_local_faster_whisper_models():
        entries.append({
            "name": f"Whisper: {item['name']}", "path": Path(item["path"]), "kind": "asr",
            "key": ("whisper-local", item["path"]), "hub": "local",
            "in_use": current == ("whisper-local", item["path"]), "duplicate": False,
        })

    for model_key, profile in SHERPA_MODELS.items():
        root = sherpa_model_dir(model_key)
        if root.is_dir() and is_asr_cached("sherpa", model_key):
            source = "local"
            marker = root / "source.txt"
            if marker.is_file():
                source = marker.read_text(encoding="utf-8").strip() or "local"
            entries.append({
                "name": profile["display_name"],
                "path": root,
                "kind": "asr",
                "key": ("sherpa", model_key),
                "hub": source,
                "in_use": current == ("sherpa", model_key),
                "duplicate": False,
            })

    onnx_vad = silero_onnx_path()
    if _silero_onnx_ready(onnx_vad):
        entries.append({
            "name": "Silero VAD",
            "path": onnx_vad.parent,
            "kind": "vad",
            "key": ("silero-onnx", None),
            "hub": "onnx",
            "in_use": True,
            "duplicate": False,
        })

    if torch_base.exists():
        for d in sorted(torch_base.glob("snakers4_silero-vad*")):
            if d.is_dir():
                entries.append({
                    "name": "Silero VAD", "path": d, "kind": "vad", "key": ("silero", None),
                    "hub": "torch", "in_use": not _silero_onnx_ready(), "duplicate": False,
                })
                break

    models = settings.get("models") or []
    active = settings.get("active_model", 0)
    local_active = models[active].get("local") if 0 <= active < len(models) else None
    llm = llm_dir()
    for d in sorted((llm / "gguf").glob("*")) if (llm / "gguf").is_dir() else []:
        if d.is_dir() and any(d.glob("*.gguf")):
            entries.append({
                "name": f"LLM: {d.name}", "path": d, "kind": "llm", "key": ("llm", d.name),
                "hub": "local", "in_use": d.name == local_active, "duplicate": False,
            })
    if (llm / "bin").is_dir() and any((llm / "bin").iterdir()):
        entries.append({
            "name": "llama.cpp", "path": llm / "bin", "kind": "llm", "key": ("llm", "server"),
            "hub": "local", "in_use": bool(local_active), "duplicate": False,
        })

    import asr_runtime

    whisper_active = settings.get("asr_engine") == "whisper"
    on_gpu = str(settings.get("asr_device", "")).startswith("cuda")
    for pack, name in (("whisper", "faster-whisper"), ("cuda", "CUDA (cuBLAS, cuDNN)")):
        if asr_runtime.installed(pack):
            entries.append({
                "name": name, "path": asr_runtime.pack_dir(pack), "kind": "runtime", "key": ("runtime", pack),
                "hub": "PyPI", "in_use": whisper_active and (pack == "whisper" or on_gpu), "duplicate": False,
            })

    return entries


def delete_storage_entry(entry: dict) -> None:
    import shutil

    path = Path(entry["path"]).resolve()
    root = MODELS_DIR.resolve()
    if root not in path.parents:
        raise ValueError(f"refusing to delete outside models dir: {path}")
    shutil.rmtree(path)
    log.info(f"Deleted model cache: {path}")
