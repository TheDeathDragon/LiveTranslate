"""Install layout for a Velopack build.

Velopack replaces the ``current`` folder on every update, so writable files
(models, logs, transcripts, settings) live in the sibling ``data`` directory.
Read-only files shipped with the app come from ``bundle_dir()``. In a dev
checkout every helper resolves to the repo directory.
"""

import sys
from pathlib import Path

_DATA_DIR_NAME = "data"
_CURRENT_DIR_NAME = "current"


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def bundle_dir() -> Path:
    """Directory that holds config.yaml, i18n, and the PyInstaller payload."""
    if is_frozen():
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def install_root() -> Path | None:
    """Velopack root (parent of ``current``) when running from an install."""
    if not is_frozen():
        return None
    exe_dir = Path(sys.executable).resolve().parent
    if exe_dir.name.lower() == _CURRENT_DIR_NAME:
        return exe_dir.parent
    return exe_dir


def app_data_dir() -> Path:
    """Writable root that survives Velopack replacing ``current``."""
    if is_frozen():
        root = install_root()
        path = (root if root is not None else Path(sys.executable).resolve().parent) / _DATA_DIR_NAME
    else:
        path = Path(__file__).resolve().parent
    path.mkdir(parents=True, exist_ok=True)
    return path


def models_dir() -> Path:
    path = app_data_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def logs_dir() -> Path:
    path = app_data_dir() / "logs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def transcripts_dir() -> Path:
    path = app_data_dir() / "transcripts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def settings_path() -> Path:
    return app_data_dir() / "user_settings.json"


def app_version() -> str:
    """Packed version from ``release-id.txt`` beside the exe; empty in a dev checkout."""
    if not is_frozen():
        return ""
    try:
        return (Path(sys.executable).resolve().parent / "release-id.txt").read_text("ascii").strip()
    except OSError:
        return ""


def uninstaller() -> Path | None:
    """Velopack ``Update.exe`` of this install, or None outside one."""
    root = install_root()
    if root is None or Path(sys.executable).resolve().parent.name.lower() != _CURRENT_DIR_NAME:
        return None
    exe = root / "Update.exe"
    return exe if exe.is_file() else None
