"""Install layout for a Velopack build.

Velopack replaces ``%LocalAppData%\\LiveTranslate\\current`` on every update.
Writable files (models, logs, transcripts, settings) belong in the sibling
``data`` directory, which the installer does not replace.

Read-only files shipped inside the PyInstaller folder stay on ``bundle_dir()``.
Nothing in the running app calls these helpers yet. Switch these sites when
wiring the frozen layout:

- ``model_manager.py`` ``APP_DIR`` / ``MODELS_DIR`` and ``_custom_whisper_path``
  (relative model paths and the cache root) -> ``models_dir()`` / ``app_data_dir()``
- ``main.py`` ``setup_logging`` logs directory -> ``logs_dir()``
- ``main.py`` transcript writer directory -> ``transcripts_dir()``
- ``control_panel.py`` ``SETTINGS_FILE`` -> ``settings_path()``
- ``control_panel.py`` ``_open_transcripts_folder`` -> ``transcripts_dir()``
- ``main.py`` ``load_config`` -> ``bundle_dir() / "config.yaml"``
- ``i18n.py`` ``_dir`` -> ``bundle_dir() / "i18n"``
- ``dialogs.py`` ``_I18N_DIR`` -> ``bundle_dir() / "i18n"``
- ``subtitle_settings.py`` ``_PROJECT_DIR`` (relative background images) -> ``bundle_dir()``
- ``subtitle_window.py`` ``_resolve_image_path`` -> ``bundle_dir()``

``asr_funasr_nano.py`` keeps ``funasr_nano`` beside the module via ``__file__``;
PyInstaller collects that package, so it does not need ``app_data_dir()``.
"""

import sys
from pathlib import Path

APP_ID = "LiveTranslate"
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
