"""Velopack update check. No-ops when this process is not a Velopack install."""

import multiprocessing
import os
import sys
import threading
from dataclasses import dataclass
from typing import Callable

GITHUB_REPO_URL = "https://github.com/TheDeathDragon/LiveTranslate"
_DEFAULT_CHANNEL = "stable"

ProgressCallback = Callable[..., None]

_bootstrapped = False
_EXIT_DELAY = 2.0


@dataclass
class UpdateInfo:
    version: str
    channel: str
    size: int = 0
    notes_markdown: str = ""
    filename: str = ""
    raw: object | None = None


def bootstrap() -> None:
    """Start Velopack before any other app code.

    ``main.py`` should call this as the first statement inside
    ``if __name__ == "__main__":`` and then call ``main()``.
    ``freeze_support`` stays first so a PyInstaller spawn worker exits here
    instead of opening another GUI. Safe to call twice.
    The frozen build also calls this from ``packaging/pyi_rth_freeze.py``.
    """
    global _bootstrapped
    multiprocessing.freeze_support()
    if _bootstrapped:
        return
    _bootstrapped = True
    try:
        import velopack
    except ImportError:
        return
    velopack.App().run()


def _not_installed(exc: BaseException) -> bool:
    if "notinstalled" in type(exc).__name__.lower():
        return True
    text = str(exc).lower()
    return (
        "not installed" in text
        or "not properly installed" in text
        or "auto-locate app manifest" in text
    )


def _github_token() -> str | None:
    token = os.environ.get("LIVETRANS_GITHUB_TOKEN", "").strip()
    return token or None


def update_url() -> str | None:
    """Local folder or http(s) feed. Unset means GitHub releases."""
    value = os.environ.get("LIVETRANS_UPDATE_URL", "").strip()
    return value or None


def _update_source(velopack):
    url = update_url()
    if not url:
        return velopack.GithubSource(GITHUB_REPO_URL, _github_token(), False)
    if url.lower().startswith(("http://", "https://")):
        return velopack.HttpSource(url)
    return url


def _open_manager(channel: str):
    try:
        import velopack
    except ImportError:
        return None
    options = velopack.UpdateOptions(
        AllowVersionDowngrade=True,
        MaximumDeltasBeforeFallback=10,
        ExplicitChannel=channel or None,
    )
    source = _update_source(velopack)
    try:
        return velopack.UpdateManager(source, options)
    except Exception as exc:
        if _not_installed(exc):
            return None
        raise


def check_for_update(channel: str = _DEFAULT_CHANNEL) -> UpdateInfo | None:
    """Return the pending release, or None when there is nothing to install.

    Returns None when Velopack is missing or this run was not installed by it
    (a dev checkout, or a PyInstaller folder that Setup.exe has not installed).
    Network and package errors propagate.
    """
    manager = _open_manager(channel)
    if manager is None:
        return None
    try:
        found = manager.check_for_updates()
    except Exception as exc:
        if _not_installed(exc):
            return None
        raise
    if found is None:
        return None
    asset = found.TargetFullRelease
    return UpdateInfo(
        version=str(asset.Version),
        channel=channel,
        size=int(asset.Size or 0),
        notes_markdown=str(asset.NotesMarkdown or ""),
        filename=str(asset.FileName or ""),
        raw=found,
    )


def update_plan(info: UpdateInfo) -> str:
    """``delta <files>`` when Velopack will patch, else ``full <nupkg>``.

    A finished delta update still leaves a reconstructed full nupkg in
    ``packages``. This line is the choice made before that download.
    """
    raw = info.raw
    names: list[str] = []
    base = ""
    if raw is not None:
        base_asset = getattr(raw, "BaseRelease", None)
        if base_asset is not None:
            base = str(getattr(base_asset, "FileName", "") or "")
        deltas = getattr(raw, "DeltasToTarget", None) or []
        for item in deltas:
            name = str(getattr(item, "FileName", "") or "")
            if name:
                names.append(name)
    if names:
        text = "delta " + ",".join(names)
        if base:
            text += " base " + base
        return text
    if info.filename:
        return "full " + info.filename
    return "full"


def handle_cli(argv: list[str] | None = None) -> bool:
    """Hidden installer test flags. True when this process should exit."""
    args = sys.argv if argv is None else argv
    check = "--check-update" in args
    apply = "--apply-update" in args
    if not check and not apply:
        return False
    info = check_for_update()
    print(info.version if info else "none", flush=True)
    if info is not None:
        print(update_plan(info), flush=True)
    if apply and info is not None:
        download_and_apply(info)
    return True


def _exit_process() -> None:
    os._exit(0)


def _release_process_for_updater() -> threading.Event:
    # Update.exe applies only after this pid exits. The restart call does not
    # return, and it does not end the process, so the two sides wait forever.
    cancel = threading.Event()

    def _exit():
        if not cancel.wait(_EXIT_DELAY):
            _exit_process()

    threading.Thread(target=_exit, daemon=True).start()
    return cancel


def download_update(info: UpdateInfo | None, progress: ProgressCallback | None = None) -> bool:
    """Download ``info`` into the packages folder. False when there is nothing to do."""
    if info is None or info.raw is None:
        return False
    manager = _open_manager(info.channel)
    if manager is None:
        return False
    manager.download_updates(info.raw, progress)
    return True


def apply_update(info: UpdateInfo) -> None:
    """Hand a downloaded ``info`` to Update.exe and end this process.

    Stop child processes first: they can hold files Update.exe replaces.
    Raises, and keeps the process alive, when the handover fails.
    """
    manager = _open_manager(info.channel)
    if manager is None:
        raise RuntimeError("not a Velopack install")
    cancel = _release_process_for_updater()
    try:
        manager.apply_updates_and_restart(info.raw)
    except BaseException:
        cancel.set()
        raise
    _exit_process()


def download_and_apply(info: UpdateInfo | None, progress: ProgressCallback | None = None) -> bool:
    """Download ``info`` and restart into it. False when there is nothing to do."""
    if not download_update(info, progress):
        return False
    apply_update(info)
    return True
