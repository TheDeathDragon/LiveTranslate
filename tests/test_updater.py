import sys
from pathlib import Path

import pytest

import paths
import updater


def test_dev_data_dir_is_the_repo_root():
    assert paths.is_frozen() is False
    assert paths.app_data_dir() == Path(paths.__file__).resolve().parent
    assert paths.bundle_dir() == paths.app_data_dir()
    assert paths.install_root() is None
    assert paths.settings_path().name == "user_settings.json"


def test_frozen_install_keeps_data_outside_current(tmp_path, monkeypatch):
    root = tmp_path / "LiveTranslate"
    exe = root / "current" / "LiveTranslate.exe"
    exe.parent.mkdir(parents=True)
    exe.write_bytes(b"")
    meipass = exe.parent / "_internal"
    meipass.mkdir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe))
    monkeypatch.setattr(sys, "_MEIPASS", str(meipass), raising=False)

    assert paths.is_frozen() is True
    assert paths.install_root() == root
    assert paths.app_data_dir() == root / "data"
    assert paths.models_dir() == root / "data" / "models"
    assert paths.logs_dir() == root / "data" / "logs"
    assert paths.transcripts_dir() == root / "data" / "transcripts"
    assert paths.settings_path() == root / "data" / "user_settings.json"
    assert paths.bundle_dir() == meipass
    assert (root / "data" / "models").is_dir()


def test_frozen_onedir_keeps_data_next_to_the_exe(tmp_path, monkeypatch):
    exe_dir = tmp_path / "LiveTranslate"
    exe = exe_dir / "LiveTranslate.exe"
    exe_dir.mkdir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe))
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)

    assert paths.install_root() == exe_dir
    assert paths.app_data_dir() == exe_dir / "data"
    assert paths.bundle_dir() == exe_dir


def test_not_installed_matches_velopack_error_text():
    exc = RuntimeError(
        "Cannot perform this operation in an application which is not installed."
    )
    manifest = RuntimeError(
        "This application is not properly installed: Could not auto-locate app manifest"
    )
    assert updater._not_installed(exc) is True
    assert updater._not_installed(manifest) is True
    assert updater._not_installed(RuntimeError("connection refused")) is False

    class NotInstalledError(Exception):
        pass

    assert updater._not_installed(NotInstalledError("nope")) is True


def test_check_for_update_returns_none_when_not_installed(monkeypatch):
    monkeypatch.setattr(updater, "_open_manager", lambda channel: None)
    assert updater.check_for_update() is None
    assert updater.download_and_apply(updater.UpdateInfo("1.0.0", "stable"), None) is False


def test_check_for_update_maps_release_fields(monkeypatch):
    class Asset:
        Version = "1.2.3"
        Size = 42
        NotesMarkdown = "hello"
        FileName = "LiveTranslate-1.2.3-full.nupkg"
        PackageId = "LiveTranslate"

    class Raw:
        TargetFullRelease = Asset()
        IsDowngrade = False

    class Manager:
        def check_for_updates(self):
            return Raw()

    seen = {}

    def open_manager(channel):
        seen["channel"] = channel
        return Manager()

    monkeypatch.setattr(updater, "_open_manager", open_manager)
    info = updater.check_for_update("beta")
    assert seen["channel"] == "beta"
    assert info is not None
    assert info.version == "1.2.3"
    assert info.channel == "beta"
    assert info.size == 42
    assert info.notes_markdown == "hello"
    assert info.filename.endswith(".nupkg")
    assert info.raw is not None


def test_check_for_update_none_when_feed_is_empty(monkeypatch):
    class Manager:
        def check_for_updates(self):
            return None

    monkeypatch.setattr(updater, "_open_manager", lambda channel: Manager())
    assert updater.check_for_update() is None


def test_check_for_update_swallows_not_installed_from_check(monkeypatch):
    class Manager:
        def check_for_updates(self):
            raise RuntimeError("application which is not installed")

    monkeypatch.setattr(updater, "_open_manager", lambda channel: Manager())
    assert updater.check_for_update() is None


def test_check_for_update_reraises_other_errors(monkeypatch):
    class Manager:
        def check_for_updates(self):
            raise RuntimeError("network down")

    monkeypatch.setattr(updater, "_open_manager", lambda channel: Manager())
    with pytest.raises(RuntimeError, match="network down"):
        updater.check_for_update()


def test_download_and_apply_uses_the_same_channel(monkeypatch):
    calls = []

    class Manager:
        def download_updates(self, raw, progress=None):
            calls.append(("download", raw, progress))

        def apply_updates_and_restart(self, raw):
            calls.append(("apply", raw))

    monkeypatch.setattr(updater, "_open_manager", lambda channel: Manager() if channel == "stable" else None)
    monkeypatch.setattr(updater, "_release_process_for_updater", lambda: calls.append("release"))
    monkeypatch.setattr(updater, "_exit_process", lambda: calls.append("exit"))
    info = updater.UpdateInfo("9.9.9", "stable", raw=object())
    assert updater.download_and_apply(info, progress=lambda pct: None) is True
    assert calls[0][0] == "download"
    assert calls[0][1] is info.raw
    assert calls[1] == "release"
    assert calls[2] == ("apply", info.raw)
    assert calls[3] == "exit"


def test_open_manager_returns_none_for_dev_install(monkeypatch):
    class UpdateOptions:
        def __init__(self, AllowVersionDowngrade, MaximumDeltasBeforeFallback, ExplicitChannel=None):
            self.channel = ExplicitChannel

    class GithubSource:
        def __init__(self, repo_url, access_token=None, prerelease=False):
            self.repo_url = repo_url

    class UpdateManager:
        def __init__(self, source, options):
            raise RuntimeError("Cannot perform this operation in an application which is not installed.")

    class App:
        def run(self):
            raise AssertionError("run should not be called")

    fake = type("velopack", (), {})()
    fake.UpdateOptions = UpdateOptions
    fake.GithubSource = GithubSource
    fake.UpdateManager = UpdateManager
    fake.App = App
    monkeypatch.setitem(sys.modules, "velopack", fake)
    monkeypatch.delenv("LIVETRANS_GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("LIVETRANS_UPDATE_URL", raising=False)
    assert updater._open_manager("stable") is None


def _fake_velopack(monkeypatch, seen):
    class UpdateOptions:
        def __init__(self, AllowVersionDowngrade, MaximumDeltasBeforeFallback, ExplicitChannel=None):
            self.channel = ExplicitChannel

    class GithubSource:
        def __init__(self, repo_url, access_token=None, prerelease=False):
            seen["github"] = repo_url

    class HttpSource:
        def __init__(self, url, options=None):
            seen["http"] = url

    class UpdateManager:
        def __init__(self, source, options):
            seen["source"] = source

    fake = type("velopack", (), {})()
    fake.UpdateOptions = UpdateOptions
    fake.GithubSource = GithubSource
    fake.HttpSource = HttpSource
    fake.UpdateManager = UpdateManager
    monkeypatch.setitem(sys.modules, "velopack", fake)
    monkeypatch.delenv("LIVETRANS_GITHUB_TOKEN", raising=False)


def test_update_url_http_uses_http_source(monkeypatch):
    seen = {}
    _fake_velopack(monkeypatch, seen)
    monkeypatch.setenv("LIVETRANS_UPDATE_URL", "https://mirror.example/releases")
    assert updater._open_manager("stable") is not None
    assert seen["http"] == "https://mirror.example/releases"
    assert seen["source"] is not None
    assert "github" not in seen


def test_update_url_local_folder_is_the_file_source(monkeypatch):
    seen = {}
    _fake_velopack(monkeypatch, seen)
    monkeypatch.setenv("LIVETRANS_UPDATE_URL", r"H:\feeds\releases")
    assert updater._open_manager("stable") is not None
    assert seen["source"] == r"H:\feeds\releases"
    assert "http" not in seen
    assert "github" not in seen


def test_handle_cli_prints_pending_version(monkeypatch, capsys):
    monkeypatch.setattr(
        updater,
        "check_for_update",
        lambda channel="stable": updater.UpdateInfo("1.0.1", channel),
    )
    assert updater.handle_cli(["LiveTranslate.exe", "--check-update"]) is True
    assert capsys.readouterr().out.strip() == "1.0.1"


def test_handle_cli_apply_downloads_when_a_release_exists(monkeypatch, capsys):
    info = updater.UpdateInfo("1.0.1", "stable", raw=object())
    monkeypatch.setattr(updater, "check_for_update", lambda channel="stable": info)
    applied = {}
    monkeypatch.setattr(updater, "download_and_apply", lambda found, progress=None: applied.setdefault("info", found))
    assert updater.handle_cli(["LiveTranslate.exe", "--apply-update"]) is True
    assert applied["info"] is info
    assert capsys.readouterr().out.strip() == "1.0.1"


def test_handle_cli_ignores_a_normal_launch():
    assert updater.handle_cli(["LiveTranslate.exe"]) is False


def test_bootstrap_is_a_noop_without_velopack(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "velopack":
            raise ImportError("velopack is not installed")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(updater, "_bootstrapped", False)
    monkeypatch.setattr(builtins, "__import__", guarded)
    updater.bootstrap()
    updater.bootstrap()
    assert updater._bootstrapped is True
