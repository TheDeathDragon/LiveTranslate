# Velopack packaging

Windows installer and delta updates for the PyInstaller onedir build. ASR models,
logs, transcripts, and `user_settings.json` are not inside the package. See
`paths.py` for the writable directory and the call sites that still use
`Path(__file__).parent`.

`main.py` is not wired yet. The frozen runtime hook
`packaging/pyi_rth_freeze.py` calls `updater.bootstrap()`. The source entry
should do the same as the first statement under `__main__`, before `main()`:

```python
if __name__ == "__main__":
    from updater import bootstrap
    bootstrap()
    main()
```

`bootstrap()` calls `multiprocessing.freeze_support()` and then `velopack.App().run()`.
Spawned ASR workers hit `freeze_support` and exit before Velopack or the GUI.
A dev run with no `velopack` package, and a run that Velopack did not install,
both return immediately. `check_for_update()` and `download_and_apply()` return
`None` / `False` in that case.

## Docs

- Python quick start (PyInstaller `--onedir`, `velopack.App().run()`, `UpdateManager`): https://docs.velopack.io/getting-started/python
- Python API (`GithubSource`, `UpdateManager`, `UpdateOptions`, `UpdateInfo`), package `velopack` 1.2.161: https://docs.velopack.io/reference/py
- `vpk pack` flags (`--packId`, `--packVersion`, `--packDir`, `--mainExe`, `--channel`, `--delta`): https://docs.velopack.io/reference/cli/content/vpk-windows
- Channels (`releases.{channel}.json`, default channel name is `win`): https://docs.velopack.io/packaging/channels
- Switching channels (`UpdateOptions.ExplicitChannel`): https://docs.velopack.io/integrating/switching-channels
- Delta packages (automatic when the previous release is in `--outputDir`; modes `BestSpeed`, `BestSize`, `None`; one file must be under 2 GB): https://docs.velopack.io/packaging/deltas
- GitHub Releases (`vpk download github`, `vpk upload github`, `GithubSource`): https://docs.velopack.io/distributing/self-hosting
- Files that must live outside `current`: https://docs.velopack.io/integrating/preserved-files

## What gets installed

`vpk pack --channel stable` produces a Setup exe, a portable bundle, a full
`.nupkg`, and `releases.stable.json`. The installer layout is:

```text
%LocalAppData%\LiveTranslate\current\LiveTranslate.exe
%LocalAppData%\LiveTranslate\data\models
%LocalAppData%\LiveTranslate\data\logs
%LocalAppData%\LiveTranslate\data\transcripts
%LocalAppData%\LiveTranslate\data\user_settings.json
%LocalAppData%\LiveTranslate\packages
```

`current` is replaced on update. `paths.app_data_dir()` returns the `data`
sibling when the exe lives in `current`, and `<exe dir>\data` for an unpacked
onedir that has not been installed. `paths.bundle_dir()` is `sys._MEIPASS`
(PyInstaller 6 puts `config.yaml` and `i18n\` there).

Torch stays inside the onedir. Velopack has no second package layer: `vpk pack`
has no layer or sidecar flag, and every shipped file is in the one nupkg.
Unchanged files (the CUDA DLLs) are what the delta is for. The largest torch
binary in this venv, `torch\lib\torch_cuda.dll`, is about 991 MB, under the
2 GB zstd limit, so it can be delta-compressed. This build packs the CUDA
torch already installed in the project venv (`torch 2.10.0+cu126`), not a CPU
wheel.

## Commands

From the repo root, in PowerShell. Caches and tool installs stay under the repo.

```powershell
$env:UV_CACHE_DIR = "$PWD\.uv-cache"
$env:PIP_CACHE_DIR = "$PWD\.pip-cache"
$env:TEMP = "$PWD\.tmp\temp"
$env:TMP = "$env:TEMP"
$env:NUGET_PACKAGES = "$PWD\.tmp\nuget"
$env:DOTNET_CLI_HOME = "$PWD\.tmp\dotnet"

dotnet tool install vpk --tool-path .tmp\tools --version 1.2.161

powershell -ExecutionPolicy Bypass -File packaging\build_velopack.ps1 -Version 0.1.0 -DeltaVersion 0.1.1 -Channel stable -Launch
```

The script installs `pyinstaller` and `velopack==1.2.161` into `.tmp\pydeps`
with `pip --target` (it does not modify the shared `.venv`), runs PyInstaller
with output in `.tmp\dist`, and packs `.tmp\dist\LiveTranslate` twice.
`-DeltaVersion` writes `_internal\delta-marker.txt` between the two packs so
the second `vpk pack` emits a delta next to the full nupkgs in `.tmp\releases`.

Publish later (draft unless `--publish`):

```powershell
.\.tmp\tools\vpk.exe download github --repoUrl https://github.com/TheDeathDragon/LiveTranslate --channel stable --outputDir .tmp\releases
.\.tmp\tools\vpk.exe pack --packId LiveTranslate --packVersion <version> --packDir .tmp\dist\LiveTranslate --mainExe LiveTranslate.exe --channel stable --runtime win-x64 --outputDir .tmp\releases
.\.tmp\tools\vpk.exe upload github --repoUrl https://github.com/TheDeathDragon/LiveTranslate --token <token> --channel stable --outputDir .tmp\releases --tag v<version>
```

Runtime check, once `main.py` calls `bootstrap()` and the process was installed
by that feed:

```python
from updater import check_for_update, download_and_apply

info = check_for_update("stable")
if info:
    download_and_apply(info, progress=lambda percent: None)
```

`check_for_update` passes `ExplicitChannel` and allows a downgrade so a build
packed as `stable` can move to `beta` and back. Set `LIVETRANS_GITHUB_TOKEN`
when the GitHub release feed needs authentication. Set `LIVETRANS_UPDATE_URL`
to an `http(s)` feed or a local folder of `releases.{channel}.json` to skip
GitHub (a mirror, or a `.tmp\releases` directory during a local update test).
`LiveTranslate.exe --check-update` prints the pending version, or `none`, and
exits. `--apply-update` downloads that release and restarts.

## Measured sizes

Filled in after a local `build_velopack.ps1` run. Until that run is recorded,
treat the table as empty.

| Artifact | Size | Time |
| --- | --- | --- |
| PyInstaller onedir | pending | pending |
| full nupkg | pending | pending |
| delta nupkg | pending | pending |
| Setup / portable | pending | |
| launch | pending | |
