# Packaging and releases

LiveTranslate ships as a [Velopack](https://velopack.io) installer built from a
PyInstaller onedir. The package is torch-free (`requirements-min.txt`); the
PyTorch engines (FunASR, Anime-Whisper) are hidden when their packages are
missing, and faster-whisper is downloaded on demand into
`<models>\runtime` by `asr_runtime.py` when Whisper is first selected.

## Release

Push a tag `vX.Y.Z` (or run the Release workflow by hand with a version).
`.github/workflows/release.yml` then:

1. downloads the previous release from GitHub so `vpk` can build a delta package,
2. runs `packaging/build_velopack.ps1 -Version X.Y.Z`,
3. uploads `Setup.exe`, the portable zip, the full and delta `.nupkg` files and
   `releases.stable.json` to a GitHub Release named `LiveTranslate X.Y.Z`.

Add a `## <date>` section to `i18n/CHANGELOG_zh.md` and `i18n/CHANGELOG_en.md`
before tagging. The newest section of each becomes the release notes shown in
the in-app update dialog.

## Code signing

[SignPath Foundation](https://signpath.org) signs two files, each with its own request:
`LiveTranslate.exe` before `vpk pack` and `Setup.exe` after it. Third-party DLLs and
Velopack's `Update.exe` stay unsigned. The artifact configurations in
`packaging/signpath/` are copies of the `app` and `setup` configurations in the
SignPath project; change both together.

- Secret `SIGNPATH_API_TOKEN`: API token of the SignPath CI user.
- Variable `SIGNPATH_POLICY`: `release-signing` to sign tagged releases. While it is
  unset, releases are built unsigned. Each request waits up to 3 hours for approval.
- Test run: `gh workflow run release.yml --ref <branch> -f version=1.0.3 -f test_sign=true`
  signs with the test certificate and publishes nothing.

## Local build

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build_velopack.ps1 -Version 1.0.0
```

Requires `uv` and the .NET 8 SDK. Everything stays under `.tmp\`: the build venv
(Python 3.12 from uv), PyInstaller output in `.tmp\dist`, `vpk` in `.tmp\tools`
and packages in `.tmp\releases`. Options:

- `-DeltaVersion 1.0.1` packs a second version from the same onedir, which
  produces a delta package for update testing.
- `-PackOnly` skips PyInstaller and repacks the existing onedir.
- `-BuildOnly` stops after PyInstaller, so the exe can be signed before `-PackOnly`.
- `-Shortcuts None` packs without Desktop/Start menu shortcuts (local install tests).

The script also renders `.tmp\icon\app.ico` and `splash.png` with
`packaging/make_icon.py` and writes the release notes with
`changelog.release_notes()`.

## Install layout

```text
%LocalAppData%\LiveTranslate\Update.exe
%LocalAppData%\LiveTranslate\current\LiveTranslate.exe   replaced on update
%LocalAppData%\LiveTranslate\data\models
%LocalAppData%\LiveTranslate\data\logs
%LocalAppData%\LiveTranslate\data\transcripts
%LocalAppData%\LiveTranslate\data\user_settings.json
%LocalAppData%\LiveTranslate\packages
```

`paths.py` maps every writable path to `data`, which survives updates. A dev
checkout is not frozen, so the same helpers return the repo directory.
`current\release-id.txt` holds the packed version (`paths.app_version()`).

## Updates

`main.py` calls `updater.bootstrap()` first (also from the PyInstaller runtime
hook `pyi_rth_freeze.py`) so spawned ASR workers return at `freeze_support`.
Settings > System > Check for updates uses `updater.check_for_update()` and
`download_and_apply()`; both are no-ops outside a Velopack install.

- `LIVETRANS_UPDATE_URL`: an `http(s)` feed or a local folder of
  `releases.{channel}.json` instead of GitHub (useful with `.tmp\releases`).
- `LIVETRANS_GITHUB_TOKEN`: token for the GitHub feed.
- `LiveTranslate.exe --check-update` prints the pending version and whether a
  delta or the full package will be used; `--apply-update` installs it.

Velopack falls back to the full package when no delta chain from the installed
version exists or the deltas are larger than the full package.

## Uninstall

Windows Settings > Apps, or Settings > System > Uninstall in the app, runs
`Update.exe uninstall`. It removes the shortcuts, the registry entry and the
whole `%LocalAppData%\LiveTranslate` folder including `data`. Only Velopack's
own log, `%LocalAppData%\velopack\velopack_LiveTranslate.log`, remains.

Install test without touching `%LocalAppData%`:

```powershell
.tmp\releases\LiveTranslate-stable-Setup.exe --silent --installto .tmp\install
.tmp\install\Update.exe uninstall --silent
```
