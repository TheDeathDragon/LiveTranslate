# Contributing

Thanks for helping with LiveTranslate. Bug reports, fixes and small focused features are welcome. For larger changes, open an issue first so we can agree on the approach.

## Development setup

Windows 10/11, Git and [uv](https://docs.astral.sh/uv/) are required.

```powershell
git clone https://github.com/TheDeathDragon/LiveTranslate.git
cd LiveTranslate
uv venv .venv --python 3.12
uv pip install -r requirements.txt
uv pip install --no-deps -r requirements-ui.txt
uv pip install pytest ruff
.venv\Scripts\python.exe main.py
```

The Fluent UI packages must be installed with `--no-deps`; otherwise they pull in the full `PySide6` package with WebEngine. PyTorch is optional and only needed for the FunASR and Anime-Whisper engines.

Settings, models and logs live in the repository folder in a source checkout (`user_settings.json`, `models/`, `logs/`); all are gitignored.

## Tests and lint

```powershell
$env:QT_QPA_PLATFORM = "offscreen"; .venv\Scripts\python.exe -m pytest -q tests
.venv\Scripts\python.exe -m ruff check --select F,E,W --ignore E501,E402 *.py tests/*.py
```

Both must pass before a PR is merged. Add or update tests in `tests/` for behavior you change.

## Guidelines

- Keep changes focused; one topic per PR.
- UI text goes through `i18n/en.yaml` and `i18n/zh.yaml`; add every new key to both.
- UI copy is short and plain ASCII: no emoji, arrows, bullets or ellipsis characters.
- Keep comments rare and in English, only where the code is not self-explanatory.
- User-visible changes get a line in `i18n/CHANGELOG_en.md` and `i18n/CHANGELOG_zh.md`.
- Never commit API keys, `user_settings.json`, logs or downloaded models.

## Commits and pull requests

- Commit subjects are a short one-line summary in the imperative ("Fix overlay flicker on resize"); no body needed.
- Describe what changed and how you tested it in the PR. Include screenshots for UI changes.
- Link the issue the PR fixes (`Fixes #123`).

Releases are built from `vX.Y.Z` tags by the maintainer; see [packaging/README.md](packaging/README.md).

By contributing you agree that your contributions are licensed under the [MIT License](LICENSE).
