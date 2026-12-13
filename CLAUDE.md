# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

LiveTranslate is a real-time audio translation system for video players on Windows. It captures system audio via WASAPI loopback, runs speech recognition, and translates via LLM APIs, displaying results in a transparent overlay.

## Running

```bash
uv venv .venv --python 3.12
uv pip install -r requirements.txt
uv pip install --no-deps -r requirements-ui.txt
.venv/Scripts/python.exe main.py
```

Tests: `QT_QPA_PLATFORM=offscreen python -m pytest -q tests`. Lint: `python -m ruff check --select F,E,W --ignore E501,E402 *.py tests/*.py`. E402 is intentionally ignored because `main.py` requires torch before PySide6.

CI: `.github/workflows/ci.yml` (push to main, pull requests) runs that lint, pytest and `tests/ui_sweep.py` on windows-latest with the torch-free set (`requirements-min.txt` + `--no-deps requirements-ui.txt`), so tests must not need network, downloaded models, `user_settings.json`, audio devices, a GPU or torch.

Releases: push a `vX.Y.Z` tag; `.github/workflows/release.yml` runs `packaging/build_velopack.ps1` and uploads the Velopack installer, portable zip and update feed to GitHub Releases (see `packaging/README.md`).

## Architecture

The pipeline runs in a background thread: **Audio Capture (32ms chunks) -> VAD -> ASR -> Translation (async) -> Overlay**

```
main.py (LiveTranslateApp)
  |-- model_manager.py     Centralized model detection, download, cache utils
  |-- download_worker.py   Runs a hub model download in a spawned child so cancel/quit can terminate it mid-file
  |-- audio_capture.py     WASAPI loopback via pyaudiowpatch, auto-reconnects on device change
  |-- vad_processor.py     Silero VAD / energy-based / disabled modes, progressive silence + backtrack split
  |-- asr_client.py        Main-process ASR worker manager (spawn, Pipe IPC, timeouts)
  |-- asr_worker.py        ASR subprocess entrypoint; loads and owns one backend/model
  |-- asr_sherpa.py        sherpa-onnx SenseVoice int8 backend (default, torch-free), token timestamps as result["words"]
  |-- local_agreement.py   LocalAgreement-2 hypothesis buffer for incremental ASR (pure logic)
  |-- web_subtitles.py     OBS browser source: stdlib HTTP + SSE subtitle page
  |-- subtitle_layout.py   Long-text layout options shared by the subtitle window and the OBS page (no Qt)
  |-- asr_engine.py        faster-whisper (Whisper) backend
  |-- asr_runtime.py       On-demand Whisper runtime (PyPI wheels, CUDA libs) for the torch-free build, GPU detection
  |-- asr_funasr.py        Unified FunASR engine, dispatches to model-family adapters
  |-- asr_sensevoice.py    FunASR SenseVoice backend (better for Japanese)
  |-- asr_funasr_nano.py   FunASR Nano backend
  |-- asr_anime_whisper.py Anime-Whisper backend (litagin/anime-whisper, ja anime/galgame)
  |-- translator.py        OpenAI-compatible API client, streaming, JSON schema, context history
  |-- subtitle_overlay.py  Custom-painted transparent overlay (chip + icon header, Fluent menus, status footer)
  |-- subtitle_window.py   Standalone subtitle window for OBS capture (outlined text, animations)
  |-- subtitle_settings.py Subtitle window settings UI (grid layout, text line editor)
  |-- control_panel.py     Fluent settings window (FluentWindow pages built from ui_kit Rows)
  |-- ui_kit.py            Shared Fluent building blocks (Page, Row, combo, SwatchRow, FluentDialog, message)
  |-- frame_clock.py       Sets Qt's global animation timer to the screen refresh rate (default is fixed at 16ms)
  |-- theme.py             App theme/accent + overlay color schemes (dark/light tokens)
  |-- dialogs.py           Setup wizard, model download/load dialogs, ModelEditDialog
  |-- benchmark.py         Translation benchmark (BENCH_SENTENCES, run_benchmark())
  |-- log_window.py        Real-time log viewer
  |-- tray_menu.py         Fluent tray icon menu (TrayIcon: signals out, setters in, left click toggles the overlay)
  |-- local_mt.py          One-click llama.cpp backend: resumable multi-source download, LocalServer
  |-- anki.py              AnkiConnect client (add word/sentence cards from the overlay)
  |-- transcript_writer.py Transcript history: SQLite store + live TXT/SRT/CSV files, export rendering
  |-- transcript_view.py   History window (sessions, search, export, delete)
  |-- updater.py           Velopack update check (no-op outside a Velopack install)
  |-- paths.py             Frozen-install layout helpers (data dir survives updates), app_version, uninstaller
  |-- changelog.py         CHANGELOG parsing, themed HTML, per-language release notes for vpk
  |-- app_icon.py          App icon drawing, .ico and installer splash writers
```

### Threading / Process Model

- **Main thread**: Qt event loop (all UI)
- **Capture thread**: `_capture_loop` in `LiveTranslateApp` reads audio and runs VAD
- **ASR queue thread**: `_asr_loop` drains VAD segments and calls `ASRClient.transcribe()`
- **ASR worker process**: `asr_worker.py` owns the concrete ASR backend/model and runs inference over `multiprocessing.Pipe`
- **ASR loading**: `_switch_asr_engine()` stops the current worker, then starts the target worker in a background thread; if target loading fails, it restarts the previous worker from its saved config
- Cross-thread UI updates use **Qt signals** (e.g., `add_message_signal`, `update_translation_signal`)
- ASR readiness tracked by `_asr_ready` flag; pipeline drops segments while no ready worker exists

### Configuration

- `config.yaml` - Base configuration (audio, ASR, translation defaults)
- `user_settings.json` - Runtime settings persisted by control panel (models, VAD params, ASR engine choice). Takes priority over config.yaml on load.

### Model Config

Each model in `user_settings.json` has: `name`, `api_base`, `api_key`, `model`, `proxy` ("none"/"system"/custom URL), and optional per-model flags:

- `no_system_role` (bool): Merges system prompt into user message for APIs that reject system role (e.g. Qwen-MT)
- `thinking_style` (str, default "auto"): How to disable reasoning for thinking models — providers use incompatible request shapes (issue #38). Values: `auto` (heuristic: DeepSeek/GLM/Volcano Ark/Zhipu endpoints → nested style; official OpenAI/Azure endpoints → `openai` for GPT-5.1+ ids, `minimal` for original gpt-5/-mini/-nano, nothing for gpt-4.x, o-series and `*-chat-*`; xAI/Anthropic → send nothing, they reject unknown params; otherwise Qwen style), `deepseek` (`{"thinking": {"type": "disabled"}}`), `qwen` (`{"enable_thinking": false}`), `vllm` (`{"chat_template_kwargs": {"enable_thinking": false}}`), `openai` (`{"reasoning_effort": "none"}`), `minimal` (`{"reasoning_effort": "minimal"}`), `off` (send nothing — non-thinking models, LM Studio, Ollama /v1). Legacy `no_think: false` migrates to `off`; `translator.resolve_thinking_style()`/`thinking_disable_body()` are the single source of truth. An empty completion with completion_tokens > 0 logs a "thinking burned the budget" warning. DeepSeek V4 models think by default, so `off` on the official DeepSeek endpoint still reasons
- Official OpenAI/Azure endpoints get `max_completion_tokens` instead of the deprecated `max_tokens`, and `temperature` is dropped for original gpt-5 and o-series ids (they reject it) unless set in `overrides`
- `migrate_deepseek_models()` runs at startup: official DeepSeek entries on the retired `deepseek-chat`/`deepseek-reasoner` ids move to `deepseek-flash` with `thinking_style` `auto`
- `streaming` (bool, default True): Per-model streaming toggle; streaming mode yields partial text via `translate_iter()` generator
- `json_response` (bool, default False): Uses `response_format={"type": "json_schema"}` with schema `{"t": "string"}` for structured output; mutually exclusive with streaming UI display
- `context_turns` (int, default 0): Number of recent (source, translation) pairs to include as multi-turn context in messages
- `input_price`/`output_price` (float, per 1M tokens): Token pricing for cost estimation displayed in MonitorBar
- `overrides` (dict, optional): Per-request OpenAI chat-completion params that override defaults — supported keys `temperature`, `top_p`, `max_tokens`, `frequency_penalty`, `presence_penalty`, `seed`. Only keys present in the dict are sent; absent keys fall back to constructor defaults (temperature/max_tokens) or are omitted entirely (others)
- `extra_body` (dict, optional): Provider-specific params (e.g. `thinking`, `thinking_budget`, `reasoning_effort`) merged into the request's `extra_body`. Explicit values override the automatic `no_think` parameter
- Proxy handling: `proxy="none"` uses `httpx.Client(trust_env=False)` to bypass system proxy; `proxy="system"` uses default httpx behavior (env vars)
- `Translator._build_request_kwargs()` is the single assembly point — it injects `overrides`, merges `extra_body` with `no_think`, and stamps `response_format` for `json_response`. All three code paths (`_translate_sync`, `_translate_streaming`, streaming `translate_iter`) go through it
- ModelEditDialog "Advanced Parameters" group uses `[Override] checkbox + value widget` pattern — unchecked rows don't write to the `overrides` dict, preserving backward-compat. `extra_body` is a multi-line JSON text field validated on OK
- Editing the active model in ModelEditDialog triggers `model_changed` signal to immediately apply changes

### Subtitle Window (subtitle_window.py)

Standalone transparent window for OBS capture, separate from the main overlay:
- `SubtitleWindow`: Frameless, transparent, middle-click draggable, auto-hides after timeout, default position (100, 100)
- `_SubtitleTextWidget`: QPainterPath-based outlined text rendering per line, with automatic word-wrap and entry/exit animations
- Text rendered to cached QPixmap; animations only blit the cached image (no per-frame path rendering)
- Each line has independent font, color, outline, alignment, animation settings
- Wrapping: `wrap_text()` uses Qt's UAX #14 `QTextBoundaryFinder` plus CJK kinsoku (`_NO_START`/`_NO_END`), Korean breaks only at spaces; 800 ms after the text stops changing `balance_lines()` re-wraps once if the last line is a short orphan
- Long-text layout (window settings `layout_mode` wrap/ellipsis/shrink/rollup, `max_lines` 0-4 with 0 = no limit, `overflow_keep` tail/head, `fixed_height`, `grow` up/center/down; `subtitle_layout.layout_options()` normalizes, `LAYOUT_PRESETS` are what the settings combo applies). Saved settings without `layout_mode` get `_LEGACY_LAYOUT` (no limit, height follows text, center anchor) in `_merge_settings`; new installs default to wrap, 2 lines, fixed height, grow up. Fixed height reserves `max_lines` and never resizes the native window; auto height anchors on the grow side (no drift) and delays shrinking 1 s. Rollup keeps per-line history and animates the `roll` offset. The settings page shows `_SubtitlePreview`, an embedded `SubtitleWindow(embedded=True)` scaled to the page and fed sample lines while visible. The OBS page follows the same options
- `desired_height()` returns height based on wrapped line count (never 0), preventing window collapse when empty
- In auto-height mode the window height animates (150ms OutCubic) when the line count changes, anchored on the grow side
- Animation order: exit animation → height change → entry animation
- A line animates only when the set of sentence ids it shows changes and the new text is not a growth of the old one; streaming partials and tentative updates replace text in place, coalesced by a 60ms refresh timer (a new sentence, settings and clear render at once). Updates during an exit animation only replace the pending text
- Settings UI in `subtitle_settings.py`: grid layout, text lines as list with double-click edit dialog

### UI Stack

- PySide6-Essentials 6.12 (no WebEngine) + PySide6-Fluent-Widgets 1.11.3 + PySideSix-Frameless-Window. The Fluent packages are installed with `--no-deps -r requirements-ui.txt` because they depend on the full `PySide6` meta package (which pulls WebEngine).
- `theme.py`: app theme (`theme_mode` system/light/dark + `accent_color` from `ACCENTS`) applied via `apply_app_theme()` (qfluentwidgets `setTheme`/`setThemeColor` + Fusion `QPalette` for plain widgets). Overlay colors come from `SCHEMES` (12 schemes incl. high_contrast, sepia and flexoki, each with dark and light palettes of tokens bg/header/text/dim/meta/accent/ok/warn/tok/cost/error; `RETIRED_SCHEMES` maps removed ones; older overlay messages fade only down to `theme.fade_limit` contrast 4.5 text / 3.0 original) plus a `custom` scheme built from the style's color keys. `overlay_tokens(style)` is the single source for overlay colors; `migrate_style()` maps the old `preset` key to `scheme`/`overlay_mode`. The overlay mode is independent of the app theme (overlay defaults to dark).
- `frame_clock.py`: Qt's animation timer ticks every 16 ms (about 60 fps) and PySide6 does not bind it. `frame_clock.install()` (called in `main.py` after the theme) sets the GUI thread's `QUnifiedTimer::setTimingInterval` through the Qt6Core export to the highest screen refresh rate (60-360 Hz), so every QPropertyAnimation, including qfluentwidgets', runs at that rate with normal `Running` state; it re-applies on screen add/remove and also lifts qfluentwidgets' hard-coded 60 fps `SmoothScroll` timer. If the private symbol is missing it logs and keeps 16 ms. Plain `anim.start()` is enough for new animations.
- `ui_kit.py`: `Page` (scrollable settings page with `section()`), `Row` (SettingCard-style row: title, optional desc, controls on the right), `combo(items, current)` with `(data, text)` tuples, `SwatchRow` accent picker, `FluentDialog` (frameless QDialog with the panel's title bar: icon, title, close only; themed body; `body` layout and `add_buttons()` footer bar) and `message(parent, title, text, ok)` in place of QMessageBox. New settings UI and standalone dialogs should be built from these; confirmations inside the panel use qfluentwidgets `MessageBox`/`MessageBoxBase` overlays, and `LogWindow` is a `FluentWidget`.
- UI copy rules: terse labels, no explanatory paragraphs, no special Unicode symbols (checkmarks, arrows, ellipsis char, bullets, emoji) in UI text; use FluentIcon or plain ASCII (`->`, `...`).

### Control Panel (control_panel.py)

`ControlPanel(FluentWindow)` with pages General (languages + model cards), Recognition (engine rows shown per engine, audio, VAD, timing, incremental ASR), Translation (prompt preset, custom prompt persisted as `custom_prompt`, timeout, subtitle stability), Appearance (app theme, accent, overlay scheme/mode/opacity/radius/fonts, custom colors only for the custom scheme), Subtitle window (embeds `SubtitleSettingsWidget`), Tools (benchmark), System (UI language, hub, transcripts, model storage list, changelog).

- Public API used by `main.py`/tray: `set_asr_language`, `set_target_language`, `set_active_model(index, emit=True)`, `set_asr_engine(engine, funasr_model=None)`, `update_settings(dict)`, `update_subtitle_settings`, `get_settings`, `get_active_model`. Do not poke private widgets from outside. `quit_requested(after)` asks main's `on_quit` to shut down normally (stop pipeline, ASR worker, llama-server, OBS server, release the instance) and then call `after()`; update handover, Uninstall and "Delete all models & exit" use it.
- Audio devices are enumerated the first time the Recognition page opens (`_load_devices`); until then the combos hold only the saved device. `main.py` shows the overlay (with saved style/languages/models) before building the panel.
- Auto-save: every control calls `_auto_save()` (300ms debounce) -> `_apply_settings()` -> `settings_changed`; `_loading` guards programmatic updates. Prompt text uses a 600ms debounce. Floats are `round(..., 2)` on save. `on_quit` first calls `overlay.flush_pending()` (pending position save) and `panel.flush_pending()` (subtitle, prompt and auto-save debounces, saved with the panel's signals blocked).
- Model storage is fixed at `paths.models_dir()` (`./models/` in a checkout, `<root>/data/models` when installed); `model_manager.apply_cache_env()` points ModelScope/HF/Torch caches there at `main.py` import, before `import torch`.

### Overlay UI (subtitle_overlay.py)

Custom-painted frameless window (rounded background painted in `paintEvent` from overlay tokens and `bg_opacity`/`header_opacity`/`border_radius`).
- Header: language/model chip (`_Chip`, opens a Fluent `CheckableMenu` with source/target submenus and model list) + icon buttons (run/pause, subtitle window, settings, more, hide). Header is the drag area; double-click toggles compact mode.
- Messages (`ChatMessage`): `_WrapLabel` plain-text labels (heightForWidth cache, color via palette so fades/intro do not relayout); new messages fade in from the background color and auto-scroll is a coalesced 220ms animation. Translation first in large text, original below in smaller dim text; timestamp/language/latency only on hover (not in compact). Older messages fade (`_FADE`). Text wrapped in `[...]` renders in the error color without brackets. Same-language messages show the original as the main line.
- Footer `MonitorBar`: level meter, ASR device, ASR/TL/token counts and cost; CPU/RAM/GPU in its tooltip.
- Options `topmost`, `click_through`, `auto_scroll`, `taskbar` via `set_option(name, value)` / `option(name)`; changes emit `option_toggled(name, value)` (tray menu syncs through this). Click-through toggles Win32 `WS_EX_TRANSPARENT` per cursor position so the header stays clickable.
- Menus are qfluentwidgets `RoundMenu`/`CheckableMenu` built with `_menu`/`_action`/`_submenu` helpers.
- Thread-safe API (signals): `add_message`, `update_translation`, `update_streaming`, `update_monitor`, `update_stats`, `update_asr_device`, `clear`; plus `set_models`, `set_source_language`, `set_target_language`, `set_running`, `set_subtitle_checked`, `set_mode`, `apply_style`, `export_text(mode)`.
- Position persistence: 500ms debounce on move/resize emits `position_changed`; main saves `overlay_x/y/w/h`.

### Local Translation Models (local_mt.py)

- Control panel General page "Local model" button opens `_LocalModelDialog`: picks a model from `local_mt.MODELS` (Hy-MT3 1.8B default, Hy-MT3 7B, HY-MT1.5, GalTransl, Sakura 14B v2.0 ja->zh; urls built by `_mirrors()`), `install()` downloads llama.cpp (`vulkan` if a GPU is present, else `cpu`; GitHub with gh-proxy.com/ghproxy.net fallbacks) and the GGUF (ModelScope/hf-mirror/HF) into `models/llm/`, sha256-verified, then appends `local_mt.model_entry()` to `models`.
- Local model entries carry `local: <model_id>` plus a per-model `system_prompt` (sent as user text via `no_system_role`) and sampling in `overrides`/`extra_body`. `ModelEditDialog` drops unknown keys, so `_edit_model` re-adds `local`/`system_prompt`.
- `LiveTranslateApp._on_model_changed` starts `LocalServer` in a thread for local entries (free port, `/health` wait) and calls `_apply_model` with the runtime `api_base`; switching to a cloud model stops the server. `_model_gen` drops stale starts. The server is in a kill-on-close Job Object so it dies with the app.
- `scan_storage` lists `models/llm/gguf/<id>` and `models/llm/bin` (kind `llm`).

### Torch-free default (sherpa-onnx)

- Default engine is `sherpa` (SenseVoice int8, ~228 MB, CPU). `requirements-min.txt` is the torch-free set used for packaging; `torch` is imported in `main.py` only if present, and torch-only engines (`funasr`, `anime-whisper`) are hidden when it is missing.
- Silero VAD uses ONNX (`models/vad/silero_vad.onnx`, pinned to v6.2.1 by size/sha256 so scores equal the torch package; copied from the installed `silero_vad` package when available), else torch, else energy mode.
- `migrate_to_sherpa()` runs once (`asr_migration` flag): FunASR SenseVoice users move to sherpa (same model); other engines are untouched. The overlay shows a one-time notice.
- Whisper on demand (`asr_runtime.py`): faster-whisper needs no torch, only CTranslate2 + tokenizers. Selecting Whisper without it opens `_WhisperRuntimeDialog`, which detects NVIDIA GPUs through `nvcuda.dll` (`detect_nvidia`, cached) and `recommend()`s CUDA (driver >= 12.0, compute capability >= 5.0; model by VRAM: >= 6 GB large-v3-turbo, >= 3 GB medium, else small) or CPU (small). `install()` downloads pinned PyPI wheels (Tsinghua/Aliyun mirrors first when hub is `ms`, sha256-verified via `local_mt.download`) into `<MODELS_DIR>/runtime/` (`whisper/` packages, `cuda/bin/` cuBLAS 12.8 + cuDNN 9.10 DLLs, ~1.7 GB on disk) and records versions in `manifest.json`; bumping a pack `version` forces a reinstall. `activate()` (main at import, worker in `_load_engine`) appends `whisper/` to `sys.path` and adds `cuda/bin` to the DLL dirs and PATH. `ASREngine` stubs `av` (only used to decode files) and falls back to a supported compute type. Packs show in the storage list (kind `runtime`).
- `ASRClient` spawns the worker with `sys.modules["__main__"]` temporarily set to `asr_worker`, so the child does not re-import `main.py` (torch + Qt). Worker RSS for sherpa is ~340 MB.

### LocalAgreement (incremental ASR)

`asr_stabilization` = `agreement` (default) or `legacy`. Each interim pass inserts the hypothesis into `HypothesisBuffer`; only the prefix agreed by two consecutive passes is confirmed, and confirmed complete sentences are sent to translation. The confirmed prefix is stripped by text first (SenseVoice timestamps jitter between passes); time-based skipping and n-gram echo removal are fallbacks (a lone CJK char never counts as echo). With timestamps the VAD buffer is trimmed at the last committed token, else proportionally. Unconfirmed text is shown via `overlay.update_tentative()` and a tentative subtitle-window line (realtime mode only).

### OBS browser source

`web_subtitles.SubtitleServer` (127.0.0.1:7355 by default, optional LAN bind) serves `/`, `/events` (SSE) and `/state`. Style comes from the subtitle window settings (`main.apply_obs_settings` merges them with `DEFAULT_SUBTITLE_WIN_SETTINGS`) plus custom CSS; style events and the boot JSON carry `layout_options()`. Like the subtitle window, the page renders one `.ln-N > .tx` element per enabled line with the kept sentences joined by " | "; fixed height and max lines are CSS (`calc(font-size * 1.3 * n)`), ellipsis/shrink fit by measuring in JS, rollup keeps per-line history and animates with the Web Animations API, and `grow` anchors the box in the page (up = bottom). `main.py` publishes the same events it sends to the subtitle window, honoring stable mode; `overlay.cleared` clears it.

### Fonts

No fonts are bundled or downloaded; the app uses system fonts. `ui_font` setting (empty = Segoe UI + Microsoft YaHei UI, else any installed family) is applied by `theme.apply_app_font(family, refresh)`, which sets the app font, qfluentwidgets `setFontFamilies`, and re-fonts live widgets whose families equal the previous UI chain (overlay/subtitle fonts are untouched).

### Updates (updater.py)

`main.py` calls `updater.bootstrap()` (freeze_support + Velopack hook) before `main()`. System page "Check for updates" runs `check_for_update()` in a thread; returns None in dev checkouts. "Update now" runs `download_update()` in a thread, then `apply_update()` after the normal quit; its 2 s exit timer is cancelled if the handover raises. Packaging lives in `packaging/` (PyInstaller onedir + `build_velopack.ps1`). The exe is windowed (`console=False`; logging skips the console handler when `sys.stdout` is None and the ASR worker logs to `logs/asr_worker.log`). The build renders `.tmp/icon/app.ico` + `splash.png` via `packaging/make_icon.py` and passes them plus `changelog.release_notes()` (latest zh and en sections with `<!-- lang:xx -->` markers) to `vpk pack`. The update dialog shows `notes_for_lang()` of the release notes; after an update `main.py` shows the newest changelog section once (`last_version` setting vs `paths.app_version()` from `release-id.txt`). In an installed build the System page shows "Uninstall", which runs `<root>/Update.exe uninstall` (removes program, data dir and registry key) and quits.

### Transcripts

`TranscriptWriter` (main owns it, configured from `transcript_*` settings; old `auto_save_transcript` migrates via `transcript_writer.options()`). Each finished message goes to `transcripts/transcripts.db` (SQLite WAL, tables `sessions`/`entries`, one session per launch, created on the first line) and to live files in `transcript_dir` (default the data dir's `transcripts/`): `transcript_formats` (default `["txt"]`, also `srt`/`csv`), `transcript_split` `daily` (one `livetrans_YYYY-MM-DD.txt` per day, a `--- time ---` line per launch) or `session`; SRT is always per session with times relative to launch. `transcript_content` both/translation/original, `transcript_keep_days` (0 = forever) purges old DB rows and only files matching the app's own name pattern. Messages are released in msg_id order (a message pending over 30 s is written without translation). System page "Manage" opens `TranscriptDialog` (reads the DB with its own connection).

### Subtitle Stability (issue #54)

`subtitle_stability` setting: `realtime` (default; streaming partials update overlay and subtitle window) or `stable` (no partials; the subtitle window receives the final translation first and the original afterwards so the sentence appears once, complete; errors still show the original). Implemented in `LiveTranslateApp._translate_async` / `_show_translate_error` via `_stable_subtitles`.

### Startup Flow

1. `main.py` calls `apply_cache_env()` at import, before `import torch`, then reads `user_settings.json`
2. First launch (no `user_settings.json`) → `SetupWizardDialog`: choose hub (proxy folded) + download Silero+SenseVoice → `TranslationSetupDialog`: online API (ModelEditDialog with `DEEPSEEK_PRESET`), local model (`panel.install_local_model()` after the panel exists), or later
3. Non-first launch but models missing → `ModelDownloadDialog`: auto-download missing models
4. All models ready → create main UI (overlay, panel, pipeline)
5. Runtime ASR engine switch: if uncached → `ModelDownloadDialog`; then `_ModelLoadDialog` while the app shuts down the current worker and loads the target worker. If target loading fails, the app tries to restore the previous worker.

### Incremental ASR

Continuous speech is processed incrementally to reduce latency (enabled by `incremental_asr` setting):

- **Pipeline loop** checks `_do_interim_asr()` every ~1s while VAD is accumulating speech (buffer > `interim_interval`)
- **Sentence splitting** via `yasbd-lib` (`pysbd_adapter` keeps the pysbd API; rule-based, 40 languages incl. ko, ~0.2ms/call on subtitle-length text), with comma fallback:
  - the segmenter handles sentence-ending punctuation (。！？!?.) and language-specific rules (Mr./Dr., abbreviations)
  - CJK comma `、` fallback at 25-char threshold (Japanese clause separator)
  - Western comma `,，;；` fallback at 60-char threshold for long unsplit sentences
  - Both fallbacks require `before > 15 chars` and `after > 3 chars` to avoid fragments
- **Trim with safety margin**: After committing sentences, proportional audio trim + 0.3s margin to reduce echo; keeps ≥0.5s remainder
- **Echo dedup**: `_strip_committed_overlap()` removes re-recognized text by matching committed tail against new text prefix
- **Short utterance buffering**: Fragments ≤8 alnum chars buffered in `_interim_pending`, prepended to next sentence

### VAD Behavior

- **Progressive silence**: Buffer越长接受越短的停顿切分 (<3s=full, 3-6s=half, 6-10s=quarter of silence_limit)
- **Adaptive silence**: Tracks recent pause durations, sets threshold to P75 × 1.2, auto-adjusts between 0.3s~2.0s
- **Auto max speech** (`max_speech_mode` auto/fixed, default auto; recomputed at each utterance end or 8 s continuous mark): `_utterance_history` keeps whole-utterance lengths (onset to a real pause, forced splits included) and one continuous mark per 8 s of nonstop speech; with fewer than half continuous the limit is P75 x 1.2, else 4 s, clamped to 3-8 s and moved at most 0.5 s per update (dialogue ~6 s, livestream/fast talk 4 s, lecture 8 s)
- **Backtrack split**: Max duration时回溯smoothed confidence history找最低谷切分，remainder保留到下一段
- **Speech density filter**: `_flush_segment()` discards segments where <25% of chunks are above confidence threshold
- **Short segment merge**: Segments below `min_speech_duration` are NOT discarded — VAD does a soft-reset (`_is_speaking=False`) but keeps the buffer, which naturally merges with the next speech onset
- **Trimmed segment handling**: `_was_trimmed` flag (set by `trim_front`) ensures interim ASR remainders are `force_flush()`ed instead of being dropped by min_speech check

### Key Patterns

- Single instance: `single_instance.SingleInstance` holds a `QLockFile` (`.instance.lock` in the data dir, stale when its PID is gone) and a `QLocalServer`; a second launch pings the first (which shows its overlay) and exits. `on_quit` closes the server first and releases the lock after `stop()`, so a launch during shutdown gets no answer and waits up to 15 s for the lock, then starts
- `torch` must be imported before PySide6 to avoid DLL conflicts on Windows (PyTorch 2.9.0+ bug, see `main.py` and [pytorch#166628](https://github.com/pytorch/pytorch/issues/166628))
- Cache env vars set at module level in `main.py` before `import torch` to ensure `TORCH_HOME` is respected
- Deferred initialization: ASR model loading and settings application happen via `QTimer.singleShot(100)` after UI is shown to prevent startup freeze
- `make_openai_client()` in `translator.py` is the single shared function for proxy-aware OpenAI client creation; an empty key becomes `"none"` because openai 3.x rejects empty keys (requirements pin `openai>=2.0,<4`). `Translator.from_model(entry, ...)` builds a translator from a saved model entry and is used by `main._apply_model` and `benchmark.py`
- `create_app_icon()` in `app_icon.py` generates the app icon; set globally via `app.setWindowIcon()` so all windows inherit it
- Model cache detection (`is_asr_cached`, `get_local_model_path`) checks both ModelScope and HuggingFace paths to avoid redundant downloads when switching hubs
- Settings log output (`_apply_settings`) filters out `models` and `system_prompt` to avoid leaking API keys
- FunASR Nano: `asr_funasr_nano.py` does `os.chdir(model_dir)` before `AutoModel()` inside the ASR worker process, so relative paths in config.yaml (e.g. `Qwen3-0.6B`) resolve locally instead of triggering HuggingFace Hub network requests, without changing the GUI process cwd
- `Translator` defaults to 10s timeout via `make_openai_client()` to prevent API calls from hanging indefinitely
- Log window is created at startup but hidden; shown via tray menu "Show Log"
- Audio chunk duration is 32ms (512 samples at 16kHz), matching Silero VAD's native window size for minimal latency
- FunASR `disable_pbar=True` required in all `generate()` calls — tqdm crashes in GUI process when flushing stderr
- ASR engine lifecycle: the GUI process never instantiates `ASREngine`, `FunASREngine`, or `AnimeWhisperEngine` directly. It owns an `ASRClient`; each worker process owns one concrete backend/model. Engine/model/device changes shut down the current worker first, then start a new worker. On target load failure, the saved previous worker config is used to restore ASR.
- Whisper (ctranslate2) only accepts `device="cuda"` not `"cuda:0"`; device index passed via `device_index` param. Parsed from combo text like `"cuda:0 (RTX 4090)"` in `_switch_asr_engine`
- ASR text density filter: segments ≥2s producing ≤3 alnum characters are discarded as noise
- Settings file uses atomic write (write to `.tmp` then `os.replace`) to prevent corruption on crash
- `stop()` joins pipeline thread before flushing VAD to prevent concurrent `_process_segment` calls
- Cancelled ASR download leaves the current worker running; failed target worker load attempts to restore the previous worker config. Download dialogs pass a cancel event to `download_asr()`, which then runs in `download_worker` (child logs and progress lines are re-logged on the calling thread); huggingface_hub with hf_xet and ModelScope cannot be interrupted in-process. `main()` ends with `atexit._run_exitfuncs()` + `os._exit()` so stray non-daemon pool threads never keep the app alive after quit
- `Translator._build_system_prompt` catches format errors in user prompt templates, falls back to DEFAULT_PROMPT
- Translation prompt presets: `PROMPT_PRESETS` in `translator.py` (daily/esports/anime), selectable via control panel combo
- `translate_iter()` is a generator that yields accumulated partial text for streaming UI; `translate()` is the blocking equivalent
- Streaming UI: `update_streaming_signal` → `ChatMessage.update_streaming()` with 50ms QTimer throttle; `set_translation()` finalizes
- `RepetitionError` raised when model output contains repetition loops (pattern length 8+); caught in `_translate_async`, shows user-facing warning
- Changelog: `i18n/CHANGELOG_{lang}.md` (`## <date>` sections, `- lead: detail` items) rendered by `changelog.to_html()` in `dialogs.ChangelogDialog` (4 newest versions, link expands the rest; lead bolded, `#123` links to issues)
