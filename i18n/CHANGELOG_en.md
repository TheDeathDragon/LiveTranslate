# Changelog

## Unreleased
- Local translation: let `llama-server` auto-fit GPU layers to free VRAM on Vulkan by default (with automatic CPU fallback on OOM), and add a Launch arguments field under Advanced parameters when editing a local model (#63)

## 2026-12-29
- Fixed: the subtitle window now restores its saved position accurately at startup, moves immediately when X/Y coordinates are edited, and keeps upward/downward auto-height growth anchored within screen bounds (#62)
- Fixed: captions stay in the original language while the selected translator loads or if it fails to start, preventing text from being sent to a default or previously selected cloud provider (#60)

## 2026-12-14
- Fixed: the overlay no longer grows when dragged between displays with different scaling, and oversized or off-screen saved positions are corrected at startup (#46)
- Translation requests: sent with a LiveTranslate user agent and without the OpenAI SDK fingerprint headers, which some relay sites rejected with error 412 (#59)

## 2026-12-14
- Automatic longest speech: by default the limit follows the speaker's rhythm between 3 and 8 seconds, about 4 to 5 seconds for nonstop livestream talk while dialogue with normal pauses keeps whole sentences; switch back to fixed in Settings > Recognition
- Recognition settings: the Device option is hidden for sherpa (CPU only) and remote recognition, where it has no effect
- Fixed: the settings window could not be dragged after minimizing or closing it from the title bar

## 2026-12-13
- Redesigned interface: the settings window, overlay, subtitle settings and all dialogs now share one Fluent design, with light and dark themes and accent colors; the interface uses system fonts and no longer downloads fonts
- Overlay: the translation shows above the original, new messages fade in and scrolling is animated; details shown on hover, such as the time, get their own row, so long messages no longer re-wrap; older messages fade but stay readable
- Overlay color schemes: 12 in total, adding High contrast, Sepia, Flexoki, Rose Pine and Ayu; Monokai, One Dark, Everforest and Kanagawa are removed, and saved choices switch to the closest remaining scheme
- Subtitle window long text: choose wrap, single line with ellipsis, shrink to fit or roll-up, with max lines, keep start or end, fixed height and grow direction; line breaks follow CJK rules and the settings page shows a live preview
- Tray menu: Fluent styling that follows the theme, grouped into display, languages, windows and settings; overlay, subtitle window and pause show as checked items, and left-clicking the tray icon shows or hides the overlay
- Windows installer: run Setup.exe to install, no Python needed; Settings > System checks for updates and applies delta updates, and models, settings and transcripts are kept across updates
- First run: after the speech models download, choose an online API or a local model; proxy options are collapsed by default
- sherpa-onnx SenseVoice by default: no PyTorch, a smaller download and faster startup, CPU only; FunASR SenseVoice users are migrated automatically
- Live subtitles: incremental recognition uses LocalAgreement, so only text that two consecutive passes agree on is shown and translated and lines are rewritten less; finished sentences are no longer split at commas
- API changes: DeepSeek retired deepseek-chat and deepseek-reasoner, so saved entries move to deepseek-flash with thinking off; OpenAI GPT-5 models get reasoning turned off and use max_completion_tokens
- Whisper on demand: the installed app can use Whisper without PyTorch. The first time you select it, LiveTranslate checks your GPU, downloads the CUDA build on NVIDIA GPUs (CPU build otherwise) and suggests a model that fits your VRAM; Whisper large-v3-turbo is added and suggested for GPUs with 6 GB or more
- Local translation models: download llama.cpp and a translation model from the app to translate offline for free, no API key needed; choose Tencent Hunyuan Hy-MT3 1.8B (default) or 7B, HY-MT1.5, GalTransl, or Sakura 14B v2.0 (Japanese to Chinese only, non-commercial license)
- OBS browser source: add a browser source in OBS to show live subtitles styled like the subtitle window
- Stable subtitle mode (#54): shows only complete final translations, without live partial updates
- Transcript history: transcripts are saved to a local database and, by default, to one TXT file per day, optionally also as SRT or CSV; Manage in Settings > System opens a history window to search, export and delete them; retention and save location are configurable
- Anki cards: add words or sentences from the overlay to Anki
- High refresh rate: UI animations run at the monitor refresh rate (such as 144/165/240 Hz) instead of a fixed 60 fps, including the overlay, subtitle window, settings combo boxes, menus, page transitions and smooth scrolling
- Single instance: launching again brings the running app forward instead of starting a second copy that competes for audio and ports
- Fixes: the subtitle window stayed empty when the detected language matched the target language (#56 #57); blank windows flashed at startup and while loading models; after a failed model download, any settings change reopened the download (#50); local model downloads ignored the proxy setting; audio could stutter when following the system default device; a cancelled model download kept running and left a process behind after quit; a failed update closed the app; settings changed just before quitting were lost
- Security: other web pages can no longer read subtitles from the OBS source; logs hide API keys; the remote recognition server listens on localhost only by default and supports an access token
- High DPI: the subtitle window redraws at the new scale when moved between monitors with different scaling, so it stays sharp
- Uninstall and cleanup: uninstall the installed app from Settings > System, or delete only the models to free space

## 2026-08-17
- Incremental ASR sentence segmentation switched from PySBD to yasbd-lib (#37): API-compatible with no behavior change, adds native rules for Korean and 16 more languages (Korean previously fell back to English rules), and is much faster on long text
- Fixed empty translations showing up as untranslated same-language text with DeepSeek (#38): DeepSeek defaults to thinking mode ON and only accepts thinking.type=disabled to turn it off, while the previously sent enable_thinking=false is a Qwen-style flag it ignores; the model edit dialog now has a "Disable thinking" style selector (auto-detect / DeepSeek / Volcano Ark / GLM / Qwen / DashScope / SiliconFlow / self-hosted vLLM / SGLang / OpenAI / Grok reasoning_effort / do not send), auto-detect no longer sends unknown parameters to official OpenAI-style endpoints that reject them, and a diagnostic warning is logged when reasoning burns the whole token budget and returns an empty completion
- Fixed settings windows overflowing the screen at 150%+ DPI scaling, which left the OK/Cancel buttons unreachable (#39): the model edit dialog and control panel tabs now scroll when needed, and window heights are clamped to the screen's usable area
- Install and update no longer write download caches to the system drive: the portable build keeps the uv cache and managed Python inside the app folder, and the install/update scripts keep pip's cache and temp files inside the project folder, cleaned up after a successful install

## 2026-07-11
- Fixed Fun-ASR-Nano first load: the Qwen3-0.6B weight download could be killed by the 180s worker startup timeout (#32); weights are now fetched up-front in the model download phase, so worker startup no longer waits on large downloads
- Fixed model detection misses caused by the ModelScope 1.38+ cache location change (#32, #33): all cache layouts across SDK versions are recognized, so upgrading the SDK no longer re-downloads existing models
- Qwen3-0.6B weights can now be downloaded from ModelScope; ModelScope-hub users are no longer forced through HuggingFace (#33)

## 2026-06-20
- New "Remote Whisper" ASR engine: offload speech recognition to a separate GPU machine (ships `asr_server.py` server), so a box without a GPU can still transcribe in real time
- New "WebID / ID Verify" translation prompt preset, tuned for video identity-verification calls
- ASR now runs in an isolated subprocess: the worker auto-restarts on crash/timeout and recycles when memory grows past a threshold, so a recognition failure no longer drags down the UI
- Subtitle window mouse click-through (#28): a toggle in the subtitle settings plus a "Subtitle Click-through" tray shortcut; when on, clicks pass to the window behind (middle-click drag is disabled while on — turn it off to reposition)

## 2026-05-10
- New "Export to file" menu: original / translation / combined formats, accessible from overlay right-click menu and tray menu
- New "Transcript persistence" (enabled by default): each session creates 3 files under `transcripts/` (original / translation / combined), appended in real time per segment — no longer bounded by the 50-message overlay cap
- Settings panel "Cache" tab: added "Transcript persistence" group with toggle and open-folder button
- Memory ceiling protection: tray notification shown once when RSS exceeds 4096MB, advising restart (ASR backends keep native-side workspaces/caches that Python GC and `torch.cuda.empty_cache` may not reclaim)
- New `MEM[asr#/tick]` log lines: per-ASR-call RSS / GPU (alloc/reserved) / audio duration / overlay message count / VAD buffer length for memory diagnostics

## 2026-04-20
- Removed Qwen3-ASR engine (ONNX + GGUF hybrid had compatibility issues; model files and llama.cpp runtime dependencies cleaned up)
- Model config: new "Advanced Parameters" group — `temperature`, `top_p`, `max_tokens`, `frequency_penalty`, `presence_penalty`, `seed`, each gated by an independent "Override" checkbox (unchecked = use server default)
- Model config: new `extra_body` (JSON) field for provider-specific parameters (e.g. `thinking_budget`, `reasoning_effort`), validated on save
- Fix: Anime-Whisper download dialog was a silent no-op when the model was not cached
- Fix: settings panel "Changelog" tab showed blank (regex expected H3 but files used H2 headings — broken since the tab was added in March)

## 2026-04-18
- New ASR engine: Anime-Whisper (litagin/anime-whisper), Japanese-only, specialized for anime / galgame speech (breaths, sighs, non-verbal sounds)
- Fix HF cache detection: aborted downloads leaving empty dirs no longer trigger false "cached" state

## 2026-03-31
- Pipeline thread split: capture+VAD+ASR was a single thread; now capture and ASR run on separate threads, so long-segment ASR no longer blocks live RMS/VAD bar updates
- ASR scheduling uses a bounded queue (16 segments); oldest interim segments are dropped when full to prevent backlog-induced latency

## 2026-03-26
- Default translation prompt improvements: added ASR error-correction rules (fix typos/homophones from context) and fluency rules (avoid word-for-word literal translation)

## 2026-03-25
- Style tab: new "Reset window positions" button — subtitle window returns to (100,100), overlay returns to bottom-right of screen
- Subtitle window default position changed from bottom-center to (100,100); minimum height adjusted to 200px
- Window position restore now validates against the visible screen area (`availableGeometry` excludes the taskbar); height changes clamp to screen bounds to prevent windows from being pushed off-screen

## 2026-03-24
- Subtitle window: auto word-wrap for long text (no more split segments), smooth height animation, pixmap render cache
- Overlay & subtitle window: position/size persistence across restarts
- Overlay: compact mode toggle animation
- Settings: removed valid-key whitelist restriction

## 2026-03-23
- Rebranded LiveTrans -> LiveTranslate
- Model config: streaming toggle, structured output, context count, disable thinking (default on)
- Streaming translation display in overlay
- Prompt improvements: no alternatives, instant apply
- Repetition loop detection and user warning
- ASR engine labels: Accurate / Fast
- Changelog tab in settings panel
