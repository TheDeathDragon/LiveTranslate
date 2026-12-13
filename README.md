# LiveTranslate

**English** | [中文](README_zh.md)

Real-time audio translation for Windows. LiveTranslate captures system audio (and optionally your microphone), recognizes speech, translates it with any OpenAI-compatible LLM or a local model, and shows the result in a transparent overlay and a subtitle window.

It works with anything that plays sound: videos, livestreams, games, voice chat. No player plugins needed.

![Windows 10/11](https://img.shields.io/badge/Platform-Windows%2010%2F11-0078d4)
![License](https://img.shields.io/badge/License-MIT-green)
[![CI](https://github.com/TheDeathDragon/LiveTranslate/actions/workflows/ci.yml/badge.svg)](https://github.com/TheDeathDragon/LiveTranslate/actions/workflows/ci.yml)

![LiveTranslate](screenshot/en.png)

[![Install & Demo](https://img.shields.io/badge/Bilibili-Install%20%26%20Demo-00A1D6?logo=bilibili)](https://www.bilibili.com/video/BV1K2Awz6Euw)

## Features

- **Real-time pipeline**: system audio -> VAD -> speech recognition -> translation -> overlay
- **Runs on any PC**: the default engine (sherpa-onnx SenseVoice) is CPU only and needs no GPU or PyTorch
- **Steady live subtitles**: incremental recognition with LocalAgreement; only text that two passes agree on is shown and translated
- **Any OpenAI-compatible API**: DeepSeek, Qwen, GPT, Grok, Ollama, vLLM and more, with streaming output and per-provider thinking control
- **Local translation**: one click downloads llama.cpp and a translation model (Hy-MT3, HY-MT1.5, GalTransl, Sakura) for free offline use
- **Subtitle window and OBS source**: outlined, animated subtitles for screen capture, or an OBS browser source
- **Fluent interface**: light and dark themes, accent colors, 11 overlay color schemes
- **Extras**: microphone mix-in, transcript history (search, export TXT/SRT/CSV), Anki cards, translation benchmark, remote GPU recognition ([REMOTE_ASR.md](REMOTE_ASR.md))

![Settings and overlay color schemes](screenshot/settings_en.png)

## Install

1. Download `LiveTranslate-stable-Setup.exe` from [Releases](https://github.com/TheDeathDragon/LiveTranslate/releases) and run it. No Python or admin rights needed; it installs to `%LocalAppData%\LiveTranslate`.
2. On first launch the app downloads the speech models (about 230 MB). Pick ModelScope (China) or Hugging Face.
3. Choose how to translate: enter an API key (DeepSeek is preset), or download a local model.

A portable zip is also attached to each release.

Upgrading from a source checkout (`start.bat` / `update.bat`): install with Setup.exe instead; the old scripts now only point to the Releases page.

**Updates**: Settings > System > Check for updates. Updates are incremental and keep your models and settings.

**Uninstall**: Windows Settings > Apps, or Settings > System > Uninstall in the app. This removes the program, downloaded models, settings, logs and transcripts.

**Data folder**: settings (`user_settings.json`), models, logs and transcripts are kept in `%LocalAppData%\LiveTranslate\data`. A source checkout uses the repository folder instead.

## Speech recognition

Choose the engine under Settings > Recognition.

| Engine | Languages | Notes |
|--------|-----------|-------|
| Sherpa (SenseVoice int8) | zh, en, ja, ko, yue | Default, CPU only. Paraformer int8 (Chinese) is also available |
| Whisper (faster-whisper) | about 100 | The installer build downloads it on first use, with CUDA libraries on NVIDIA GPUs |
| FunASR (SenseVoice Small, Fun-ASR-Nano, Fun-ASR-MLT-Nano) | depends on model | Needs PyTorch, source checkout only |
| Anime-Whisper | ja | Anime and galgame speech. Needs PyTorch, source checkout only |
| Remote Whisper | about 100 | Runs on another GPU machine, see [REMOTE_ASR.md](REMOTE_ASR.md) |

The language menus offer 29 languages; recognition quality depends on the engine.

## Translation API

Add a model under Settings > General > Translation models:

| Field | Example |
|-------|---------|
| API Base | `https://api.deepseek.com/v1` |
| API Key | your key |
| Model | `deepseek-flash` |
| Proxy | `none` / `system` / custom URL |

Thinking models are switched to non-thinking mode automatically (DeepSeek, Qwen, GLM, OpenAI GPT-5). If your provider needs a different request shape, pick it under "Thinking" in the model dialog.

Local models: Settings > General > Local model downloads llama.cpp and a GGUF model and adds it to the model list.

## Requirements

- Windows 10 or 11, 64-bit
- A translation API, or 1.5 to 8 GB of disk space for a local model (the default Hy-MT3 1.8B needs about 1.5 GB)

## Build from source

Requires Windows, Git and [uv](https://docs.astral.sh/uv/).

```powershell
git clone https://github.com/TheDeathDragon/LiveTranslate.git
cd LiveTranslate
uv venv .venv --python 3.12
uv pip install -r requirements.txt
uv pip install --no-deps -r requirements-ui.txt
.venv\Scripts\python.exe main.py
```

`requirements-ui.txt` is installed with `--no-deps` because the Fluent widget packages depend on the full `PySide6` package, which pulls in WebEngine.

`requirements.txt` includes faster-whisper and the optional PyTorch engines (FunASR, Anime-Whisper). Install PyTorch from the [PyTorch index](https://pytorch.org/get-started/locally/) that matches your GPU to use them. `requirements-min.txt` is the torch-free set the installer ships; the installer downloads Whisper (with CUDA libraries on NVIDIA GPUs) when you first select it.

Tests and lint:

```powershell
uv pip install pytest ruff
$env:QT_QPA_PLATFORM = "offscreen"; .venv\Scripts\python.exe -m pytest -q tests
.venv\Scripts\python.exe -m ruff check --select F,E,W --ignore E501,E402 *.py tests/*.py
```

Releases are built by GitHub Actions when a `vX.Y.Z` tag is pushed. See [packaging/README.md](packaging/README.md) for local builds. Contributions: see [CONTRIBUTING.md](CONTRIBUTING.md).

## Code signing policy

Free code signing provided by [SignPath.io](https://about.signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

- Committers and reviewers: [TheDeathDragon](https://github.com/TheDeathDragon)
- Approvers: [TheDeathDragon](https://github.com/TheDeathDragon)

Windows releases are built from this repository by GitHub Actions ([release.yml](.github/workflows/release.yml)), and each signing request is approved manually. Releases published before signing was set up are unsigned.

Privacy: see [PRIVACY.md](PRIVACY.md). The app sends data only to services you configure or use (translation API, model downloads, update check) and has no telemetry.

## Changelog

[English](i18n/CHANGELOG_en.md) | [中文](i18n/CHANGELOG_zh.md)

## Acknowledgements

- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) and [SenseVoice](https://github.com/FunAudioLLM/SenseVoice): default speech recognition
- [FunASR](https://github.com/modelscope/FunASR), [faster-whisper](https://github.com/SYSTRAN/faster-whisper), [Anime-Whisper](https://huggingface.co/litagin/anime-whisper): optional engines
- [Silero VAD](https://github.com/snakers4/silero-vad): voice activity detection
- [llama.cpp](https://github.com/ggml-org/llama.cpp): local translation models
- [Hy-MT](https://github.com/Tencent-Hunyuan/Hy-MT3), [SakuraLLM](https://github.com/SakuraLLM/SakuraLLM) and GalTransl: local translation model weights (Sakura is CC BY-NC-SA 4.0, non-commercial)
- [PySide6-Fluent-Widgets](https://github.com/zhiyiYo/PyQt-Fluent-Widgets): interface components
- [Velopack](https://github.com/velopack/velopack): installer and updates

## Star History

<a href="https://www.star-history.com/?repos=TheDeathDragon%2FLiveTranslate&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=TheDeathDragon/LiveTranslate&type=date&theme=dark&legend=top-left&sealed_token=0t-kzcN9leqL-yaHdKcBdHLdLlE6NNHa48RpsLvUM3u2fOiZOYqWfjgplXxAtjk1ZJciSAbzI3gZ4PQqqHrOv4abM1CpOomUymVX6J1zPN-3Ygu0-Xr8Kpj3Xt8jWS05B4tTpuNSmoYqyHipPvKC7lxGfLcOF_zctjqvOka-j9gYWct0oQyJnGjdcZxY" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=TheDeathDragon/LiveTranslate&type=date&legend=top-left&sealed_token=0t-kzcN9leqL-yaHdKcBdHLdLlE6NNHa48RpsLvUM3u2fOiZOYqWfjgplXxAtjk1ZJciSAbzI3gZ4PQqqHrOv4abM1CpOomUymVX6J1zPN-3Ygu0-Xr8Kpj3Xt8jWS05B4tTpuNSmoYqyHipPvKC7lxGfLcOF_zctjqvOka-j9gYWct0oQyJnGjdcZxY" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=TheDeathDragon/LiveTranslate&type=date&legend=top-left&sealed_token=0t-kzcN9leqL-yaHdKcBdHLdLlE6NNHa48RpsLvUM3u2fOiZOYqWfjgplXxAtjk1ZJciSAbzI3gZ4PQqqHrOv4abM1CpOomUymVX6J1zPN-3Ygu0-Xr8Kpj3Xt8jWS05B4tTpuNSmoYqyHipPvKC7lxGfLcOF_zctjqvOka-j9gYWct0oQyJnGjdcZxY" />
 </picture>
</a>

## License

[MIT License](LICENSE)
