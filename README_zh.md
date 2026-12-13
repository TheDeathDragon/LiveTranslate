# LiveTranslate

[English](README.md) | **中文**

Windows 实时音频翻译。LiveTranslate 捕获系统声音（可选混入麦克风），识别语音，用任意 OpenAI 兼容的大模型或本地模型翻译，结果显示在透明悬浮窗和字幕窗口里。

视频、直播、游戏、语音聊天，只要有声音就能用，不需要播放器插件。

![Windows 10/11](https://img.shields.io/badge/Platform-Windows%2010%2F11-0078d4)
![License](https://img.shields.io/badge/License-MIT-green)
[![CI](https://github.com/TheDeathDragon/LiveTranslate/actions/workflows/ci.yml/badge.svg)](https://github.com/TheDeathDragon/LiveTranslate/actions/workflows/ci.yml)

![LiveTranslate](screenshot/zh.png)

[![安装演示](https://img.shields.io/badge/Bilibili-安装演示-00A1D6?logo=bilibili)](https://www.bilibili.com/video/BV1K2Awz6Euw)

## 功能

- **实时流水线**: 系统声音 -> 语音检测 -> 语音识别 -> 翻译 -> 悬浮窗
- **普通电脑就能跑**: 默认识别引擎 sherpa-onnx SenseVoice 只用 CPU, 不需要显卡和 PyTorch
- **字幕更稳定**: 增量识别采用 LocalAgreement, 前后两次识别一致的文字才上屏翻译
- **任意 OpenAI 兼容 API**: DeepSeek、通义千问、GPT、Grok、Ollama、vLLM 等, 支持流式输出, 自动关闭思考模式
- **本地翻译**: 一键下载 llama.cpp 和翻译模型 (Hy-MT3、HY-MT1.5、GalTransl、Sakura), 免费离线
- **字幕窗口和 OBS 源**: 描边、动画字幕方便录屏, 也可作为 OBS 浏览器源
- **Fluent 界面**: 浅色/深色主题、强调色、11 套悬浮窗配色
- **其他**: 麦克风混音、字幕记录（搜索、导出 TXT/SRT/CSV）、Anki 制卡、翻译测速、远程 GPU 识别 ([REMOTE_ASR.md](REMOTE_ASR.md))

![设置窗口和悬浮窗配色](screenshot/settings_zh.png)

## 安装

1. 从 [Releases](https://github.com/TheDeathDragon/LiveTranslate/releases) 下载 `LiveTranslate-stable-Setup.exe` 并运行。不需要 Python, 不需要管理员权限, 安装到 `%LocalAppData%\LiveTranslate`。
2. 首次启动会下载语音模型 (约 230 MB), 国内选 ModelScope。
3. 选择翻译方式: 填写 API 密钥 (已预设 DeepSeek), 或下载本地模型。

每个版本也附带便携版 zip。

从源码版 (`start.bat` / `update.bat`) 升级: 请改用 Setup.exe 安装; 旧脚本现在只会打开 Releases 页面。

**更新**: 设置 > 系统 > 检查更新。增量更新, 模型和设置都会保留。

**卸载**: Windows 设置 > 应用, 或在软件里 设置 > 系统 > 卸载。会删除程序、已下载的模型、设置、日志和字幕记录。

**数据目录**: 设置 (`user_settings.json`)、模型、日志和字幕记录保存在 `%LocalAppData%\LiveTranslate\data`。源码运行时使用仓库目录。

## 语音识别

在 设置 > 识别 中选择引擎。

| 引擎 | 语言 | 说明 |
|------|------|------|
| Sherpa (SenseVoice int8) | 中、英、日、韩、粤 | 默认, 只用 CPU。另有 Paraformer int8 (中文) |
| Whisper (faster-whisper) | 约 100 种 | 安装版首次选择时下载, NVIDIA 显卡会一并下载 CUDA 库 |
| FunASR (SenseVoice Small、Fun-ASR-Nano、Fun-ASR-MLT-Nano) | 取决于模型 | 需要 PyTorch, 仅源码运行 |
| Anime-Whisper | 日语 | 动画、galgame 语音。需要 PyTorch, 仅源码运行 |
| Remote Whisper | 约 100 种 | 在另一台 GPU 机器上识别, 见 [REMOTE_ASR.md](REMOTE_ASR.md) |

语言菜单提供 29 种语言, 识别效果取决于所选引擎。

## 翻译 API

在 设置 > 常用 > 翻译模型 中添加:

| 字段 | 示例 |
|------|------|
| API 地址 | `https://api.deepseek.com/v1` |
| API 密钥 | 你的密钥 |
| 模型 | `deepseek-flash` |
| 代理 | `none` / `system` / 自定义地址 |

思考模型会自动切换为非思考模式 (DeepSeek、通义千问、GLM、OpenAI GPT-5)。如果你的服务商参数不同, 可在模型编辑框的「思考」里手动选择。

本地模型: 设置 > 常用 > 本地模型, 会下载 llama.cpp 和 GGUF 模型并加入模型列表。

## 系统要求

- Windows 10 或 11, 64 位
- 一个翻译 API, 或 1.5 到 8 GB 磁盘空间用于本地模型 (默认的 Hy-MT3 1.8B 约 1.5 GB)

## 从源码构建

需要 Windows、Git 和 [uv](https://docs.astral.sh/uv/)。

```powershell
git clone https://github.com/TheDeathDragon/LiveTranslate.git
cd LiveTranslate
uv venv .venv --python 3.12
uv pip install -r requirements.txt
uv pip install --no-deps -r requirements-ui.txt
.venv\Scripts\python.exe main.py
```

`requirements-ui.txt` 需加 `--no-deps` 安装, 因为 Fluent 组件包依赖完整的 `PySide6`, 会连带安装 WebEngine。

`requirements.txt` 包含 faster-whisper 和可选的 PyTorch 引擎 (FunASR、Anime-Whisper)。要使用 PyTorch 引擎, 请从 [PyTorch 官网](https://pytorch.org/get-started/locally/) 按显卡安装对应的 PyTorch。安装包使用的是不含 torch 的 `requirements-min.txt`, 首次选择 Whisper 时会自动下载 Whisper 引擎 (NVIDIA 显卡会一并下载 CUDA 库)。

测试与检查:

```powershell
uv pip install pytest ruff
$env:QT_QPA_PLATFORM = "offscreen"; .venv\Scripts\python.exe -m pytest -q tests
.venv\Scripts\python.exe -m ruff check --select F,E,W --ignore E501,E402 *.py tests/*.py
```

推送 `vX.Y.Z` 标签后 GitHub Actions 会自动打包发布, 本地打包详见 [packaging/README.md](packaging/README.md)。参与贡献见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 代码签名策略

Free code signing provided by [SignPath.io](https://about.signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

- 提交与审核：[TheDeathDragon](https://github.com/TheDeathDragon)
- 签名审批：[TheDeathDragon](https://github.com/TheDeathDragon)

Windows 安装包由 GitHub Actions 从本仓库构建（[release.yml](.github/workflows/release.yml)），每次签名都需要人工批准。启用签名之前发布的版本没有签名。

隐私：见 [PRIVACY.md](PRIVACY.md)。程序只向你配置或使用的服务发送数据（翻译 API、模型下载、检查更新），没有遥测。

## 更新日志

[中文](i18n/CHANGELOG_zh.md) | [English](i18n/CHANGELOG_en.md)

## 致谢

- [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) 与 [SenseVoice](https://github.com/FunAudioLLM/SenseVoice): 默认语音识别
- [FunASR](https://github.com/modelscope/FunASR)、[faster-whisper](https://github.com/SYSTRAN/faster-whisper)、[Anime-Whisper](https://huggingface.co/litagin/anime-whisper): 可选引擎
- [Silero VAD](https://github.com/snakers4/silero-vad): 语音检测
- [llama.cpp](https://github.com/ggml-org/llama.cpp): 本地翻译模型
- [Hy-MT](https://github.com/Tencent-Hunyuan/Hy-MT3)、[SakuraLLM](https://github.com/SakuraLLM/SakuraLLM) 和 GalTransl: 本地翻译模型权重 (Sakura 为 CC BY-NC-SA 4.0, 不可商用)
- [PySide6-Fluent-Widgets](https://github.com/zhiyiYo/PyQt-Fluent-Widgets): 界面组件
- [Velopack](https://github.com/velopack/velopack): 安装与更新

## Star History

<a href="https://www.star-history.com/?repos=TheDeathDragon%2FLiveTranslate&type=date&legend=top-left">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/chart?repos=TheDeathDragon/LiveTranslate&type=date&theme=dark&legend=top-left&sealed_token=0t-kzcN9leqL-yaHdKcBdHLdLlE6NNHa48RpsLvUM3u2fOiZOYqWfjgplXxAtjk1ZJciSAbzI3gZ4PQqqHrOv4abM1CpOomUymVX6J1zPN-3Ygu0-Xr8Kpj3Xt8jWS05B4tTpuNSmoYqyHipPvKC7lxGfLcOF_zctjqvOka-j9gYWct0oQyJnGjdcZxY" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/chart?repos=TheDeathDragon/LiveTranslate&type=date&legend=top-left&sealed_token=0t-kzcN9leqL-yaHdKcBdHLdLlE6NNHa48RpsLvUM3u2fOiZOYqWfjgplXxAtjk1ZJciSAbzI3gZ4PQqqHrOv4abM1CpOomUymVX6J1zPN-3Ygu0-Xr8Kpj3Xt8jWS05B4tTpuNSmoYqyHipPvKC7lxGfLcOF_zctjqvOka-j9gYWct0oQyJnGjdcZxY" />
   <img alt="Star History Chart" src="https://api.star-history.com/chart?repos=TheDeathDragon/LiveTranslate&type=date&legend=top-left&sealed_token=0t-kzcN9leqL-yaHdKcBdHLdLlE6NNHa48RpsLvUM3u2fOiZOYqWfjgplXxAtjk1ZJciSAbzI3gZ4PQqqHrOv4abM1CpOomUymVX6J1zPN-3Ygu0-Xr8Kpj3Xt8jWS05B4tTpuNSmoYqyHipPvKC7lxGfLcOF_zctjqvOka-j9gYWct0oQyJnGjdcZxY" />
 </picture>
</a>

## 许可证

[MIT 许可证](LICENSE)
