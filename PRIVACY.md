# Privacy

LiveTranslate has no telemetry, analytics or accounts. It does not send anything to the developers.

## What leaves your computer

The app connects to other systems only for features you choose:

- **Translation**: recognized text, the prompt and, if enabled, a few recent sentences as context are sent to the translation API you configure (for example DeepSeek or OpenAI). That provider's privacy policy applies. A local model (llama.cpp) runs on your computer and sends nothing out.
- **Remote speech recognition**: if you set a remote ASR server, audio segments are sent to that server. By default recognition runs locally and audio never leaves your computer.
- **Downloads**: speech models, the optional Whisper runtime, llama.cpp and local translation models are downloaded from the hub you pick (ModelScope, Hugging Face or hf-mirror.com) and from GitHub, PyPI and their mirrors. These servers see your IP address and the files requested.
- **Updates**: Settings > System > Check for updates contacts GitHub Releases. The app does not check for updates on its own.
- **OBS browser source and Anki**: the subtitle page is served on `127.0.0.1` by default (LAN only if you turn it on), and Anki cards go to the AnkiConnect address you set.

## What stays on your computer

Settings (including API keys), logs and transcripts are stored in `%LocalAppData%\LiveTranslate\data` (the repository folder for a source checkout). API keys are hidden in logs. Uninstalling removes this folder.

---

# 隐私说明

LiveTranslate 没有遥测、统计或账号系统，不会向开发者发送任何数据。

## 会发出去的数据

只有在你使用对应功能时才会联网：

- **翻译**：识别出的文字、提示词，以及开启上下文时最近几句，会发送到你配置的翻译 API（如 DeepSeek、OpenAI），适用该服务商的隐私政策。本地模型（llama.cpp）在本机运行，不向外发送。
- **远程语音识别**：设置了远程识别服务时，音频片段会发送到该服务。默认在本机识别，音频不会离开电脑。
- **下载**：语音模型、可选的 Whisper 运行库、llama.cpp 和本地翻译模型从你选择的源（ModelScope、Hugging Face 或 hf-mirror.com）以及 GitHub、PyPI 及其镜像下载，这些服务器能看到你的 IP 和所下载的文件。
- **更新**：在「设置 > 系统」点「检查更新」时访问 GitHub Releases，程序不会自动检查更新。
- **OBS 浏览器源和 Anki**：字幕页默认只在 `127.0.0.1` 提供（开启后才对局域网开放），Anki 卡片发送到你设置的 AnkiConnect 地址。

## 只保存在本机的数据

设置（包括 API Key）、日志和字幕记录保存在 `%LocalAppData%\LiveTranslate\data`（源码运行时为仓库目录），日志中会隐藏 API Key。卸载时会删除该目录。
