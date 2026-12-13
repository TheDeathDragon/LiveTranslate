# Remote Whisper ASR

Run speech recognition on a **separate GPU machine** and have LiveTranslate talk
to it over HTTP. Useful when the PC running LiveTranslate has no NVIDIA GPU
(CPU-only faster-whisper is too slow for real-time) but another machine on the
LAN does.

```
LiveTranslate (this PC) --HTTP--> asr_server.py (GPU machine) --> faster-whisper / CUDA
      RemoteASREngine              /transcribe, /health
```

## 1. On the GPU machine: run the server

Requires Python 3.10+ and an NVIDIA GPU. Copy `asr_server.py` from this repository to the machine.

```bash
pip install faster-whisper fastapi uvicorn numpy

python asr_server.py --host 0.0.0.0 --port 8765 --token <secret> \
    --model large-v3 --device cuda --compute-type float16
```

`--model` accepts any faster-whisper size: `tiny`, `base`, `small`, `medium`,
`large-v3`. On an 8 GB card, `large-v3` (float16) uses ~4 GB and is the most
accurate; `medium` is a lighter option. The model downloads from Hugging Face on
first run.

When the log shows `Uvicorn running on http://0.0.0.0:8765`, it's ready:

```bash
curl -H "Authorization: Bearer <secret>" http://localhost:8765/health      # {"status":"ok","model":"large-v3"}
```

### Security

The server has no TLS and, without `--token`, no authentication. By default it
binds to `127.0.0.1` (same machine only). Bind to `0.0.0.0` only on a trusted
network, and always set `--token`: every request must then carry
`Authorization: Bearer <secret>`, otherwise it gets `401`. Request bodies over
16 MB are rejected with `413`.

LiveTranslate sends the token from the `LIVETRANS_ASR_TOKEN` environment
variable (set it for your Windows user, then restart LiveTranslate):

```powershell
setx LIVETRANS_ASR_TOKEN "<secret>"
```

### CUDA libraries

CTranslate2 (faster-whisper's backend) needs the CUDA 12 cuBLAS + cuDNN 9
libraries on the library path. If you hit `Library libcublas.so.12 is not found`:

```bash
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
export LD_LIBRARY_PATH=`python3 -c 'import os, nvidia.cublas.lib, nvidia.cudnn.lib; print(os.path.dirname(nvidia.cublas.lib.__file__) + ":" + os.path.dirname(nvidia.cudnn.lib.__file__))'`
```

(or use a system CUDA toolkit install).

### Slow model download?

Set a Hugging Face mirror before launching:

```bash
export HF_ENDPOINT=https://hf-mirror.com
```

### Run as a service (optional, Linux/systemd)

So the server starts on boot and restarts on failure:

```ini
# /etc/systemd/system/asr.service
[Unit]
Description=LiveTranslate Remote ASR Server
After=network-online.target

[Service]
User=youruser
WorkingDirectory=/home/youruser
Environment=HF_ENDPOINT=https://hf-mirror.com
ExecStart=/usr/bin/python3 -u /home/youruser/asr_server.py --host 0.0.0.0 --port 8765 --token <secret> --model large-v3 --device cuda --compute-type float16
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable --now asr.service
journalctl -u asr.service -f          # follow logs
```

## 2. In LiveTranslate: point at the server

1. Open **Settings > Recognition**.
2. Set **Engine** to **Remote Whisper**.
3. Enter the address in **Server URL**, e.g. `http://192.168.1.10:8765`.

Recognition now runs on the GPU machine; no local ASR model download is needed.
Translation still uses the model selected under Settings > General.

## HTTP API

| Method | Path | Body | Response |
|--------|------|------|----------|
| `POST` | `/transcribe` | `[uint32 lang_len][lang bytes][float32 PCM 16 kHz mono]` | `{"text", "language", "elapsed"}` |
| `GET`  | `/health` | none | `{"status": "ok", "model": "..."}` |

`lang_len` + `lang` is an optional language hint (e.g. `de`); send length `0` (or
`auto`) to let Whisper auto-detect.
