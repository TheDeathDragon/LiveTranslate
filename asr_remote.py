import logging
import os
import struct

import httpx
import numpy as np

log = logging.getLogger("LiveTranslate.ASR.Remote")
TOKEN_ENV = "LIVETRANS_ASR_TOKEN"


class RemoteASREngine:
    """In-process client for asr_server.py that mimics the ASRClient surface."""

    def __init__(self, server_url="http://127.0.0.1:8765", timeout=30.0, token=None):
        self._url = server_url.rstrip("/") + "/transcribe"
        self._health_url = server_url.rstrip("/") + "/health"
        token = token if token is not None else os.environ.get(TOKEN_ENV, "").strip()
        headers = {"Authorization": f"Bearer {token}"} if token else None
        # no proxy: a proxied LAN/localhost URL returns an error page instead of JSON
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=5.0), trust_env=False, headers=headers
        )
        self.language = None
        try:
            r = self._client.get(self._health_url)
            r.raise_for_status()
            info = r.json()
        except Exception as e:
            raise ConnectionError(
                f"Cannot reach remote ASR server at {server_url}: {e}. "
                f"Make sure asr_server.py is running and the URL is correct."
            ) from e
        log.info(f"Connected to remote ASR server: {info}")

    @property
    def status(self) -> str:
        return "ready"

    @property
    def pid(self):
        # None makes the memory monitor and worker recycling skip this engine
        return None

    def shutdown(self):
        self.unload()

    def terminate(self):
        self.unload()

    def set_input_padding(self, pad_seconds):
        pass

    def set_language(self, language: str):
        old = self.language
        self.language = language if language != "auto" else None
        log.info(f"Remote ASR language: {old} -> {self.language}")

    def unload(self):
        self._client.close()
        log.info("Remote ASR connection closed")

    def transcribe(
        self, audio: np.ndarray, word_timestamps: bool = False, **kwargs
    ) -> dict | None:
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)

        # wire format: [uint32 lang_len][lang utf-8][float32 PCM]
        lang_str = (self.language or "").encode("utf-8")
        header = struct.pack("<I", len(lang_str)) + lang_str
        payload = header + audio.tobytes()

        try:
            r = self._client.post(self._url, content=payload)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            log.error(f"Remote ASR request failed: {e}")
            return None

        text = data.get("text")
        if not text:
            return None

        elapsed = data.get("elapsed", 0)
        log.debug(f"Remote ASR: {elapsed:.2f}s -> {text[:60]}")

        detected_lang = data.get("language", "unknown")
        return {
            "text": text,
            "language": detected_lang,
            "language_name": detected_lang,
        }
