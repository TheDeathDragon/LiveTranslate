import importlib.util
import logging
import gc
import os
import sys
import types

import numpy as np

from translator import LANGUAGE_DISPLAY

log = logging.getLogger("LiveTranslate.ASR")

SAMPLE_RATE = 16000
DEFAULT_PAD_SECONDS = 0.5
PAD_SECONDS_ENV = "LIVETRANS_WHISPER_PAD_SECONDS"

LANGUAGE_NAMES = {**LANGUAGE_DISPLAY, "auto": "auto"}


_COMPUTE_FALLBACK = ("int8_float16", "float16", "int8_float32", "int8", "float32")


def _supported_compute_type(device, device_index, compute_type):
    try:
        import ctranslate2

        supported = ctranslate2.get_supported_compute_types(device, device_index)
    except Exception:
        return compute_type
    if compute_type in supported or compute_type in ("auto", "default"):
        return compute_type
    for candidate in _COMPUTE_FALLBACK:
        if candidate in supported:
            log.info(f"{device}:{device_index} has no {compute_type}; using {candidate}")
            return candidate
    return compute_type


class ASREngine:
    def __init__(
        self,
        model_size="medium",
        device="cuda",
        device_index=0,
        compute_type="float16",
        language="auto",
        download_root=None,
        pad_seconds=None,
    ):
        if "av" not in sys.modules and importlib.util.find_spec("av") is None:
            # faster_whisper imports PyAV only to decode files; we always pass arrays.
            sys.modules.setdefault("av", types.ModuleType("av"))
        from faster_whisper import WhisperModel

        compute_type = _supported_compute_type(device, device_index, compute_type)
        self.language = language if language != "auto" else None
        self._model = WhisperModel(
            model_size,
            device=device,
            device_index=device_index,
            compute_type=compute_type,
            download_root=download_root,
        )
        self._set_input_padding(pad_seconds, log_change=False)
        log.info(f"Model loaded: {model_size} on {device} ({compute_type})")
        self._log_input_padding()

    @staticmethod
    def _read_pad_seconds(value=None) -> float:
        if value is None:
            value = os.environ.get(PAD_SECONDS_ENV)
        if value is None:
            return DEFAULT_PAD_SECONDS
        try:
            return float(value)
        except (TypeError, ValueError):
            log.warning(
                f"Invalid Whisper pad seconds={value!r}; "
                f"using default {DEFAULT_PAD_SECONDS:g}s"
            )
            return DEFAULT_PAD_SECONDS

    def _set_input_padding(self, pad_seconds=None, log_change=True):
        self._pad_seconds = self._read_pad_seconds(pad_seconds)
        self._pad_quantum = int(round(SAMPLE_RATE * self._pad_seconds))
        if log_change:
            self._log_input_padding()

    def _log_input_padding(self):
        if self._pad_quantum > 0:
            log.info(
                "Whisper input padding enabled: "
                f"bucket={self._pad_seconds:g}s, quantum={self._pad_quantum} samples"
            )
        else:
            log.info("Whisper input padding disabled")

    def set_language(self, language: str):
        old = self.language
        self.language = language if language != "auto" else None
        log.info(f"ASR language: {old} -> {self.language}")

    def set_input_padding(self, pad_seconds):
        old_quantum = self._pad_quantum
        self._set_input_padding(pad_seconds, log_change=False)
        if self._pad_quantum != old_quantum:
            self._log_input_padding()

    def unload(self):
        model = self._model
        self._model = None
        if model is None:
            return

        for attr in ("model", "feature_extractor", "hf_tokenizer"):
            if hasattr(model, attr):
                try:
                    delattr(model, attr)
                except Exception as e:
                    log.debug(f"Failed to delete WhisperModel.{attr}: {e}")
        del model
        gc.collect()

    def _prepare_audio_input(self, audio: np.ndarray) -> np.ndarray:
        if self._pad_quantum <= 0 or audio.size == 0:
            return audio

        original_samples = audio.shape[0]
        remainder = original_samples % self._pad_quantum
        if remainder == 0:
            return audio

        padded_samples = original_samples + self._pad_quantum - remainder
        padded = np.pad(audio, (0, padded_samples - original_samples), mode="constant")
        log.debug(f"Whisper input padded: {original_samples} -> {padded_samples} samples")
        return padded

    def transcribe(
        self,
        audio: np.ndarray,
        word_timestamps: bool = False,
        prompt: str | None = None,
    ) -> dict | None:
        """audio: float32, 16kHz mono. prompt: Whisper initial prompt.

        Returns text/language/language_name (plus words when word_timestamps) or None.
        """
        audio_input = self._prepare_audio_input(audio)
        segments, info = self._model.transcribe(
            audio_input,
            language=self.language,
            beam_size=5,
            vad_filter=False,
            word_timestamps=word_timestamps,
            initial_prompt=prompt or None,
        )

        text_parts = []
        words = []
        for seg in segments:
            text_parts.append(seg.text.strip())
            if word_timestamps and seg.words:
                for w in seg.words:
                    words.append({"word": w.word, "start": w.start, "end": w.end})

        full_text = " ".join(text_parts).strip()
        if not full_text:
            return None

        detected_lang = info.language
        result = {
            "text": full_text,
            "language": detected_lang,
            "language_name": LANGUAGE_NAMES.get(detected_lang, detected_lang),
        }
        if word_timestamps and words:
            result["words"] = words
        return result
