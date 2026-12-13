import logging
import os
import re
from pathlib import Path

import numpy as np

from model_manager import find_named, normalize_sherpa_model_key, sherpa_model_dir, sherpa_profile

log = logging.getLogger("LiveTranslate.Sherpa")

SAMPLE_RATE = 16000
_SENSE_LANGUAGES = ("auto", "zh", "en", "ja", "ko", "yue")
_LANG_TAGS = {
    "<|zh|>": "zh",
    "<|en|>": "en",
    "<|ja|>": "ja",
    "<|ko|>": "ko",
    "<|yue|>": "yue",
}
_TAG_RE = re.compile(r"<\|[^|]+\|>")
_PROVIDER_CACHE: tuple[str, ...] | None = None

_CJK_RE = re.compile(
    r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af\u3000-\u303f\uff00-\uffef]"
)
_HAN_KANA = r"\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\u3000-\u303f\uff00-\uffef"
# SenseVoice word pieces leave spaces inside Japanese text; Korean keeps its spaces.
_HAN_KANA_GAP_RE = re.compile(rf"(?<=[{_HAN_KANA}])\s+(?=[{_HAN_KANA}])")


def merge_token_timestamps(
    tokens,
    timestamps,
    durations=None,
    audio_end: float | None = None,
) -> list[dict]:
    """Turn token starts into word spans. CJK stays one entry per token."""
    if not tokens or not timestamps:
        return []
    tokens = [str(token) for token in tokens]
    starts = [float(value) for value in timestamps]
    if len(tokens) != len(starts):
        return []
    duration_values = [float(value) for value in durations] if durations else []
    use_duration = len(duration_values) == len(tokens)

    pieces: list[tuple[str, float, float | None]] = []
    for index, token in enumerate(tokens):
        if _TAG_RE.fullmatch(token.strip()):
            continue
        duration = duration_values[index] if use_duration else None
        pieces.append((token, starts[index], duration))
    if not pieces:
        return []

    spans: list[tuple[str, float, float]] = []
    for index, (token, start, duration) in enumerate(pieces):
        if duration is not None and duration > 0:
            end = start + duration
        elif index + 1 < len(pieces):
            end = pieces[index + 1][1]
        elif audio_end is not None and audio_end > start:
            end = float(audio_end)
        else:
            end = start
        spans.append((token, start, start if end < start else end))

    words: list[dict] = []
    current: dict | None = None

    def flush():
        nonlocal current
        if current and current["word"]:
            words.append(current)
        current = None

    for token, start, end in spans:
        if _CJK_RE.search(token):
            flush()
            word = token.strip()
            if word:
                words.append({"word": word, "start": start, "end": end})
            continue
        boundary = token.startswith("▁") or bool(token[:1].isspace())
        piece = token[1:] if token.startswith("▁") else (token.lstrip() if boundary else token)
        if boundary and not piece:
            flush()
            continue
        if boundary or current is None:
            flush()
            current = {"word": piece, "start": start, "end": end}
        else:
            current["word"] += piece
            current["end"] = end
    flush()
    return words


def clean_sensevoice_text(raw: str) -> tuple[str, str]:
    """Strip SenseVoice language/emotion/event tags. Returns text, language."""
    detected = "auto"
    text = raw or ""
    for tag, lang in _LANG_TAGS.items():
        if tag in text:
            detected = lang
            text = text.replace(tag, "")
            break
    text = _HAN_KANA_GAP_RE.sub("", _TAG_RE.sub("", text)).strip()
    return text, detected


def available_providers() -> tuple[str, ...]:
    """CPU, plus CUDA or DirectML only when this sherpa-onnx build ships them."""
    global _PROVIDER_CACHE
    if _PROVIDER_CACHE is not None:
        return _PROVIDER_CACHE
    found = ["cpu"]
    try:
        import sherpa_onnx

        root = Path(sherpa_onnx.__file__).resolve().parent
        names = [path.name.lower() for path in root.rglob("*") if path.is_file()]
        blob = " ".join(names)
        if "cuda" in blob or "cudnn" in blob:
            found.append("cuda")
        if "directml" in blob or "dml.dll" in blob:
            found.append("directml")
    except Exception:
        log.debug("sherpa-onnx provider probe failed", exc_info=True)
    _PROVIDER_CACHE = tuple(dict.fromkeys(found))
    return _PROVIDER_CACHE


def resolve_provider(device: str | None) -> str:
    text = str(device or "cpu").split(" (", 1)[0].strip().lower()
    if "directml" in text or text.startswith("dml"):
        requested = "directml"
    elif text.startswith("cuda"):
        requested = "cuda"
    else:
        requested = "cpu"
    if requested in available_providers():
        return requested
    if requested != "cpu":
        log.info("sherpa-onnx provider %s is not in this build, using CPU", requested)
    return "cpu"


class SherpaOnnxEngine:
    """Offline sherpa-onnx ASR. The worker process owns one instance."""

    def __init__(
        self,
        model_key: str | None = None,
        device: str = "cpu",
        language: str = "auto",
        model_dir: str | Path | None = None,
    ):
        self.model_key = normalize_sherpa_model_key(model_key)
        self.profile = sherpa_profile(self.model_key)
        self.model_dir = Path(model_dir) if model_dir else sherpa_model_dir(self.model_key)
        self.language = self._normalize_language(language)
        self._model_path, self._tokens_path = self._resolve_files()
        self._provider = resolve_provider(device)
        self.effective_device = self._provider
        self._recognizer = self._build_recognizer(self._provider)
        log.info(
            "Sherpa loaded: %s on %s (dir=%s)",
            self.model_key,
            self._provider,
            self.model_dir,
        )

    def _normalize_language(self, language: str | None) -> str:
        value = (language or "auto").strip().lower()
        if value in _SENSE_LANGUAGES:
            return value
        if value and value != "auto":
            log.info("Sherpa language %s is unsupported, using auto", value)
        return "auto"

    def _resolve_files(self) -> tuple[Path, Path]:
        profile = self.profile
        names = [profile["model_filename"], *profile.get("model_alternates", [])]
        model = find_named(self.model_dir, names)
        tokens = find_named(self.model_dir, [profile["tokens_filename"]])
        if model is None or tokens is None:
            raise FileNotFoundError(f"Sherpa model files missing in {self.model_dir}")
        return model, tokens

    def _factory(self, sherpa_onnx, provider: str):
        threads = min(4, os.cpu_count() or 1)
        kind = self.profile["kind"]
        if kind == "sense_voice":
            return sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(self._model_path),
                tokens=str(self._tokens_path),
                num_threads=threads,
                use_itn=True,
                debug=False,
                provider=provider,
                language=self.language,
            )
        if kind == "paraformer":
            return sherpa_onnx.OfflineRecognizer.from_paraformer(
                paraformer=str(self._model_path),
                tokens=str(self._tokens_path),
                num_threads=threads,
                debug=False,
                provider=provider,
            )
        raise ValueError(f"Unsupported sherpa model kind: {kind}")

    def _build_recognizer(self, provider: str):
        import sherpa_onnx

        attempts = [provider] if provider == "cpu" else [provider, "cpu"]
        last_error: Exception | None = None
        for candidate in attempts:
            try:
                recognizer = self._factory(sherpa_onnx, candidate)
                self._provider = candidate
                return recognizer
            except Exception as exc:
                last_error = exc
                log.warning("sherpa-onnx provider %s failed: %s", candidate, exc)
        if last_error is None:
            raise RuntimeError("sherpa-onnx recognizer was not created")
        raise last_error

    def set_language(self, language: str):
        normalized = self._normalize_language(language)
        if normalized == self.language:
            return
        old = self.language
        self.language = normalized
        log.info("Sherpa language: %s -> %s", old, self.language)
        if self.profile["kind"] == "sense_voice":
            self._recognizer = self._build_recognizer(self._provider)

    def unload(self):
        self._recognizer = None

    def transcribe(self, audio: np.ndarray) -> dict | None:
        if self._recognizer is None:
            raise RuntimeError("Sherpa recognizer is not loaded")
        samples = np.asarray(audio, dtype=np.float32)
        if samples.ndim > 1:
            samples = samples.reshape(-1)
        samples = np.ascontiguousarray(samples)
        if samples.size == 0:
            return None

        stream = self._recognizer.create_stream()
        try:
            stream.accept_waveform(SAMPLE_RATE, samples)
        except TypeError:
            stream.accept_waveform(SAMPLE_RATE, samples.tolist())
        self._recognizer.decode_stream(stream)
        result = stream.result
        raw = getattr(result, "text", "") or ""
        text, detected = clean_sensevoice_text(raw)
        lang = str(getattr(result, "lang", "") or "")
        lang = lang.replace("<|", "").replace("|>", "").strip().lower()
        if lang in _LANG_TAGS.values():
            detected = lang
        if not text:
            return None
        payload = {
            "text": text,
            "language": detected,
            "language_name": detected,
        }
        words = merge_token_timestamps(
            getattr(result, "tokens", None),
            getattr(result, "timestamps", None),
            getattr(result, "durations", None),
            audio_end=samples.size / SAMPLE_RATE,
        )
        if words:
            payload["words"] = words
        return payload
