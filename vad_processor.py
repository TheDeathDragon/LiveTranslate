import logging
import collections

import numpy as np

log = logging.getLogger("LiveTranslate.VAD")


class OnnxSilero:
    """Silero VAD chunk confidence via onnxruntime. Keeps state across chunks."""

    def __init__(self, path, sample_rate=16000, session=None):
        self.sample_rate = sample_rate
        self._window = 512 if sample_rate == 16000 else 256
        self._context_size = 64 if sample_rate == 16000 else 32
        if session is None:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            try:
                session = ort.InferenceSession(
                    str(path), sess_options=opts, providers=["CPUExecutionProvider"]
                )
            except Exception:
                session = ort.InferenceSession(str(path), sess_options=opts)
        self._session = session
        self._inputs = list(session.get_inputs())
        self._input_names = [item.name for item in self._inputs]
        self._state = self._zeros_state()
        self._context = np.zeros((1, self._context_size), dtype=np.float32)
        self._use_context = self._needs_context()

    def _zeros_state(self) -> np.ndarray:
        for item in self._inputs:
            if item.name != "state":
                continue
            shape = []
            for dim in item.shape:
                shape.append(dim if isinstance(dim, int) and dim > 0 else 1)
            if shape:
                return np.zeros(shape, dtype=np.float32)
        return np.zeros((2, 1, 128), dtype=np.float32)

    def _needs_context(self) -> bool:
        if "state" not in self._input_names or self._state.shape[-1] < 128:
            return False
        audio_input = next((item for item in self._inputs if item.name == "input"), None)
        if audio_input is None or not audio_input.shape:
            return True
        last = audio_input.shape[-1]
        if isinstance(last, int) and last > 0:
            return last != self._window
        return True

    def confidence(self, audio_chunk: np.ndarray) -> float:
        audio = np.asarray(audio_chunk, dtype=np.float32).reshape(-1)
        if audio.size < self._window:
            audio = np.pad(audio, (0, self._window - audio.size))
        else:
            audio = audio[: self._window]
        window = audio.reshape(1, -1)
        if self._use_context:
            fed = np.concatenate([self._context, window], axis=1)
        else:
            fed = window
        feeds = {}
        for name in self._input_names:
            if name == "input":
                feeds[name] = fed
            elif name == "state":
                feeds[name] = self._state
            elif name == "sr":
                feeds[name] = np.array(self.sample_rate, dtype=np.int64)
            elif name in ("h", "c"):
                feeds[name] = self._state
        values = self._session.run(None, feeds)
        prob = float(np.asarray(values[0]).reshape(-1)[-1])
        state = None
        for value in values[1:]:
            arr = np.asarray(value)
            if arr.shape == self._state.shape:
                state = arr.astype(np.float32, copy=False)
                break
        if state is None and len(values) > 1:
            state = np.asarray(values[1], dtype=np.float32)
        if state is not None:
            self._state = state
        if self._use_context:
            self._context = fed[:, -self._context_size :]
        return prob


AUTO_MAX_RANGE = (3.0, 8.0)
AUTO_MAX_START = 5.0
AUTO_MAX_CONTINUOUS = 4.0


class VADProcessor:
    def __init__(
        self,
        sample_rate=16000,
        threshold=0.50,
        min_speech_duration=1.0,
        max_speech_duration=15.0,
        chunk_duration=0.032,
    ):
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.energy_threshold = 0.02
        self.min_speech_samples = int(min_speech_duration * sample_rate)
        self.max_speech_samples = int(max_speech_duration * sample_rate)
        self._fixed_max_samples = self.max_speech_samples
        self._max_mode = "fixed"
        self._utterance_samples = 0
        self._utterance_continuous = 0
        # (seconds, False) per utterance ended by a pause, (None, True) per AUTO_MAX_RANGE[1] of nonstop speech
        self._utterance_history = collections.deque(maxlen=20)
        self._chunk_duration = chunk_duration
        self.mode = "silero"
        self._requested_mode = "silero"
        self._silero_backend = None
        self._onnx = None
        self._model = None
        self._torch = None
        self._init_silero()

        self._speech_buffer = []
        self._confidence_history = []
        self._speech_samples = 0
        self._is_speaking = False
        self._silence_counter = 0
        self._was_trimmed = False

        # Keeps onset consonants that precede the VAD trigger.
        self._pre_speech_chunks = 3
        self._pre_buffer = collections.deque(maxlen=self._pre_speech_chunks)

        self._silence_mode = "auto"
        self._fixed_silence_dur = 0.8
        self._silence_limit = self._seconds_to_chunks(0.8)

        # (buffer_seconds, silence_multiplier): longer buffers split on shorter pauses.
        self._progressive_tiers = [
            (3.0, 1.0),
            (6.0, 0.5),
            (10.0, 0.25),
        ]

        self._pause_history = collections.deque(maxlen=50)
        self._adaptive_min = 0.3
        self._adaptive_max = 2.0

        self.last_confidence = 0.0

    def _seconds_to_chunks(self, seconds: float) -> int:
        return max(1, round(seconds / self._chunk_duration))

    def _update_adaptive_limit(self):
        if len(self._pause_history) < 3:
            return
        pauses = sorted(self._pause_history)
        idx = int(len(pauses) * 0.75)
        p75 = pauses[min(idx, len(pauses) - 1)]
        target = max(self._adaptive_min, min(self._adaptive_max, p75 * 1.2))
        new_limit = self._seconds_to_chunks(target)
        if new_limit != self._silence_limit:
            log.debug(
                f"Adaptive silence: {target:.2f}s ({new_limit} chunks), P75={p75:.2f}s"
            )
            self._silence_limit = new_limit

    def _update_auto_max(self, step: bool = True):
        hist = list(self._utterance_history)
        if len(hist) < 4:
            return
        natural = sorted(d for d, forced in hist if not forced)
        continuous_ratio = 1 - len(natural) / len(hist)
        if len(natural) >= 3 and continuous_ratio < 0.5:
            target = natural[min(len(natural) - 1, int(len(natural) * 0.75))] * 1.2
        else:
            target = AUTO_MAX_CONTINUOUS
        lo = max(AUTO_MAX_RANGE[0], self.min_speech_samples / self.sample_rate + 1.0)
        target = max(lo, min(AUTO_MAX_RANGE[1], target))
        current = self.max_speech_samples / self.sample_rate
        new = current + max(-0.5, min(0.5, target - current)) if step else target
        if abs(new - current) >= 0.05:
            self.max_speech_samples = int(new * self.sample_rate)
            log.info(f"Auto max speech: {new:.1f}s (target {target:.1f}s, continuous {continuous_ratio:.0%})")

    def _record_utterance(self, seconds, continuous: bool):
        self._utterance_history.append((seconds, continuous))
        if self._max_mode == "auto":
            self._update_auto_max()

    def _end_utterance(self, record: bool):
        if record and self._utterance_samples and not self._utterance_continuous:
            self._record_utterance(self._utterance_samples / self.sample_rate, False)
        self._utterance_samples = 0
        self._utterance_continuous = 0

    def update_settings(self, settings: dict):
        requested = settings.get("vad_mode")
        # Retry a failed Silero load only when the requested mode changes, not on every save.
        if requested is not None and requested != self._requested_mode:
            self._requested_mode = requested
            self.mode = requested
            if requested == "silero":
                self._init_silero()
        if "vad_threshold" in settings:
            self.threshold = settings["vad_threshold"]
        if "energy_threshold" in settings:
            self.energy_threshold = settings["energy_threshold"]
        if "min_speech_duration" in settings:
            self.min_speech_samples = int(
                settings["min_speech_duration"] * self.sample_rate
            )
        if "max_speech_duration" in settings:
            self._fixed_max_samples = int(settings["max_speech_duration"] * self.sample_rate)
            if self._max_mode == "fixed":
                self.max_speech_samples = self._fixed_max_samples
        mode = settings.get("max_speech_mode")
        if mode in ("auto", "fixed") and mode != self._max_mode:
            self._max_mode = mode
            if mode == "auto":
                self.max_speech_samples = int(AUTO_MAX_START * self.sample_rate)
                self._update_auto_max(step=False)
            else:
                self.max_speech_samples = self._fixed_max_samples
        if "silence_mode" in settings:
            self._silence_mode = settings["silence_mode"]
        if "silence_duration" in settings:
            self._fixed_silence_dur = settings["silence_duration"]
            if self._silence_mode == "fixed":
                self._silence_limit = self._seconds_to_chunks(self._fixed_silence_dur)
        log.info(
            f"VAD settings updated: mode={self.mode}, threshold={self.threshold}, "
            f"max={self._max_mode} {self.max_speech_samples / self.sample_rate:.1f}s, "
            f"silence={self._silence_mode} "
            f"({self._silence_limit} chunks = {self._silence_limit * self._chunk_duration:.2f}s)"
        )

    def _init_silero(self):
        if self._silero_backend:
            return
        try:
            from model_manager import silero_onnx_path

            path = silero_onnx_path()
            if path.is_file():
                self._onnx = OnnxSilero(path, self.sample_rate)
                self._silero_backend = "onnx"
                log.info("Silero VAD backend: onnx (%s)", path)
                return
        except Exception:
            log.warning("ONNX Silero failed to load", exc_info=True)
        try:
            self._load_torch_silero()
        except Exception:
            log.warning("Torch Silero failed to load", exc_info=True)
            self._silero_backend = None
            self.mode = "energy"
            log.warning("Silero VAD unavailable; using energy mode")
            return
        self._silero_backend = "torch"
        log.info("Silero VAD backend: torch")

    def _load_torch_silero(self):
        import torch

        torch.set_num_threads(1)
        try:
            from silero_vad import load_silero_vad
        except ImportError:
            model, _ = torch.hub.load(
                repo_or_dir="snakers4/silero-vad:master",
                model="silero_vad",
                trust_repo=True,
            )
        else:
            model = load_silero_vad()
        model.eval()
        self._torch = torch
        self._model = model

    def _silero_confidence(self, audio_chunk: np.ndarray) -> float:
        if self._silero_backend == "onnx" and self._onnx is not None:
            return self._onnx.confidence(audio_chunk)
        if self._silero_backend == "torch" and self._model is not None:
            window_size = 512 if self.sample_rate == 16000 else 256
            chunk = audio_chunk[:window_size]
            if len(chunk) < window_size:
                chunk = np.pad(chunk, (0, window_size - len(chunk)))
            torch = self._torch
            with torch.inference_mode():
                tensor = torch.from_numpy(chunk).float()
                return float(self._model(tensor, self.sample_rate).item())
        return self._energy_confidence(audio_chunk)

    def _energy_confidence(self, audio_chunk: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(audio_chunk**2)))
        return min(1.0, rms / (self.energy_threshold * 2))

    def _get_confidence(self, audio_chunk: np.ndarray) -> float:
        if self.mode == "silero":
            return self._silero_confidence(audio_chunk)
        elif self.mode == "energy":
            return self._energy_confidence(audio_chunk)
        return 1.0

    def _get_effective_silence_limit(self) -> int:
        buf_seconds = self._speech_samples / self.sample_rate
        multiplier = 1.0
        for tier_sec, tier_mult in self._progressive_tiers:
            if buf_seconds < tier_sec:
                break
            multiplier = tier_mult
        effective = max(1, round(self._silence_limit * multiplier))
        return effective

    def process_chunk(self, audio_chunk: np.ndarray):
        confidence = self._get_confidence(audio_chunk)
        self.last_confidence = confidence

        effective_threshold = self.threshold if self.mode == "silero" else 0.5
        eff_silence_limit = self._get_effective_silence_limit()

        if confidence >= effective_threshold:
            if self._is_speaking and self._silence_counter > 0:
                pause_dur = self._silence_counter * self._chunk_duration
                if pause_dur >= 0.1:
                    self._pause_history.append(pause_dur)
                    if self._silence_mode == "auto":
                        self._update_adaptive_limit()

            if not self._is_speaking:
                # Pre-speech chunks get the threshold as confidence so they never form a false valley.
                for pre_chunk in self._pre_buffer:
                    self._speech_buffer.append(pre_chunk)
                    self._confidence_history.append(effective_threshold)
                    self._speech_samples += len(pre_chunk)
                    self._utterance_samples += len(pre_chunk)
                self._pre_buffer.clear()

            self._is_speaking = True
            self._silence_counter = 0
            self._speech_buffer.append(audio_chunk)
            self._confidence_history.append(confidence)
            self._speech_samples += len(audio_chunk)
            self._utterance_samples += len(audio_chunk)
        elif self._is_speaking:
            self._silence_counter += 1
            self._speech_buffer.append(audio_chunk)
            self._confidence_history.append(confidence)
            self._speech_samples += len(audio_chunk)
            self._utterance_samples += len(audio_chunk)
        else:
            self._pre_buffer.append(audio_chunk)

        if self._speech_samples >= self.max_speech_samples:
            return self._split_at_best_pause()

        if self._is_speaking and self._silence_counter >= eff_silence_limit:
            if self._speech_samples >= self.min_speech_samples:
                segment = self._flush_segment()
                self._end_utterance(segment is not None)
                return segment
            elif self._was_trimmed:
                # Interim ASR already committed the head; the remainder must not be dropped.
                log.debug(
                    f"Short segment after trim ({self._speech_samples / self.sample_rate:.1f}s), "
                    f"force flushing for interim final"
                )
                segment = self.force_flush()
                self._end_utterance(True)
                return segment
            else:
                # Too short: keep the buffer so it merges with the next speech onset.
                log.debug(
                    f"Short segment {self._speech_samples / self.sample_rate:.1f}s "
                    f"< min {self.min_speech_samples / self.sample_rate:.1f}s, "
                    f"keeping for merge"
                )
                self._is_speaking = False
                self._silence_counter = 0
                return None

        return None

    def _find_best_split_index(self) -> int:
        """Chunk index at the lowest valley of the smoothed confidence, or -1.
        Works even when the speaker never fully pauses (fast commentary)."""
        n = len(self._confidence_history)
        if n < 4:
            return -1

        smooth_win = min(5, n // 2)
        smoothed = []
        for i in range(n):
            lo = max(0, i - smooth_win // 2)
            hi = min(n, i + smooth_win // 2 + 1)
            smoothed.append(sum(self._confidence_history[lo:hi]) / (hi - lo))

        # Only the latter 70% so the first part is not cut too short.
        search_start = max(1, n * 3 // 10)

        min_val = float("inf")
        min_idx = -1
        for i in range(search_start, n):
            if smoothed[i] <= min_val:
                min_val = smoothed[i]
                min_idx = i

        if min_idx <= 0:
            return -1

        avg_conf = sum(smoothed[search_start:]) / max(1, n - search_start)
        dip_ratio = min_val / max(avg_conf, 1e-6)

        effective_threshold = self.threshold if self.mode == "silero" else 0.5
        if min_val < effective_threshold or dip_ratio < 0.8:
            log.debug(
                f"Split point at chunk {min_idx}/{n}: "
                f"smoothed={min_val:.3f}, avg={avg_conf:.3f}, dip_ratio={dip_ratio:.2f}"
            )
            return min_idx

        if min_val < avg_conf:
            log.debug(
                f"Split point (fallback) at chunk {min_idx}/{n}: "
                f"smoothed={min_val:.3f}, avg={avg_conf:.3f}"
            )
            return min_idx

        return -1

    def _split_at_best_pause(self):
        """Emit the buffer up to the best pause and keep the remainder accumulating."""
        if not self._speech_buffer:
            return None

        while self._utterance_samples > (self._utterance_continuous + 1) * AUTO_MAX_RANGE[1] * self.sample_rate:
            self._utterance_continuous += 1
            self._record_utterance(None, True)
        split_idx = self._find_best_split_index()

        if split_idx <= 0:
            log.info(
                f"Max duration reached, no good split point, "
                f"hard flush {self._speech_samples / self.sample_rate:.1f}s"
            )
            return self._flush_segment()

        first_bufs = self._speech_buffer[:split_idx]
        remain_bufs = self._speech_buffer[split_idx:]
        remain_confs = self._confidence_history[split_idx:]

        first_samples = sum(len(b) for b in first_bufs)
        remain_samples = sum(len(b) for b in remain_bufs)

        log.info(
            f"Max duration split at {first_samples / self.sample_rate:.1f}s, "
            f"keeping {remain_samples / self.sample_rate:.1f}s remainder"
        )

        segment = np.concatenate(first_bufs)

        self._speech_buffer = remain_bufs
        self._confidence_history = remain_confs
        self._speech_samples = remain_samples
        self._is_speaking = True
        self._silence_counter = 0

        return segment

    def _flush_segment(self):
        if not self._speech_buffer:
            return None
        if len(self._confidence_history) >= 4:
            effective_threshold = self.threshold if self.mode == "silero" else 0.5
            voiced = sum(
                1 for c in self._confidence_history if c >= effective_threshold
            )
            density = voiced / len(self._confidence_history)
            if density < 0.25:
                dur = self._speech_samples / self.sample_rate
                log.debug(
                    f"Low speech density {density:.0%} ({voiced}/{len(self._confidence_history)}), "
                    f"discarding {dur:.1f}s segment"
                )
                self._reset()
                return None
        segment = np.concatenate(self._speech_buffer)
        self._reset()
        return segment

    def _reset(self):
        self._speech_buffer = []
        self._confidence_history = []
        self._speech_samples = 0
        self._is_speaking = False
        self._silence_counter = 0
        self._was_trimmed = False

    def peek_buffer(self):
        """(audio, duration) of the current buffer without flushing, or None."""
        if not self._speech_buffer or not self._is_speaking:
            return None
        audio = np.concatenate(self._speech_buffer)
        duration = self._speech_samples / self.sample_rate
        return audio, duration

    def trim_front(self, n_samples: int):
        if n_samples <= 0:
            return
        removed = 0
        while self._speech_buffer and removed < n_samples:
            chunk = self._speech_buffer[0]
            if removed + len(chunk) <= n_samples:
                self._speech_buffer.pop(0)
                self._confidence_history.pop(0)
                removed += len(chunk)
            else:
                keep = removed + len(chunk) - n_samples
                self._speech_buffer[0] = chunk[-keep:]
                removed = n_samples
        self._speech_samples = sum(len(b) for b in self._speech_buffer)
        self._was_trimmed = True
        log.debug(f"trim_front: removed {removed} samples, remaining {self._speech_samples / self.sample_rate:.2f}s")

    def force_flush(self):
        """Flush regardless of min_speech_samples."""
        if not self._speech_buffer:
            return None
        segment = np.concatenate(self._speech_buffer)
        self._reset()
        return segment

    def flush(self):
        self._end_utterance(False)
        if self._speech_samples >= self.min_speech_samples:
            return self._flush_segment()
        self._reset()
        return None
