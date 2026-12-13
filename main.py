"""LiveTranslate entry point: loopback capture -> VAD -> ASR worker -> LLM translation -> overlay."""

import atexit
import sys
import signal
import logging
import threading
import queue
import gc
from concurrent.futures import ThreadPoolExecutor
import yaml
import time
import numpy as np
from pathlib import Path
from datetime import datetime

from model_manager import (
    DEFAULT_ASR_ENGINE,
    DEFAULT_FUNASR_MODEL,
    DEFAULT_SHERPA_MODEL,
    apply_cache_env,
    asr_cache_model,
    engine_available,
    funasr_display_name,
    funasr_supports_padding,
    get_missing_models,
    is_asr_cached,
    sherpa_display_name,
    suggest_fallback_asr_engine,
    ASR_DISPLAY_NAMES,
    local_faster_whisper_display_name,
    migrate_to_sherpa,
    ASR_MIGRATION_VERSION,
    normalize_asr_engine_selection,
    normalize_funasr_model_key,
    normalize_sherpa_model_key,
    resolve_custom_whisper_model,
)

# Set cache env BEFORE importing torch so TORCH_HOME is respected
apply_cache_env()
import asr_runtime

asr_runtime.activate()

import os

# torch must be imported before Qt to avoid DLL conflicts on Windows.
# A torch-free install skips it and runs the sherpa-onnx engine.
try:
    import torch  # noqa: F401
except ImportError:
    torch = None

import openai

from audio_capture import AudioCapture
from vad_processor import VADProcessor
from asr_client import ASRClient, ASRWorkerError, ASRWorkerExited, ASRWorkerTimeout
import local_mt
from translator import (
    migrate_deepseek_models,
    Translator,
    RepetitionError,
    ThinkingBudgetError,
    format_translate_error,
)
from transcript_writer import TranscriptWriter

from PySide6.QtWidgets import QApplication, QSystemTrayIcon, QMenu, QDialog
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtCore import QEventLoop, QTimer

from app_icon import create_app_icon

from local_agreement import HypothesisBuffer, detokenize, prefix_token_count, tokenize
from subtitle_overlay import SubtitleOverlay
from subtitle_window import TENTATIVE_SENTENCE_ID, SubtitleWindow
import web_subtitles
from log_window import LogWindow, RedactFilter
from control_panel import (
    ControlPanel,
    SETTINGS_FILE,
    _load_saved_settings,
    _save_settings,
)
from dialogs import (
    SetupWizardDialog,
    ModelDownloadDialog,
    _ModelLoadDialog,
)
from i18n import t, set_lang, LANGUAGES, COMMON_LANG_CODES
import ui_kit
from paths import bundle_dir, logs_dir, transcripts_dir

_NO_PENDING = object()

_EXPECTED_TRANSLATE_ERRORS = (
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.AuthenticationError,
    openai.APIStatusError,
    TimeoutError,
    ConnectionError,
)


def setup_logging():
    log_dir = logs_dir()
    log_dir.mkdir(exist_ok=True)
    log_file = log_dir / f"livetrans_{datetime.now():%Y%m%d_%H%M%S}.log"

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    file_handler.setFormatter(fmt)
    handlers = [file_handler]
    if sys.stdout is not None:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(fmt)
        handlers.append(console_handler)
    for handler in handlers:
        handler.addFilter(RedactFilter())

    logging.basicConfig(level=logging.DEBUG, handlers=handlers)

    for noisy in (
        "httpcore",
        "httpx",
        "openai",
        "filelock",
        "huggingface_hub",
        "funasr",
        "modelscope",
        "onnxruntime",
    ):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    logging.info(f"Log file: {log_file}")

    # FunASR/ModelScope spam the root logger; suppress after our own init log
    logging.getLogger().setLevel(logging.WARNING)
    logging.getLogger("LiveTranslate").setLevel(logging.DEBUG)

    _logger = logging.getLogger("LiveTranslate")

    def _excepthook(exc_type, exc_value, exc_tb):
        _logger.critical("Uncaught exception", exc_info=(exc_type, exc_value, exc_tb))
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = _excepthook

    def _thread_excepthook(args):
        _logger.critical(
            f"Uncaught exception in thread {args.thread}",
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    threading.excepthook = _thread_excepthook

    return _logger


log = logging.getLogger("LiveTranslate")


def load_config():
    config_path = bundle_dir() / "config.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


FINAL_COMMA_SPLIT_CHARS = 150


_ASR_SETTING_KEYS = (
    "asr_engine",
    "asr_device",
    "whisper_model_size",
    "funasr_model",
    "sherpa_model",
    "remote_asr_url",
    "hub",
)


def _is_noise_segment(seg_seconds: float, text: str) -> bool:
    if seg_seconds >= 2.0 and sum(1 for c in text if c.isalnum()) <= 3:
        log.debug(f"Noise filter: {seg_seconds:.1f}s segment produced only '{text}', skipping")
        return True
    return False


class LiveTranslateApp:
    def __init__(self, config):
        self._config = config
        self._running = False
        self._paused = False
        self._asr_ready = False

        self._audio = AudioCapture(
            device=config["audio"].get("device"),
            sample_rate=config["audio"]["sample_rate"],
            chunk_duration=config["audio"]["chunk_duration"],
        )
        self._vad = VADProcessor(
            sample_rate=config["audio"]["sample_rate"],
            threshold=config["asr"]["vad_threshold"],
            min_speech_duration=config["asr"]["min_speech_duration"],
            max_speech_duration=config["asr"]["max_speech_duration"],
            chunk_duration=config["audio"]["chunk_duration"],
        )
        self._asr_type = None
        self._asr = None
        self._asr_signature = None
        self._asr_request = None
        self._asr_switching = False
        self._asr_config = None
        self._asr_error_count = 0
        self._asr_device = config["asr"]["device"]
        self._whisper_model_size = config["asr"]["model_size"]
        self._funasr_model_key = normalize_funasr_model_key(
            config["asr"].get("funasr_model", DEFAULT_FUNASR_MODEL)
        )
        self._asr_lock = threading.RLock()
        self._vad_lock = threading.Lock()
        # Qt-thread setting changes are applied by the ASR thread before its next
        # transcribe so the UI never blocks on a busy worker pipe. Padding is keyed by
        # engine type because one save updates funasr and whisper padding together.
        self._asr_pending_lock = threading.Lock()
        self._asr_pending_language = _NO_PENDING
        self._asr_pending_padding = {}
        # Bumped on every (de)activation so a slow background restart can tell a newer
        # engine switch superseded it.
        self._asr_restart_state = None
        self._asr_restart_count = 0
        self._asr_restart_max = 3
        self._asr_generation = 0
        self._asr_recycling = False
        # Recycle the worker once its RSS grows this far past the post-load baseline,
        # bounding native-side leaks in the long-lived worker process.
        self._asr_worker_baseline_mb = None
        self._asr_recycle_delta_mb = 2048
        self._target_language = config["translation"]["target_language"]
        self._translator = Translator(
            api_base=config["translation"]["api_base"],
            api_key=config["translation"]["api_key"],
            model=config["translation"]["model"],
            target_language=self._target_language,
            max_tokens=config["translation"]["max_tokens"],
            temperature=config["translation"]["temperature"],
            streaming=config["translation"]["streaming"],
            system_prompt=config["translation"].get("system_prompt"),
        )
        self._translator.set_context_turns(
            config["translation"].get("context_window", 0)
        )
        self._overlay = None
        self._local_server = local_mt.LocalServer()
        self._model_gen = 0
        self._active_local = None
        self._stable_subtitles = False
        self._subwin = None
        self._obs = web_subtitles.SubtitleServer()
        self._panel = None
        self._capture_thread = None
        self._asr_thread = None
        self._asr_queue = queue.Queue(maxsize=16)
        self._tl_executor = ThreadPoolExecutor(max_workers=8)

        self._transcript = TranscriptWriter(transcripts_dir())

        import psutil
        self._mem_proc = psutil.Process(os.getpid())
        self._worker_proc = None
        self._mem_baseline_mb = self._mem_proc.memory_info().rss / 1024 / 1024
        self._mem_last_mb = self._mem_baseline_mb
        self._mem_asr_call_count = 0
        self._mem_periodic_timer = None
        # Warn once when main + ASR worker RSS exceeds this; native caches in the
        # worker are not reclaimable by Python GC.
        self._mem_threshold_mb = 4096
        self._mem_warned = False
        self._mem_warning_callback = None

        self._asr_count = 0
        self._translate_count = 0
        self._total_prompt_tokens = 0
        self._total_completion_tokens = 0
        self._input_price = 0.0
        self._output_price = 0.0
        self._msg_id = 0

        self._incremental_enabled = False
        self._interim_interval = 2.0
        self._asr_stabilization = "agreement"
        self._reset_interim_state()

    def set_overlay(self, overlay: SubtitleOverlay):
        self._overlay = overlay

    def set_subtitle_window(self, subwin: SubtitleWindow):
        self._subwin = subwin

    def _publish_obs(self, event: dict):
        server = getattr(self, "_obs", None)
        if server is None or not getattr(server, "running", False):
            return
        try:
            server.publish(event)
        except Exception:
            log.debug("OBS publish failed", exc_info=True)

    def clear_subtitles(self):
        if self._subwin:
            self._subwin.clear()
        self._publish_obs({"type": "clear"})

    def apply_obs_settings(self, settings):
        settings = dict(settings or {})
        enabled = bool(settings.get("obs_enabled"))
        try:
            port = int(settings.get("obs_port") or web_subtitles.DEFAULT_PORT)
        except (TypeError, ValueError):
            port = web_subtitles.DEFAULT_PORT
        port = max(1, min(65535, port))
        host = "0.0.0.0" if settings.get("obs_lan") else "127.0.0.1"
        server = self._obs
        if not enabled:
            server.stop()
        else:
            restart = (not server.running) or server.host != host or server.port != port
            if restart and not server.start(host, port):
                log.warning(
                    f"OBS browser source did not start ({server.status}) on {host}:{port}"
                )
        server.set_style(settings)
        self._report_obs_status()

    def _report_obs_status(self):
        panel = self._panel
        if panel is None:
            return
        server = self._obs
        panel.set_obs_status(server.status, server.url, server.port)

    def _shutdown_obs(self):
        server = getattr(self, "_obs", None)
        if server is None:
            return
        try:
            server.stop()
        except Exception:
            log.debug("OBS stop failed", exc_info=True)

    def set_panel(self, panel: ControlPanel):
        self._panel = panel
        panel.settings_changed.connect(self._on_settings_changed)
        panel.model_changed.connect(self._on_model_changed)
        panel.models_list_changed.connect(self._on_models_list_changed)

    def _on_models_list_changed(self, models: list, active_idx: int):
        if self._overlay:
            self._overlay.set_models(models, active_idx)

    def _on_settings_changed(self, settings):
        self._vad.update_settings(settings)
        if "subtitle_stability" in settings:
            self._stable_subtitles = settings["subtitle_stability"] == "stable"
        if "style" in settings and self._overlay:
            self._overlay.apply_style(settings["style"])
        if "asr_language" in settings:
            self._set_asr_language(settings["asr_language"])
        if "sensevoice_pad_seconds" in settings:
            self._set_asr_padding("funasr", settings["sensevoice_pad_seconds"])
        if "whisper_pad_seconds" in settings:
            self._set_asr_padding("whisper", settings["whisper_pad_seconds"])
        asr_request = tuple(settings.get(key) for key in _ASR_SETTING_KEYS)
        if any(key in settings for key in _ASR_SETTING_KEYS) and asr_request != self._asr_request:
            self._asr_request = asr_request
            self._switch_asr_engine(
                settings.get(
                    "asr_engine",
                    self._asr_type or self._config["asr"].get("asr_engine", DEFAULT_ASR_ENGINE),
                )
            )
        if "audio_device" in settings:
            old_device = self._audio._device_name
            self._audio.set_device(settings["audio_device"])
            if old_device != settings.get("audio_device"):
                self._vad.flush()
                self._vad._reset()
                if self._overlay:
                    self._overlay.update_monitor(0.0, 0.0)
        if "mic_device" in settings:
            self._audio.set_mic_device(settings["mic_device"])
        if "incremental_asr" in settings:
            self._incremental_enabled = settings["incremental_asr"]
        if "interim_interval" in settings:
            self._interim_interval = settings["interim_interval"]
        if "asr_stabilization" in settings:
            mode = settings.get("asr_stabilization") or "agreement"
            if mode != self._asr_stabilization:
                self._asr_stabilization = mode
                self._agreement = HypothesisBuffer()
                self._prompt_context = ""
                self._clear_tentative_display()
        if "target_language" in settings:
            self._target_language = settings["target_language"]
            if self._overlay:
                self._overlay.set_target_language(self._target_language)
        if "timeout" in settings and self._translator:
            self._translator.set_timeout(settings["timeout"])
        if any(k.startswith("transcript_") or k == "auto_save_transcript" for k in settings):
            self._transcript.configure(settings)

    def _mark_asr_unavailable(self, reason: str, client=None):
        with self._asr_lock:
            current = client or self._asr
            if client is not None and self._asr is not client:
                return
            self._asr_ready = False
            self._asr = None
            self._asr_type = None
            self._asr_signature = None
            self._asr_config = None
            self._asr_error_count = 0
            self._asr_restart_state = None
            self._asr_worker_baseline_mb = None
            self._asr_generation += 1
        if current is not None:
            try:
                current.shutdown()
            except Exception:
                try:
                    current.terminate()
                except Exception:
                    pass
        log.warning(f"ASR worker unavailable: {reason}")
        if self._overlay:
            self._overlay.update_asr_device("ASR unavailable")

    def _shutdown_asr_worker(self):
        with self._asr_lock:
            client = self._asr
            self._asr = None
            self._asr_ready = False
            self._asr_type = None
            self._asr_signature = None
            self._asr_config = None
            self._asr_error_count = 0
            self._asr_restart_state = None
            self._asr_worker_baseline_mb = None
            self._asr_generation += 1
        if client is not None:
            log.info(f"Shutting down ASR worker: pid={client.pid}")
            client.shutdown()

    def _set_asr_language(self, language: str):
        with self._asr_pending_lock:
            self._asr_pending_language = language

    def _set_asr_padding(self, engine_type: str, pad_seconds):
        with self._asr_pending_lock:
            self._asr_pending_padding[engine_type] = pad_seconds

    def _apply_pending_asr_settings(self, client, asr_type, funasr_key):
        """Apply deferred language/padding on the ASR thread, just before a transcribe.
        A pending value is cleared only once delivered; worker-death exceptions
        propagate with the pending intact so the restarted worker re-applies it. The
        applied value is written back into the restart config so an auto-restart or
        recycle does not revert a runtime override to the engine-switch-time value."""
        with self._asr_pending_lock:
            language = self._asr_pending_language
            pad_seconds = self._asr_pending_padding.get(asr_type, _NO_PENDING)
        if language is not _NO_PENDING:
            try:
                client.set_language(language)
            except ASRWorkerError as exc:
                log.warning(f"ASR language update failed: {exc}")
            self._update_restart_config(language=language)
            self._clear_pending_language(language)
        if pad_seconds is not _NO_PENDING:
            if not (asr_type == "funasr" and not funasr_supports_padding(funasr_key)):
                try:
                    client.set_input_padding(pad_seconds)
                except ASRWorkerError as exc:
                    log.warning(f"ASR padding update failed: {exc}")
                self._update_restart_config(pad_seconds=pad_seconds)
            self._clear_pending_padding(asr_type, pad_seconds)

    def _clear_pending_language(self, language):
        with self._asr_pending_lock:
            if self._asr_pending_language is language:
                self._asr_pending_language = _NO_PENDING

    def _clear_pending_padding(self, asr_type, pad_seconds):
        with self._asr_pending_lock:
            if self._asr_pending_padding.get(asr_type) == pad_seconds:
                del self._asr_pending_padding[asr_type]

    def _update_restart_config(self, **kwargs):
        with self._asr_lock:
            if self._asr_restart_state and self._asr_restart_state.get("config"):
                self._asr_restart_state["config"].update(kwargs)

    def _load_engine_client(self, config: dict):
        """Build the ASR backend for a worker config. Local engines run in an isolated
        worker subprocess (ASRClient); remote-whisper is a thin in-process HTTP client
        that needs no subprocess isolation (no native deps, no GPU model to load)."""
        if config.get("engine_type") == "remote-whisper":
            from asr_remote import RemoteASREngine

            url = config.get("remote_asr_url") or "http://127.0.0.1:8765"
            engine = RemoteASREngine(server_url=url)
            language = config.get("language")
            if language:
                engine.set_language(language)
            return engine
        return self._load_asr_client(config)

    def _load_asr_client(self, worker_config: dict) -> ASRClient:
        # Bounds how long a hung worker can stall the realtime path before it is
        # killed and restarted; VAD segments are short, so 60s is generous.
        client = ASRClient(worker_config, request_timeout=60.0)
        try:
            client.start()
            client.ready_info = client.wait_ready() or {}
            return client
        except Exception:
            client.shutdown()
            raise

    def _on_target_language_changed(self, lang: str):
        self._target_language = lang
        log.info(f"Target language: {lang}")
        if self._translator:
            self._translator.set_target_language(lang)
        if self._panel:
            self._panel.set_target_language(lang)

    def _on_model_changed(self, model_config: dict):
        self._model_gen += 1
        local_id = model_config.get("local")
        self._active_local = local_id
        if not local_id:
            self._local_server.stop()
            self._apply_model(model_config)
            return
        gen = self._model_gen
        if self._overlay:
            self._overlay.notify(t("local_mt_starting"), model_config.get("name", local_id), True)

        def work():
            try:
                self._local_server.start(local_id)
                cfg = dict(model_config, api_base=self._local_server.base_url)
            except Exception as e:
                if gen != self._model_gen:
                    return
                log.error(f"Local model failed to start: {e}")
                if self._overlay:
                    self._overlay.notify(t("local_mt_failed"), str(e)[-300:], False)
                return
            if gen != self._model_gen:
                if not self._active_local:
                    self._local_server.stop()
                return
            self._apply_model(cfg)
            if self._overlay:
                self._overlay.notify(t("local_mt_ready"), model_config.get("name", local_id), True)

        threading.Thread(target=work, daemon=True).start()

    def _apply_model(self, model_config: dict):
        log.info(
            f"Switching translator: {model_config['name']} ({model_config['model']})"
        )
        panel = self._panel.get_settings() if self._panel else {}
        prompt = panel.get("system_prompt") or self._config["translation"].get("system_prompt")
        old = self._translator
        self._translator = Translator.from_model(
            model_config,
            target_language=self._target_language,
            system_prompt=prompt,
            timeout=panel.get("timeout", 10),
            max_tokens=self._config["translation"]["max_tokens"],
            temperature=self._config["translation"]["temperature"],
            context_turns=self._config["translation"].get("context_window", 0),
        )
        if old is not None:
            old.close()
        self._input_price = model_config.get("input_price", 0)
        self._output_price = model_config.get("output_price", 0)

    def _restore_asr_engine_after_failed_download(
        self, requested_engine: str, settings: dict, hub: str, cache_model_key
    ):
        previous = self._asr_type
        if previous:
            funasr_model = self._funasr_model_key if previous == "funasr" else None
            self._write_asr_engine_setting(previous, funasr_model)
            log.info(f"Restored ASR engine setting to {previous}")
            return
        whisper_model = settings.get("whisper_model_size", cache_model_key)
        funasr_model = settings.get("funasr_model", self._funasr_model_key)
        patch = suggest_fallback_asr_engine(
            requested_engine,
            hub=hub,
            whisper_model=whisper_model,
            funasr_model=funasr_model,
        )
        if not patch:
            log.info("No cached ASR engine to fall back to")
            return
        self._write_asr_engine_setting(patch["asr_engine"], patch.get("funasr_model"))
        log.info(f"Falling back to cached ASR engine {patch['asr_engine']}")

    def _write_asr_engine_setting(self, engine: str, funasr_model: str | None = None):
        if self._panel is not None:
            self._panel.set_asr_engine(engine, funasr_model)

    def _switch_asr_engine(self, engine_type: str):
        if self._asr_switching:
            # A switch is waiting in a nested event loop; retry once it returns.
            QTimer.singleShot(300, lambda: self._switch_asr_engine(
                (self._panel.get_settings() if self._panel else {}).get("asr_engine", engine_type)
            ))
            return
        self._asr_switching = True
        try:
            self._switch_asr_engine_now(engine_type)
        finally:
            self._asr_switching = False

    def _switch_asr_engine_now(self, engine_type: str):
        settings = self._panel.get_settings() if self._panel else {}
        engine_type, funasr_model = normalize_asr_engine_selection(
            engine_type, settings.get("funasr_model", self._funasr_model_key)
        )
        device = settings.get("asr_device", self._asr_device)
        hub = "ms"
        download_proxy = "system"
        if self._panel:
            hub = settings.get("hub", "ms")
            download_proxy = settings.get("download_proxy", "system")

        model_size = self._config["asr"]["model_size"]
        if self._panel:
            model_size = settings.get("whisper_model_size", model_size)
        model_path = None
        cache_model_key = model_size
        if engine_type == "whisper":
            model_path = resolve_custom_whisper_model(model_size)
            if model_path:
                cache_model_key = model_path
        elif engine_type == "funasr":
            cache_model_key = funasr_model
        elif engine_type == "sherpa":
            cache_model_key = normalize_sherpa_model_key(
                settings.get(
                    "sherpa_model",
                    self._config["asr"].get("sherpa_model", DEFAULT_SHERPA_MODEL),
                )
            )

        remote_asr_url = settings.get(
            "remote_asr_url",
            self._config["asr"].get("remote_asr_url", "http://127.0.0.1:8765"),
        )

        compute = self._config["asr"]["compute_type"]
        if engine_type == "whisper":
            signature_model = cache_model_key
        elif engine_type == "funasr":
            signature_model = funasr_model
        elif engine_type == "sherpa":
            signature_model = cache_model_key
        elif engine_type == "remote-whisper":
            # URL is part of the identity so editing it triggers a reconnect.
            signature_model = remote_asr_url
        else:
            signature_model = engine_type
        signature = (engine_type, signature_model, device, hub, compute)

        with self._asr_lock:
            current_asr = self._asr
            current_ready = (
                self._asr_ready
                and current_asr is not None
                and current_asr.status == "ready"
            )
            if current_ready and self._asr_signature == signature:
                return
            if not current_ready:
                self._asr_ready = False

        log.info(f"Switching ASR worker: {self._asr_type} -> {engine_type}")
        self._reset_interim_state()
        self._vad.flush()
        self._vad._reset()

        cached = is_asr_cached(engine_type, cache_model_key, hub)
        display_name = ASR_DISPLAY_NAMES.get(engine_type, engine_type)
        if engine_type == "whisper":
            display_model = (
                local_faster_whisper_display_name(model_size)
                if model_path
                else model_size
            ) or Path(model_size).name
            display_name = f"Whisper {display_model}"
        elif engine_type == "funasr":
            display_name = funasr_display_name(funasr_model)
        elif engine_type == "sherpa":
            display_name = sherpa_display_name(cache_model_key)

        parent = (
            self._panel if self._panel and self._panel.isVisible() else self._overlay
        )

        worker_config = {
            "engine_type": engine_type,
            "funasr_model": funasr_model,
            "sherpa_model": cache_model_key
            if engine_type == "sherpa"
            else settings.get("sherpa_model", DEFAULT_SHERPA_MODEL),
            "model_size": cache_model_key,
            "device": device,
            "compute_type": compute,
            "hub": hub,
            "language": settings.get(
                "asr_language", self._config["asr"].get("language", "auto")
            ),
            "pad_seconds": (
                settings.get(
                    "sensevoice_pad_seconds",
                    self._config["asr"].get("sensevoice_pad_seconds", 0.5),
                )
                if engine_type == "funasr"
                else settings.get(
                    "whisper_pad_seconds",
                    self._config["asr"].get("whisper_pad_seconds", 0.5),
                )
                if engine_type == "whisper"
                else None
            ),
            "display_name": display_name,
            "remote_asr_url": remote_asr_url,
        }
        target_state = {
            "type": engine_type,
            "signature": signature,
            "device": device,
            "funasr_model_key": funasr_model
            if engine_type == "funasr"
            else self._funasr_model_key,
            "whisper_model_size": model_size
            if engine_type == "whisper"
            else self._whisper_model_size,
            "config": worker_config,
            "display_name": display_name,
            "device_label": (
                remote_asr_url if engine_type == "remote-whisper" else device
            ),
        }

        if not cached:
            missing = get_missing_models(engine_type, cache_model_key, hub)
            missing = [m for m in missing if m["type"] != "silero-vad"]
            if missing:
                dlg = ModelDownloadDialog(
                    missing, hub=hub, proxy=download_proxy, parent=parent
                )
                if dlg.exec() != QDialog.DialogCode.Accepted:
                    log.info(f"Download cancelled/failed: {engine_type}")
                    self._restore_asr_engine_after_failed_download(
                        engine_type, settings, hub, cache_model_key
                    )
                    with self._asr_lock:
                        self._asr_ready = (
                            self._asr is not None and self._asr.status == "ready"
                        )
                    return

        with self._asr_lock:
            old_asr = self._asr
            old_config = dict(self._asr_config) if self._asr_config else None
            old_state = {
                "type": self._asr_type,
                "signature": self._asr_signature,
                "device": self._asr_device,
                "funasr_model_key": self._funasr_model_key,
                "whisper_model_size": self._whisper_model_size,
                "config": old_config,
                "display_name": (old_config or {}).get("display_name"),
                "device_label": (
                    (old_config or {}).get("remote_asr_url")
                    if self._asr_type == "remote-whisper"
                    else self._asr_device
                ),
            }
            self._asr = None
            self._asr_ready = False
            self._asr_type = None
            self._asr_signature = None
            self._asr_config = None
            self._asr_error_count = 0
            self._asr_restart_state = None
            self._asr_worker_baseline_mb = None
            self._asr_generation += 1

        loading_text = t("loading_model").format(name=display_name)
        # The first load at startup waits silently; later switches block input with a dialog.
        quiet = old_asr is None and not (self._panel and self._panel.isVisible())
        if quiet:
            dlg = QEventLoop()
            if self._overlay:
                self._overlay.update_asr_device(loading_text.splitlines()[0])
        else:
            dlg = _ModelLoadDialog(loading_text, parent=parent)

        new_asr = [None]
        restored_asr = [None]
        load_error = [None]
        restore_error = [None]

        def _load():
            if old_asr is not None:
                log.info(f"Stopping old ASR worker before switch: pid={old_asr.pid}")
                old_asr.shutdown()
                self._release_memory_caches()
            try:
                new_asr[0] = self._load_engine_client(worker_config)
            except Exception as e:
                load_error[0] = str(e)
                # A remote server that is down is user-actionable, not a bug.
                expected = isinstance(e, ConnectionError)
                log.error(
                    f"Failed to load ASR worker: {e}", exc_info=not expected
                )
                if old_config:
                    try:
                        log.info("Restoring previous ASR worker after switch failure")
                        restored_asr[0] = self._load_engine_client(old_config)
                    except Exception as restore_exc:
                        restore_error[0] = str(restore_exc)
                        log.error(
                            f"Failed to restore previous ASR worker: {restore_exc}",
                            exc_info=True,
                        )

        thread = threading.Thread(target=_load, daemon=True)
        thread.start()

        poll_timer = QTimer()

        def _check():
            if not thread.is_alive():
                poll_timer.stop()
                dlg.quit() if quiet else dlg.accept()

        poll_timer.setInterval(100)
        poll_timer.timeout.connect(_check)
        poll_timer.start()

        dlg.exec()
        poll_timer.stop()

        def _activate_asr(client, state):
            with self._asr_lock:
                self._asr = client
                self._asr_type = state["type"]
                self._asr_signature = state["signature"]
                self._asr_device = state["device"]
                self._asr_config = dict(state["config"]) if state["config"] else None
                self._funasr_model_key = state["funasr_model_key"]
                self._whisper_model_size = state["whisper_model_size"]
                self._asr_ready = True
                self._asr_error_count = 0
                self._asr_restart_state = dict(state)
                self._asr_restart_count = 0
                self._asr_worker_baseline_mb = None
                self._asr_generation += 1

        if new_asr[0] is not None:
            actual = (getattr(new_asr[0], "ready_info", None) or {}).get("device")
            if actual and actual != device:
                target_state["device"] = actual
                target_state["device_label"] = actual
            _activate_asr(new_asr[0], target_state)
            if self._overlay:
                self._overlay.update_asr_device(
                    f"{display_name} [{target_state['device_label']}]"
                )
            log.info(f"ASR worker ready: {engine_type} on {target_state['device']}")
            return

        if restored_asr[0] is not None:
            _activate_asr(restored_asr[0], old_state)
            restored_name = old_state.get("display_name") or old_state.get("type")
            if self._overlay:
                self._overlay.update_asr_device(
                    f"{restored_name} [{old_state.get('device_label', old_state['device'])}]"
                )
            ui_kit.message(
                parent,
                t("error_title"),
                t("error_load_asr").format(
                    error=(
                        f"{load_error[0] or 'unknown error'}\n"
                        f"{t('asr_restore_succeeded')}"
                    )
                ),
                t("btn_ok"),
            )
            log.info(
                f"Previous ASR worker restored: "
                f"{old_state.get('type')} on {old_state.get('device')}"
            )
            return

        error = load_error[0] or "unknown error"
        if restore_error[0]:
            error = (
                f"{error}\n"
                f"{t('asr_restore_failed').format(error=restore_error[0])}"
            )
        ui_kit.message(parent, t("error_title"), t("error_load_asr").format(error=error), t("btn_ok"))

        if self._overlay:
            self._overlay.update_asr_device("ASR unavailable")

    def _worker_rss_mb(self, pid: int) -> float:
        proc = self._worker_proc
        if proc is None or proc.pid != pid:
            import psutil

            proc = psutil.Process(pid)
            self._worker_proc = proc
        return proc.memory_info().rss / 1024 / 1024

    def _mem_snapshot(self) -> dict:
        rss_mb = self._mem_proc.memory_info().rss / 1024 / 1024
        worker_rss_mb = 0.0
        client = self._asr
        if client is not None and client.pid is not None:
            try:
                worker_rss_mb = self._worker_rss_mb(client.pid)
            except Exception:
                worker_rss_mb = 0.0
        gpu_alloc_mb = 0.0
        gpu_reserved_mb = 0.0
        try:
            if torch.cuda.is_available():
                gpu_alloc_mb = torch.cuda.memory_allocated() / 1024 / 1024
                gpu_reserved_mb = torch.cuda.memory_reserved() / 1024 / 1024
        except Exception:
            pass
        msgs = len(self._overlay._messages) if self._overlay else 0
        vad_buf = len(self._vad._speech_buffer)
        return {
            "rss": rss_mb,
            "worker_rss": worker_rss_mb,
            "total_rss": rss_mb + worker_rss_mb,
            "gpu_alloc": gpu_alloc_mb,
            "gpu_reserved": gpu_reserved_mb,
            "msgs": msgs,
            "vad_buf": vad_buf,
        }

    def _log_mem_after_asr(self, kind: str, audio_seconds: float, asr_ms: float):
        self._mem_asr_call_count += 1
        snap = self._mem_snapshot()
        delta = snap["rss"] - self._mem_last_mb
        total_delta = snap["rss"] - self._mem_baseline_mb
        self._mem_last_mb = snap["rss"]
        log.debug(
            f"MEM[asr#{self._mem_asr_call_count}:{kind}] RSS={snap['rss']:.1f}MB "
            f"(Δ{delta:+.2f} since last, {total_delta:+.1f} since start) "
            f"worker_rss={snap['worker_rss']:.0f}MB "
            f"GPU(main alloc/reserved)={snap['gpu_alloc']:.0f}/{snap['gpu_reserved']:.0f}MB "
            f"audio={audio_seconds:.1f}s asr={asr_ms:.0f}ms "
            f"outputs={self._asr_count} msgs={snap['msgs']} vad_buf={snap['vad_buf']}"
        )
        self._check_memory_threshold(snap["total_rss"])

    def _release_memory_caches(self):
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _run_asr(self, audio: np.ndarray, kind: str, **kwargs):
        audio_seconds = len(audio) / 16000
        asr_start = time.perf_counter()
        # Transcribe outside _asr_lock so a hung worker cannot freeze the Qt thread;
        # ASRClient serializes its own pipe and only the ASR thread transcribes.
        with self._asr_lock:
            if not self._asr_ready or self._asr is None:
                return None, 0.0
            client = self._asr
            asr_type = self._asr_type
            funasr_key = self._funasr_model_key
        try:
            self._apply_pending_asr_settings(client, asr_type, funasr_key)
            result = client.transcribe(audio, **kwargs)
        except (ASRWorkerExited, ASRWorkerTimeout) as exc:
            asr_ms = (time.perf_counter() - asr_start) * 1000
            self._log_mem_after_asr(f"{kind}:error", audio_seconds, asr_ms)
            self._recover_asr_worker(client, str(exc))
            raise
        except ASRWorkerError as exc:
            asr_ms = (time.perf_counter() - asr_start) * 1000
            self._log_mem_after_asr(f"{kind}:error", audio_seconds, asr_ms)
            fatal = False
            with self._asr_lock:
                if self._asr is client:
                    self._asr_error_count += 1
                    fatal = not exc.recoverable or self._asr_error_count >= 3
            if fatal:
                self._mark_asr_unavailable(str(exc), client)
            raise
        except Exception:
            asr_ms = (time.perf_counter() - asr_start) * 1000
            self._log_mem_after_asr(f"{kind}:error", audio_seconds, asr_ms)
            raise
        with self._asr_lock:
            if self._asr is client:
                self._asr_error_count = 0
                self._asr_restart_count = 0
        asr_ms = (time.perf_counter() - asr_start) * 1000
        self._log_mem_after_asr(kind, audio_seconds, asr_ms)
        return result, asr_ms

    def _start_worker_from_state(self, state: dict, expected_gen: int) -> bool:
        """Load a worker from a saved state and activate it only if no newer engine
        switch happened in the meantime (generation guard). Runs on the ASR thread;
        the load is intentionally done outside _asr_lock. Returns True on activation."""
        try:
            client = self._load_engine_client(state["config"])
        except Exception as e:
            log.error(f"ASR worker (re)start failed: {e}", exc_info=True)
            return False
        stale = None
        with self._asr_lock:
            if self._asr_generation != expected_gen or not self._running:
                stale = client
            else:
                self._asr = client
                self._asr_type = state["type"]
                self._asr_signature = state["signature"]
                self._asr_device = state["device"]
                self._asr_config = dict(state["config"]) if state["config"] else None
                self._funasr_model_key = state["funasr_model_key"]
                self._whisper_model_size = state["whisper_model_size"]
                self._asr_ready = True
                self._asr_error_count = 0
                self._asr_restart_state = dict(state)
                self._asr_worker_baseline_mb = None
                self._asr_generation += 1
        if stale is not None:
            log.info("Discarding superseded ASR worker (newer switch won the race)")
            try:
                stale.shutdown()
            except Exception:
                pass
            return False
        name = state.get("display_name") or state.get("type")
        if self._overlay:
            self._overlay.update_asr_device(
                f"{name} [{state.get('device_label', state['device'])}]"
            )
        return True

    def _recover_asr_worker(self, dead_client, reason: str):
        """Auto-restart a worker that died mid-session. Without this, a single crash
        or transcribe timeout would leave ASR permanently silent for the session."""
        with self._asr_lock:
            if self._asr is not dead_client:
                return  # an engine switch already replaced/cleared it
            state = dict(self._asr_restart_state) if self._asr_restart_state else None
            attempt = self._asr_restart_count + 1
            give_up = (
                state is None
                or not state.get("config")
                or attempt > self._asr_restart_max
            )
            self._asr_restart_count = attempt
            self._asr = None
            self._asr_ready = False
            self._asr_type = None
            self._asr_signature = None
            self._asr_config = None
            self._asr_error_count = 0
            self._asr_worker_baseline_mb = None
            self._asr_generation += 1
            gen = self._asr_generation
        try:
            dead_client.shutdown()
        except Exception:
            try:
                dead_client.terminate()
            except Exception:
                pass
        if not self._running:
            return
        if give_up:
            log.error(
                f"ASR worker died and auto-restart gave up after "
                f"{self._asr_restart_max} attempts: {reason}"
            )
            if self._overlay:
                self._overlay.update_asr_device("ASR unavailable")
            return
        log.warning(
            f"ASR worker died ({reason}); auto-restart attempt "
            f"{attempt}/{self._asr_restart_max}"
        )
        self._release_memory_caches()
        if self._start_worker_from_state(state, gen):
            log.info(
                f"ASR worker auto-restarted: {state.get('type')} on "
                f"{state.get('device')}"
            )
        elif self._asr is None and self._overlay:
            self._overlay.update_asr_device("ASR unavailable")

    def _maybe_recycle_asr_worker(self):
        """Recycle the worker once its RSS grows well past the post-load baseline, to
        bound native-side leaks that accumulate in the long-lived worker process.
        Called from the ASR thread between segments so the reload gap costs no audio
        beyond what arrives during it."""
        if not self._running:
            return
        with self._asr_lock:
            client = self._asr
            if not self._asr_ready or client is None or self._asr_recycling:
                return
            state = dict(self._asr_restart_state) if self._asr_restart_state else None
        if state is None or not state.get("config") or client.pid is None:
            return
        try:
            rss = self._worker_rss_mb(client.pid)
        except Exception:
            return
        if self._asr_worker_baseline_mb is None:
            self._asr_worker_baseline_mb = rss
            return
        if rss < self._asr_worker_baseline_mb + self._asr_recycle_delta_mb:
            return
        log.warning(
            f"ASR worker RSS={rss:.0f}MB grew "
            f"{rss - self._asr_worker_baseline_mb:.0f}MB over baseline; recycling"
        )
        self._recycle_asr_worker(client, state)

    def _recycle_asr_worker(self, old_client, state: dict):
        # Graceful stop-then-start (no VRAM doubling). The generation guard makes a
        # concurrent engine switch win over this recycle.
        with self._asr_lock:
            if self._asr is not old_client:
                return
            self._asr = None
            self._asr_ready = False
            self._asr_recycling = True
            self._asr_worker_baseline_mb = None
            self._asr_generation += 1
            gen = self._asr_generation
        try:
            old_client.shutdown()
        except Exception:
            try:
                old_client.terminate()
            except Exception:
                pass
        self._release_memory_caches()
        if not self._running:
            with self._asr_lock:
                self._asr_recycling = False
            return
        try:
            started = self._start_worker_from_state(state, gen)
        finally:
            with self._asr_lock:
                self._asr_recycling = False
        if started:
            log.info(f"ASR worker recycled: {state.get('type')} on {state.get('device')}")
        else:
            log.error("ASR worker recycle failed to restart")
            if self._asr is None and self._overlay:
                self._overlay.update_asr_device("ASR unavailable")

    def _check_memory_threshold(self, rss_mb: float):
        if self._mem_warned or rss_mb < self._mem_threshold_mb:
            return
        self._mem_warned = True
        log.warning(
            f"Memory ceiling reached: combined RSS (main+worker)={rss_mb:.0f}MB "
            f"(threshold {self._mem_threshold_mb}MB). "
            f"Recommend restarting LiveTranslate to free C-side allocator caches."
        )
        if self._mem_warning_callback is not None:
            try:
                self._mem_warning_callback(rss_mb)
            except Exception as e:
                log.warning(f"Memory warning callback failed: {e}")

    def set_memory_warning_callback(self, callback):
        self._mem_warning_callback = callback

    def _log_mem_periodic(self):
        snap = self._mem_snapshot()
        total_delta = snap["rss"] - self._mem_baseline_mb
        log.info(
            f"MEM[tick] RSS={snap['rss']:.1f}MB ({total_delta:+.1f} since start) "
            f"worker_rss={snap['worker_rss']:.0f}MB "
            f"GPU(main alloc/reserved)={snap['gpu_alloc']:.0f}/{snap['gpu_reserved']:.0f}MB "
            f"msgs={snap['msgs']} asr_calls={self._mem_asr_call_count} "
            f"asr_count={self._asr_count} tl_count={self._translate_count}"
        )
        self._check_memory_threshold(snap["total_rss"])

    def _compute_cost(self):
        if self._input_price > 0 or self._output_price > 0:
            return (self._total_prompt_tokens * self._input_price +
                    self._total_completion_tokens * self._output_price) / 1_000_000
        return 0.0

    def _push_stats(self):
        if self._overlay:
            self._overlay.update_stats(
                self._asr_count,
                self._translate_count,
                self._total_prompt_tokens,
                self._total_completion_tokens,
                self._compute_cost(),
            )

    def _translate_async(self, msg_id, text, source_lang, extra_langs=None):
        try:
            tl_start = time.perf_counter()
            translated = None
            stable = self._stable_subtitles
            translator = self._translator
            for partial in translator.translate_iter(text, source_lang):
                translated = partial
                if stable:
                    continue
                if self._overlay:
                    self._overlay.update_streaming(msg_id, partial)
                if self._subwin and self._subwin.isVisible() and partial:
                    self._subwin.update_translation(
                        msg_id, self._target_language, partial
                    )
                if partial:
                    self._publish_obs({
                        "type": "upsert",
                        "id": msg_id,
                        "translation": partial,
                        "partial": True,
                    })
            tl_ms = (time.perf_counter() - tl_start) * 1000
            self._translate_count += 1
            pt, ct = translator.last_usage
            self._total_prompt_tokens += pt
            self._total_completion_tokens += ct
            log.info(f"Translate ({tl_ms:.0f}ms): {translated}")
            if translated:
                self._transcript.write_translation(msg_id, translated)
            else:
                self._transcript.finalize_no_translation(msg_id)
            if self._overlay:
                self._overlay.update_translation(msg_id, translated, tl_ms)
            self._push_stats()
            if self._subwin and self._subwin.isVisible():
                if translated:
                    self._subwin.update_translation(
                        msg_id, self._target_language, translated
                    )
                if extra_langs:
                    self._translate_extra_langs(msg_id, text, source_lang, extra_langs)
                if stable:
                    self._subwin.upsert_original(msg_id, text)
            if translated:
                self._publish_obs({
                    "type": "upsert",
                    "id": msg_id,
                    "translation": translated,
                    "partial": False,
                })
            if stable:
                self._publish_obs({"type": "upsert", "id": msg_id, "original": text})
        except RepetitionError:
            log.warning("Repetition loop detected, model may not support structured output well")
            self._show_translate_error(msg_id, f"[{t('error_repetition')}]", text)
        except ThinkingBudgetError as e:
            log.warning(str(e))
            self._show_translate_error(msg_id, str(e), text)
        except Exception as e:
            if isinstance(e, _EXPECTED_TRANSLATE_ERRORS):
                log.warning(f"Translate error: {e}")
            else:
                log.error(f"Translate error: {e}", exc_info=True)
            self._show_translate_error(msg_id, self._format_translate_error(e), text)

    def _format_translate_error(self, exc) -> str:
        translator = self._translator
        return format_translate_error(
            exc,
            model=getattr(translator, "_model", "") if translator else "",
            api_base=getattr(translator, "_api_base", "") if translator else "",
            timeout=getattr(translator, "_timeout", None) if translator else None,
        )

    def _show_translate_error(self, msg_id, text: str, original: str = ""):
        self._transcript.finalize_no_translation(msg_id)
        if self._overlay:
            self._overlay.update_translation(msg_id, text, 0)
        if self._subwin and self._subwin.isVisible():
            self._subwin.update_translation(msg_id, self._target_language, text)
            if self._stable_subtitles and original:
                self._subwin.upsert_original(msg_id, original)
        self._publish_obs({
            "type": "upsert",
            "id": msg_id,
            "translation": text,
            "partial": False,
        })
        if self._stable_subtitles and original:
            self._publish_obs({"type": "upsert", "id": msg_id, "original": original})

    def _translate_extra_langs(self, msg_id, text, source_lang, extra_langs):
        from concurrent.futures import as_completed

        def _do_translate(lang):
            translator = self._translator.with_target_language(lang)
            return lang, translator.translate(text, source_lang)

        futures = []
        for lang in extra_langs:
            futures.append(self._tl_executor.submit(_do_translate, lang))

        for future in as_completed(futures):
            try:
                lang, result = future.result()
                log.info(f"Extra translate [{lang}]: {result}")
                if result and self._subwin and self._subwin.isVisible():
                    self._subwin.update_translation(msg_id, lang, result)
                if result:
                    self._publish_obs({
                        "type": "upsert",
                        "id": msg_id,
                        "translation": result,
                        "lang": lang,
                    })
            except Exception as e:
                if isinstance(e, _EXPECTED_TRANSLATE_ERRORS):
                    log.warning(f"Extra translate error: {e}")
                else:
                    log.error(f"Extra translate error: {e}", exc_info=True)

    def start(self):
        if self._running:
            return
        n = len(self._subwin.get_target_languages()) if self._subwin else 1
        self._tl_executor = ThreadPoolExecutor(max_workers=max(8, n + 1))
        self._asr_queue = queue.Queue(maxsize=16)
        self._running = True
        self._paused = False
        self._audio.start()
        self._capture_thread = threading.Thread(
            target=self._capture_loop, daemon=True
        )
        self._asr_thread = threading.Thread(
            target=self._asr_loop, daemon=True
        )
        self._capture_thread.start()
        self._asr_thread.start()
        if self._mem_periodic_timer is None:
            self._mem_periodic_timer = QTimer()
            self._mem_periodic_timer.timeout.connect(self._log_mem_periodic)
            self._mem_periodic_timer.start(30000)
        snap = self._mem_snapshot()
        log.info(
            f"MEM[start] RSS={snap['rss']:.1f}MB "
            f"GPU(alloc/reserved)={snap['gpu_alloc']:.0f}/{snap['gpu_reserved']:.0f}MB "
            f"(baseline for delta tracking)"
        )
        log.info("Pipeline started (capture + ASR threads)")

    def stop(self):
        self._shutdown_obs()
        self._running = False
        self._audio.stop()
        if self._capture_thread:
            self._capture_thread.join(timeout=3)
            self._capture_thread = None
        self._asr_queue.put(None)
        if self._asr_thread:
            self._asr_thread.join(timeout=10)
            if self._asr_thread.is_alive():
                log.warning("ASR thread still running after timeout, proceeding with cleanup")
            self._asr_thread = None
        # Flush only after the threads are joined so segments never process concurrently.
        if self._interim_active:
            remaining = self._vad.force_flush()
            if remaining is not None and self._asr_ready:
                self._process_interim_final(remaining)
        else:
            remaining = self._vad.flush()
            if remaining is not None and self._asr_ready:
                self._process_segment(remaining)
        self._reset_interim_state()
        self._tl_executor.shutdown(wait=True)
        self._transcript.close()
        if self._mem_periodic_timer is not None:
            try:
                self._mem_periodic_timer.stop()
            except Exception:
                pass
            self._mem_periodic_timer = None
        snap = self._mem_snapshot()
        total_delta = snap["rss"] - self._mem_baseline_mb
        log.info(
            f"MEM[stop] RSS={snap['rss']:.1f}MB ({total_delta:+.1f} since start) "
            f"GPU(alloc/reserved)={snap['gpu_alloc']:.0f}/{snap['gpu_reserved']:.0f}MB "
            f"asr_calls={self._mem_asr_call_count} outputs={self._asr_count}"
        )
        self._shutdown_asr_worker()
        self._model_gen += 1
        self._active_local = None
        self._local_server.stop()
        log.info("Pipeline stopped")

    def pause(self):
        self._paused = True
        self._reset_interim_state()
        if self._overlay:
            self._overlay.update_monitor(0.0, 0.0)
        log.info("Pipeline paused")

    def resume(self):
        self._paused = False
        log.info("Pipeline resumed")

    def _process_segment(self, speech_segment):
        seg_len = len(speech_segment) / 16000
        log.info(f"Speech segment: {seg_len:.1f}s")

        try:
            result, asr_ms = self._run_asr(speech_segment, "segment")
        except Exception as e:
            log.error(f"ASR error: {e}", exc_info=True)
            return
        if asr_ms == 0:
            return
        if asr_ms > 10000:
            log.warning(f"ASR took {asr_ms:.0f}ms, possible hang")
        if result is None:
            return

        original_text = result["text"].strip()
        if not original_text or not any(c.isalnum() for c in original_text):
            log.debug(
                f"ASR returned empty/punctuation-only, skipping: '{result['text']}'"
            )
            return
        if _is_noise_segment(seg_len, original_text):
            return

        self._emit_message(original_text, result["language"], asr_ms, duration=seg_len)

    def _emit_message(self, original_text: str, source_lang: str, asr_ms: float, interim: bool = False,
                      duration: float = 0.0):
        asr_lang_setting = self._panel.get_settings().get("asr_language", "auto") if self._panel else "auto"
        if asr_lang_setting != "auto" and source_lang != asr_lang_setting:
            log.info(
                f"Language filter: expected '{asr_lang_setting}' but got '{source_lang}', "
                f"discarding: {original_text[:60]}"
            )
            return

        self._asr_count += 1
        self._msg_id += 1
        msg_id = self._msg_id
        timestamp = datetime.now().strftime("%H:%M:%S")
        log.info(f"ASR [{source_lang}] ({asr_ms:.0f}ms{', interim' if interim else ''}): {original_text}")

        if self._overlay:
            self._overlay.add_message(msg_id, timestamp, original_text, source_lang, asr_ms)
        self._transcript.write_original(msg_id, timestamp, original_text, source_lang, duration)

        target_lang = self._target_language
        subwin = self._subwin if self._subwin and self._subwin.isVisible() else None
        if not (self._stable_subtitles and source_lang != target_lang):
            if subwin:
                subwin.upsert_original(msg_id, original_text)
            self._publish_obs({"type": "upsert", "id": msg_id, "original": original_text})

        extra_langs = subwin.get_target_languages() - {target_lang, source_lang} if subwin else set()

        if source_lang != target_lang:
            try:
                self._tl_executor.submit(
                    self._translate_async, msg_id, original_text, source_lang, extra_langs or None
                )
            except RuntimeError:
                log.warning("Translation executor shut down, skipping")
            return

        log.info(f"Same language ({source_lang}), no translation")
        self._transcript.finalize_no_translation(msg_id)
        if self._overlay:
            self._overlay.update_translation(msg_id, "", 0)
        self._push_stats()
        if subwin and not subwin.shows_original():
            subwin.update_translation(msg_id, source_lang, original_text)
        if subwin and extra_langs:
            try:
                self._tl_executor.submit(
                    self._translate_extra_langs, msg_id, original_text, source_lang, extra_langs
                )
            except RuntimeError:
                pass

    _segmenter_cache = {}

    @staticmethod
    def _get_segmenter(lang: str):
        from yasbd import get_supported_langs, pysbd_adapter
        if lang not in LiveTranslateApp._segmenter_cache:
            seg_lang = lang if lang in get_supported_langs() else "en"
            LiveTranslateApp._segmenter_cache[lang] = pysbd_adapter.Segmenter(
                language=seg_lang, clean=False
            )
        return LiveTranslateApp._segmenter_cache[lang]

    def _split_sentences(self, text: str, lang: str = "en", comma_fallback: bool = True) -> list[str]:
        seg = self._get_segmenter(lang)
        parts = [p for p in seg.segment(text) if p.strip()]
        if len(parts) > 1 or not comma_fallback:
            return parts

        # Long unsplit text splits at its last usable comma to cut latency:
        # 25 chars when it has a Japanese enumeration comma, else 60.
        min_len = 25 if any(c == '、' for c in text) else 60
        if len(text) > min_len:
            for i in range(len(text) - 8, 5, -1):
                if text[i] in ',，;；、':
                    before = text[:i + 1].strip()
                    after = text[i + 1:].strip()
                    if before and after and len(before) > 15 and len(after) > 3:
                        return [before, after]

        return parts

    @staticmethod
    def _is_short_utterance(text: str) -> bool:
        alnum = sum(1 for c in text if c.isalnum())
        return alnum <= 8

    def _uses_agreement(self) -> bool:
        return self._asr_stabilization != "legacy"

    def _reset_interim_state(self):
        self._interim_pending = ""
        self._interim_active = False
        self._last_interim_samples = 0
        self._last_interim_check_time = 0.0
        self._interim_committed_tail = ""
        self._agreement = HypothesisBuffer()
        self._prompt_context = ""
        self._speech_started_at = None
        self._tentative_shown = False
        self._clear_tentative_display()

    def _clear_tentative_display(self):
        if self._overlay is not None:
            self._overlay.update_tentative("")
        if (
            self._subwin is not None
            and self._subwin.isVisible()
            and not self._stable_subtitles
        ):
            self._subwin.upsert_original(TENTATIVE_SENTENCE_ID, "")

    def _log_speech_latency(self, kind: str):
        started = self._speech_started_at
        if started is None:
            return
        log.info(f"INTERIM {kind} latency_s={time.perf_counter() - started:.2f}")

    def _agreement_prompt(self) -> str:
        text = f"{self._prompt_context} {self._agreement.confirmed_text()}".strip()
        return text[-200:]

    def _show_agreement_tentative(self):
        if not self._uses_agreement() or self._stable_subtitles:
            self._clear_tentative_display()
            return
        text = self._agreement.pending_text().strip()
        if self._interim_pending:
            text = f"{self._interim_pending}{text}".strip()
        if not text:
            self._clear_tentative_display()
            return
        if not self._tentative_shown:
            self._log_speech_latency("first_tentative")
            self._tentative_shown = True
        if self._overlay is not None:
            self._overlay.update_tentative(text)
        if self._subwin is not None and self._subwin.isVisible():
            self._subwin.upsert_original(TENTATIVE_SENTENCE_ID, text)

    def _agreement_taken_text(self, source: str, parts: list[str]) -> str:
        cursor = 0
        for part in parts:
            piece = part.strip()
            if not piece:
                continue
            idx = source.find(piece, cursor)
            if idx < 0:
                idx = source.find(piece)
            if idx < 0:
                continue
            cursor = max(cursor, idx + len(piece))
        return source[:cursor]

    def _commit_agreement_hold(self, lang: str, asr_ms: float, audio, final: bool) -> bool:
        lang = lang or "en"
        tokens = [tok.text for tok in self._agreement.confirmed]
        source = detokenize(tokens)
        text = source.strip()
        if not text and not (final and self._interim_pending):
            return False
        if not text and final:
            pending = self._interim_pending
            self._interim_pending = ""
            self._process_segment_text(pending, lang, asr_ms)
            self._prompt_context = (self._prompt_context + " " + pending).strip()[-400:]
            self._log_speech_latency("commit")
            log.info("AGREE commit sentences=1 trim_s=0.00")
            return True

        if final and audio is not None and not self._interim_pending:
            if _is_noise_segment(len(audio) / 16000, text):
                return False

        # A finished segment is translated whole; comma splits only help latency mid-segment.
        comma = not final or len(text) > FINAL_COMMA_SPLIT_CHARS
        parts = self._split_sentences(text, lang, comma) if text else []
        if final:
            complete = [p.strip() for p in parts if p.strip()] or ([text] if text else [])
            if self._interim_pending:
                if complete:
                    complete[0] = self._interim_pending + complete[0]
                else:
                    complete = [self._interim_pending]
                self._interim_pending = ""
        else:
            if len(parts) <= 1:
                return False
            complete = [p.strip() for p in parts[:-1] if p.strip()]
        if not complete:
            return False

        to_send = []
        consumed_parts = []
        for sent in complete:
            if final:
                to_send.append(sent)
                continue
            consumed_parts.append(sent)
            if self._is_short_utterance(sent):
                self._interim_pending += sent
                log.debug(
                    f"Interim short utterance buffered: '{sent}', pending='{self._interim_pending}'"
                )
                continue
            if self._interim_pending:
                sent = self._interim_pending + sent
                self._interim_pending = ""
            to_send.append(sent)

        if final:
            n = len(tokens)
        else:
            taken = self._agreement_taken_text(source, consumed_parts)
            n = prefix_token_count(tokens, taken) or prefix_token_count(tokens, "".join(consumed_parts))
        if n <= 0:
            log.debug("AGREE could not align committed text to tokens")
            return False

        trim_samples = 0
        if not final and audio is not None:
            total = len(audio)
            span = self._agreement.confirmed[:n]
            end = span[-1].end if span and all(tok.end is not None for tok in span) else None
            duration = total / 16000 if total else 0
            if end is not None and 0 < end <= duration + 0.05:
                trim_samples = int(round(end * 16000))
                trim_samples = max(0, min(trim_samples, total))
                if total > 0 and trim_samples >= total:
                    trim_samples = max(0, total - int(0.2 * 16000))
            else:
                taken = self._agreement_taken_text(source, consumed_parts) or "".join(consumed_parts)
                ratio = len(taken) / max(len(source), 1)
                margin = int(0.3 * 16000)
                trim_samples = int(ratio * total) + margin
                max_trim = total - int(0.5 * 16000)
                trim_samples = min(trim_samples, max(max_trim, 0))
                min_trim = int(0.3 * 16000)
                if 0 < trim_samples < min_trim:
                    trim_samples = min(min_trim, total // 2)
        self._agreement.consume(n)
        if trim_samples > 0:
            self._agreement.shift(trim_samples / 16000)
            with self._vad_lock:
                self._vad.trim_front(trim_samples)

        if not to_send:
            if trim_samples > 0:
                log.info(f"AGREE commit sentences=0 trim_s={trim_samples / 16000:.2f}")
            return False
        for sent in to_send:
            self._process_segment_text(sent, lang, asr_ms)
            self._prompt_context = (self._prompt_context + " " + sent).strip()[-400:]
        self._log_speech_latency("commit")
        log.info(f"AGREE commit sentences={len(to_send)} trim_s={trim_samples / 16000:.2f}")
        return True

    def _do_interim_agreement(self) -> bool:
        with self._vad_lock:
            peek = self._vad.peek_buffer()
        if peek is None:
            return False
        audio, duration = peek
        if duration < 1.5:
            return False

        kwargs = {"word_timestamps": True}
        prompt = self._agreement_prompt()
        if prompt:
            kwargs["prompt"] = prompt
        try:
            result, asr_ms = self._run_asr(audio, "interim", **kwargs)
        except Exception as e:
            log.error(f"Interim ASR error: {e}", exc_info=True)
            return False
        if asr_ms == 0 or result is None:
            return False
        full_text = (result.get("text") or "").strip()
        if not full_text or not any(c.isalnum() for c in full_text):
            return False

        before = len(self._agreement.previous)
        new_tokens = self._agreement.insert(tokenize(full_text), result.get("words"))
        revised = max(0, before - len(new_tokens))
        log.info(
            f"AGREE pass buffer={duration:.2f}s asr={asr_ms:.0f}ms "
            f"new={len(new_tokens)} revised={revised} "
            f"tentative_chars={len(self._agreement.pending_text())}"
        )
        committed = self._commit_agreement_hold(result.get("language") or "en", asr_ms, audio, False)
        self._interim_active = True
        self._show_agreement_tentative()
        return committed

    def _process_agreement_final(self, speech_segment):
        seg_len = len(speech_segment) / 16000
        log.info(f"Interim final segment: {seg_len:.1f}s")
        kwargs = {"word_timestamps": True}
        prompt = self._agreement_prompt()
        if prompt:
            kwargs["prompt"] = prompt
        result = None
        asr_ms = 0.0
        try:
            result, asr_ms = self._run_asr(speech_segment, "interim_final", **kwargs)
        except Exception as e:
            log.error(f"Interim final ASR error: {e}", exc_info=True)
        if result and asr_ms:
            text = (result.get("text") or "").strip()
            if text and any(c.isalnum() for c in text):
                self._agreement.insert(tokenize(text), result.get("words"))
            lang = result.get("language") or "en"
        else:
            lang = "en"
            if self._panel:
                saved = self._panel.get_settings().get("asr_language", "auto")
                if saved and saved != "auto":
                    lang = saved
        self._agreement.flush()
        self._commit_agreement_hold(lang, asr_ms or 0, speech_segment, True)
        self._clear_tentative_display()

    def _strip_committed_overlap(self, text: str) -> str:
        if not self._interim_committed_tail:
            return text
        tail = self._interim_committed_tail.lower().rstrip()
        text_lower = text.lower()
        max_check = min(len(tail), len(text_lower))
        for overlap_len in range(max_check, 2, -1):
            if text_lower[:overlap_len] == tail[-overlap_len:]:
                stripped = text[overlap_len:].strip()
                if stripped:
                    log.debug(f"Stripped echo overlap ({overlap_len} chars): '{text[:overlap_len]}...'")
                    return stripped
                return ""
        return text

    def _do_interim_asr(self) -> bool:
        """Run ASR on the current VAD buffer. Returns True if any sentence was committed."""
        if self._uses_agreement():
            return self._do_interim_agreement()
        return self._do_interim_legacy()

    def _do_interim_legacy(self) -> bool:
        """Single-pass interim ASR. Commits every sentence except the last."""
        with self._vad_lock:
            peek = self._vad.peek_buffer()
        if peek is None:
            return False
        audio, duration = peek
        if duration < 1.5:
            return False

        try:
            result, asr_ms = self._run_asr(audio, "interim")
        except Exception as e:
            log.error(f"Interim ASR error: {e}", exc_info=True)
            return False
        if asr_ms == 0 or result is None:
            return False

        full_text = result["text"].strip()
        if not full_text or not any(c.isalnum() for c in full_text):
            return False

        full_text = self._strip_committed_overlap(full_text)
        if not full_text:
            return False

        split_start = time.perf_counter()
        sentences = self._split_sentences(full_text, result["language"])
        split_ms = (time.perf_counter() - split_start) * 1000
        if len(sentences) <= 1:
            return False
        log.debug(f"Interim split [{result['language']}] ({split_ms:.1f}ms): {len(sentences)} parts -> {sentences}")

        complete = sentences[:-1]
        committed_text = "".join(complete)
        if not committed_text.strip():
            return False

        # Over-trim by 0.3s so committed words are not re-recognized, but keep at
        # least 0.5s for the sentence still being spoken.
        total_samples = len(audio)
        ratio = len(committed_text) / max(len(full_text), 1)
        trim_samples = int(ratio * total_samples) + int(0.3 * 16000)
        max_trim = total_samples - int(0.5 * 16000)
        trim_samples = min(trim_samples, max(max_trim, 0))
        min_trim = int(0.3 * 16000)
        if 0 < trim_samples < min_trim:
            trim_samples = min(min_trim, total_samples // 2)

        actually_committed = False
        for sent in complete:
            text = sent.strip()
            if not text:
                continue
            if self._is_short_utterance(text):
                self._interim_pending += text
                log.debug(f"Interim short utterance buffered: '{text}', pending='{self._interim_pending}'")
                continue

            if self._interim_pending:
                text = self._interim_pending + text
                self._interim_pending = ""

            self._process_segment_text(text, result["language"], asr_ms)
            actually_committed = True

        if not actually_committed:
            return False

        if trim_samples > 0:
            with self._vad_lock:
                self._vad.trim_front(trim_samples)

        self._interim_committed_tail = committed_text[-50:] if len(committed_text) > 50 else committed_text
        self._log_speech_latency("commit")

        self._interim_active = True
        log.info(f"Interim ASR: committed {len(complete)} sentence(s), trimmed {trim_samples / 16000:.2f}s")
        return True

    def _process_segment_text(self, text: str, source_lang: str, asr_ms: float = 0):
        original_text = text.strip()
        if not original_text or not any(c.isalnum() for c in original_text):
            return

        self._emit_message(original_text, source_lang, asr_ms, interim=True)

    def _process_interim_final(self, speech_segment):
        """Handle VAD flush after interim outputs were already made."""
        if self._uses_agreement():
            self._process_agreement_final(speech_segment)
            return
        seg_len = len(speech_segment) / 16000
        log.info(f"Interim final segment: {seg_len:.1f}s")

        try:
            result, asr_ms = self._run_asr(speech_segment, "interim_final")
        except Exception as e:
            log.error(f"Interim final ASR error: {e}", exc_info=True)
            return
        if asr_ms == 0:
            return

        if result is None:
            if self._interim_pending:
                text = self._interim_pending
                self._interim_pending = ""
                lang = self._panel.get_settings().get("asr_language", "auto") if self._panel else "auto"
                if lang == "auto":
                    lang = "unknown"
                self._process_segment_text(text, lang)
            return

        original_text = self._strip_committed_overlap(result["text"].strip())
        if self._interim_pending:
            original_text = self._interim_pending + original_text
            self._interim_pending = ""

        if not original_text or not any(c.isalnum() for c in original_text):
            return
        if _is_noise_segment(seg_len, original_text):
            return

        self._process_segment_text(original_text, result["language"], asr_ms)

    def _capture_loop(self):
        silence_chunk = np.zeros(
            int(
                self._config["audio"]["sample_rate"]
                * self._config["audio"]["chunk_duration"]
            ),
            dtype=np.float32,
        )
        while self._running:
            item = self._audio.get_audio(timeout=1.0)
            if item is None:
                if self._vad._is_speaking and not self._paused:
                    n = self._vad._get_effective_silence_limit() + 1
                    for _ in range(n):
                        with self._vad_lock:
                            seg = self._vad.process_chunk(silence_chunk)
                        if seg is not None and self._asr_ready:
                            self._enqueue_asr("vad_flush", seg)
                            break
                continue

            chunk, mic_rms = item

            if self._paused:
                continue

            rms = float(np.sqrt(np.mean(chunk**2)))

            if self._overlay:
                self._overlay.update_monitor(rms, self._vad.last_confidence, mic_rms)

            with self._vad_lock:
                speech_segment = self._vad.process_chunk(chunk)

            if self._vad._is_speaking and self._speech_started_at is None:
                self._speech_started_at = time.perf_counter()

            if speech_segment is None:
                if (self._incremental_enabled and self._asr_ready
                        and self._vad._is_speaking):
                    buf_samples = self._vad._speech_samples
                    total_dur = buf_samples / 16000
                    elapsed = (buf_samples - self._last_interim_samples) / 16000
                    now = time.perf_counter()
                    cooldown = now - self._last_interim_check_time
                    if total_dur >= self._interim_interval and elapsed >= self._interim_interval and cooldown >= 1.0:
                        self._last_interim_check_time = now
                        self._enqueue_asr("interim", None)
                continue

            if not self._asr_ready:
                log.debug("ASR not ready, dropping segment")
                continue

            self._enqueue_asr("vad_flush", speech_segment)

    def _enqueue_asr(self, seg_type: str, segment):
        try:
            self._asr_queue.put_nowait((seg_type, segment))
        except queue.Full:
            try:
                dropped = self._asr_queue.get_nowait()
                log.warning(f"ASR queue full, dropped {dropped[0]} segment")
            except queue.Empty:
                pass
            try:
                self._asr_queue.put_nowait((seg_type, segment))
            except queue.Full:
                log.warning("ASR queue still full after drop, skipping segment")

    def _asr_loop(self):
        while self._running:
            try:
                item = self._asr_queue.get(timeout=1.0)
            except queue.Empty:
                # Recycle while idle; guarded because an error here would kill this
                # thread and silence ASR for the rest of the session.
                try:
                    self._maybe_recycle_asr_worker()
                except Exception:
                    log.error("ASR worker recycle check failed", exc_info=True)
                continue

            if item is None:
                break

            try:
                self._handle_asr_item(*item)
            except Exception:
                log.error(f"ASR {item[0]} segment failed", exc_info=True)
                self._reset_interim_state()

    def _handle_asr_item(self, seg_type, segment):
        if seg_type == "vad_flush":
            if self._interim_active:
                self._process_interim_final(segment)
            else:
                self._process_segment(segment)
            self._reset_interim_state()
        elif seg_type == "interim":
            self._drain_interim_duplicates()
            self._do_interim_asr()
            with self._vad_lock:
                self._last_interim_samples = self._vad._speech_samples

    def _drain_interim_duplicates(self):
        while True:
            try:
                item = self._asr_queue.get_nowait()
            except queue.Empty:
                break
            if item is None or item[0] != "interim":
                self._asr_queue.put(item)
                break


def main():
    setup_logging()
    log.info("LiveTranslate starting...")
    config = load_config()
    config.setdefault("asr", {})
    config["asr"].setdefault("asr_engine", DEFAULT_ASR_ENGINE)
    config["asr"].setdefault("funasr_model", DEFAULT_FUNASR_MODEL)
    config["asr"].setdefault("sherpa_model", DEFAULT_SHERPA_MODEL)
    saved = _load_saved_settings()
    if migrate_deepseek_models(saved):
        log.info("DeepSeek models moved from retired deepseek-chat/-reasoner to deepseek-flash")
        _save_settings(saved)
    _needs_migration = bool(saved) and saved.get("asr_migration", 0) < ASR_MIGRATION_VERSION
    asr_migrated = migrate_to_sherpa(saved)
    if _needs_migration:
        _save_settings(saved)
    if asr_migrated:
        log.info("ASR engine migrated: FunASR SenseVoice -> sherpa-onnx SenseVoice int8")

    _asr_eng = (saved or {}).get(
        "asr_engine", config["asr"].get("asr_engine", DEFAULT_ASR_ENGINE)
    )
    _funasr_model = (saved or {}).get(
        "funasr_model", config["asr"].get("funasr_model", DEFAULT_FUNASR_MODEL)
    )
    _sherpa_model = (saved or {}).get(
        "sherpa_model", config["asr"].get("sherpa_model", DEFAULT_SHERPA_MODEL)
    )
    _active_idx = (saved or {}).get("active_model", 0)
    _models = (saved or {}).get("models", [])
    if 0 <= _active_idx < len(_models):
        _m = _models[_active_idx]
        _model_info = f"{_m.get('name', '?')} ({_m.get('model', '?')})"
    else:
        _model_info = f"{config['translation']['model']} (default)"
    if _asr_eng == "funasr":
        log.info(
            f"Config loaded: ASR={_asr_eng}/{_funasr_model}, "
            f"Translator={_model_info}"
        )
    elif _asr_eng == "sherpa":
        log.info(
            f"Config loaded: ASR={_asr_eng}/{_sherpa_model}, "
            f"Translator={_model_info}"
        )
    else:
        log.info(f"Config loaded: ASR={_asr_eng}, Translator={_model_info}")

    # Must precede widget creation: labels are translated at construction.
    if saved and saved.get("ui_lang"):
        set_lang(saved["ui_lang"])

    os.environ["QT_LOGGING_RULES"] = (
        "qt.text.font.db=false;qt.qpa.fonts.warning=false"
    )
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    from single_instance import SingleInstance
    instance = SingleInstance(app)
    if not instance.acquire():
        log.info("LiveTranslate is already running; brought it to the front")
        sys.exit(0)
    # Pin a TrueType UI font: DirectWrite fails on the "MS Sans Serif" bitmap
    # font Windows may resolve as the default.
    import theme
    theme.apply_app_font((saved or {}).get("ui_font", ""))
    _app_icon = create_app_icon()
    app.setWindowIcon(_app_icon)
    theme.apply_app_theme(saved or {})
    import frame_clock
    frame_clock.install()

    first_run_local = False
    if not SETTINGS_FILE.exists():
        wizard = SetupWizardDialog()
        if wizard.exec() != QDialog.DialogCode.Accepted:
            sys.exit(0)
        saved = _load_saved_settings()
        log.info("Setup wizard completed")

        from dialogs import DEEPSEEK_PRESET, ModelEditDialog, TranslationSetupDialog

        choice = TranslationSetupDialog()
        choice.exec()
        if choice.choice == "api":
            dlg = ModelEditDialog(None, dict(DEEPSEEK_PRESET))
            dlg.setWindowTitle(t("setup_api_title"))
            if dlg.exec() == QDialog.DialogCode.Accepted:
                data = dlg.get_data()
                if data.get("api_key"):
                    saved["models"] = [data]
                    saved["active_model"] = 0
                    _save_settings(saved)
                    log.info(f"Translation API configured: {data['name']}")
        elif choice.choice == "local":
            first_run_local = True
    else:
        saved = saved or {}
        current_engine = saved.get(
            "asr_engine", config["asr"].get("asr_engine", DEFAULT_ASR_ENGINE)
        )
        if not engine_available(current_engine):
            log.info("ASR engine %s is unavailable; switching to sherpa", current_engine)
            current_engine = DEFAULT_ASR_ENGINE
            saved["asr_engine"] = current_engine
            saved.setdefault(
                "sherpa_model", config["asr"].get("sherpa_model", DEFAULT_SHERPA_MODEL)
            )
            _save_settings(saved)
        missing = get_missing_models(
            current_engine,
            asr_cache_model(
                current_engine, saved, config["asr"].get("model_size", "medium")
            ),
            saved.get("hub", "ms"),
        )
        if missing:
            log.info(f"Missing models: {[m['name'] for m in missing]}")
            dlg = ModelDownloadDialog(
                missing,
                hub=saved.get("hub", "ms"),
                proxy=saved.get("download_proxy", "system"),
            )
            if dlg.exec() != QDialog.DialogCode.Accepted:
                asr_missing = any(m.get("type") != "silero-vad" for m in missing)
                if asr_missing:
                    whisper_model = saved.get(
                        "whisper_model_size", config["asr"]["model_size"]
                    )
                    funasr_model = saved.get(
                        "funasr_model",
                        config["asr"].get("funasr_model", DEFAULT_FUNASR_MODEL),
                    )
                    patch = suggest_fallback_asr_engine(
                        current_engine,
                        hub=saved.get("hub", "ms"),
                        whisper_model=whisper_model,
                        funasr_model=funasr_model,
                    )
                    if patch:
                        saved.update(patch)
                        _save_settings(saved)
                        log.info(
                            "Model download was not completed; "
                            f"falling back to {patch.get('asr_engine')}"
                        )
                    else:
                        log.info(
                            "Model download was not completed and no cached "
                            "ASR engine is available"
                        )
                else:
                    log.info("Silero download was not completed; continuing startup")

    log_window = LogWindow()
    log_handler = log_window.get_handler()
    logging.getLogger().addHandler(log_handler)

    overlay = SubtitleOverlay()
    if saved:
        if saved.get("style"):
            overlay.apply_style(saved["style"])
        overlay.set_models(saved.get("models", []), saved.get("active_model", 0))
        overlay.set_target_language(saved.get("target_language", "zh"))
        overlay.set_source_language(saved.get("asr_language", "auto"))
        ox = saved.get("overlay_x")
        oy = saved.get("overlay_y")
        ow = saved.get("overlay_w")
        oh = saved.get("overlay_h")
        if ox is not None and oy is not None:
            if SubtitleWindow._is_pos_visible(ox, oy):
                overlay.move(ox, oy)
            else:
                screen = QApplication.primaryScreen()
                geo = screen.availableGeometry()
                overlay.move(geo.right() - overlay.width() - 20, geo.bottom() - overlay.height() - 60)
        if ow and oh:
            overlay.resize(ow, oh)
    overlay.show()
    app.processEvents()

    panel = ControlPanel(config, saved_settings=saved)

    subwin_cfg = (saved or {}).get("subtitle_mode")
    subwin = SubtitleWindow(subwin_cfg)
    subwin_was_enabled = (subwin_cfg or {}).get("enabled", False)

    live_trans = LiveTranslateApp(config)
    live_trans.set_overlay(overlay)
    live_trans.set_subtitle_window(subwin)
    live_trans.set_panel(panel)

    def _deferred_init():
        panel._apply_settings()
        if asr_migrated:
            overlay.notify(t("asr_migrated_title"), t("asr_migrated_body"), True)
        models = panel.get_settings().get("models", [])
        active_idx = panel.get_settings().get("active_model", 0)
        overlay.set_models(models, active_idx)
        target = panel.get_settings().get("target_language", "zh")
        overlay.set_target_language(target)
        asr_lang = panel.get_settings().get("asr_language", "auto")
        overlay.set_source_language(asr_lang)
        style = panel.get_settings().get("style")
        if style:
            overlay.apply_style(style)
        active_model = panel.get_active_model()
        if active_model:
            live_trans._on_model_changed(active_model)
        live_trans.apply_obs_settings(panel.get_settings().get("subtitle_mode") or {})
        # The first ASR load waits in a nested event loop inside _apply_settings; a modal
        # dialog opened before it returns would keep the pipeline from activating.
        QTimer.singleShot(300, _after_start)

    QTimer.singleShot(100, _deferred_init)

    def _after_start():
        from paths import app_version

        if first_run_local:
            panel.install_local_model()
        version = app_version()
        last = panel.get_settings().get("last_version")
        if version and version != last:
            panel.update_settings({"last_version": version})
            if last:
                from dialogs import show_whats_new

                show_whats_new(version)

    overlay.cleared.connect(live_trans.clear_subtitles)

    tray = QSystemTrayIcon()
    tray.setToolTip(t("tray_tooltip"))
    tray.setIcon(_app_icon)

    menu = QMenu()

    pause_action = QAction(t("tray_pause"))
    _is_running = [True]

    def on_start():
        try:
            live_trans.start()
            overlay.set_running(True)
            _is_running[0] = True
            pause_action.setText(t("tray_pause"))
        except Exception as e:
            log.error(f"Start error: {e}", exc_info=True)

    def on_pause():
        live_trans.pause()
        overlay.set_running(False)
        _is_running[0] = False
        pause_action.setText(t("tray_resume"))

    def on_resume():
        live_trans.resume()
        overlay.set_running(True)
        _is_running[0] = True
        pause_action.setText(t("tray_pause"))

    def on_toggle_pause():
        if _is_running[0]:
            on_pause()
        else:
            on_resume()

    pause_action.triggered.connect(on_toggle_pause)
    menu.addAction(pause_action)
    menu.addSeparator()

    overlay_toggle_action = QAction(t("tray_hide_overlay"))

    _hide_notified = [False]

    def on_toggle_overlay():
        if overlay.isVisible():
            overlay.hide()
            overlay_toggle_action.setText(t("tray_show_overlay"))
            if not _hide_notified[0]:
                _hide_notified[0] = True
                tray.showMessage(
                    "LiveTranslate",
                    t("hide_tray_hint"),
                    QSystemTrayIcon.MessageIcon.Information,
                    3000,
                )
        else:
            overlay.show()
            overlay.raise_()
            overlay_toggle_action.setText(t("tray_hide_overlay"))

    overlay_toggle_action.triggered.connect(on_toggle_overlay)

    def on_second_launch():
        if not overlay.isVisible():
            on_toggle_overlay()
        overlay.raise_()
        overlay.activateWindow()

    instance.activated.connect(on_second_launch)
    menu.addAction(overlay_toggle_action)

    def _save_overlay_pos():
        pos = overlay.pos()
        size = overlay.size()
        panel.update_settings({
            "overlay_x": pos.x(), "overlay_y": pos.y(),
            "overlay_w": size.width(), "overlay_h": size.height(),
        })

    overlay.position_changed.connect(_save_overlay_pos)

    subwin_toggle_action = QAction(t("subwin_show"), checkable=True)

    def _save_subwin_state():
        sm = dict(panel.get_settings().get("subtitle_mode") or {})
        sm["enabled"] = subwin.isVisible()
        pos = subwin.pos()
        sm["window_x"] = pos.x()
        sm["window_y"] = pos.y()
        panel.update_settings({"subtitle_mode": sm})

    _subwin_notified = [False]

    def on_toggle_subwin(checked):
        if checked:
            subwin.show()
            subwin.raise_()
            if not _subwin_notified[0]:
                _subwin_notified[0] = True
                tray.showMessage(
                    "LiveTranslate",
                    t("subwin_drag_hint"),
                    QSystemTrayIcon.MessageIcon.Information,
                    3000,
                )
        else:
            subwin.hide()
        overlay.set_subtitle_checked(checked)
        _save_subwin_state()

    subwin_toggle_action.toggled.connect(on_toggle_subwin)
    subwin.position_changed.connect(_save_subwin_state)

    def _on_subwin_closed():
        subwin_toggle_action.blockSignals(True)
        subwin_toggle_action.setChecked(False)
        subwin_toggle_action.blockSignals(False)
        overlay.set_subtitle_checked(False)
        _save_subwin_state()

    subwin.window_closed.connect(_on_subwin_closed)

    if subwin_was_enabled:
        subwin_toggle_action.setChecked(True)

    menu.addAction(subwin_toggle_action)

    subwin_ct_action = QAction(t("subwin_click_through_tray"), checkable=True)
    _subwin_init = panel.get_settings().get("subtitle_mode") or {}
    subwin_ct_action.setChecked(bool(_subwin_init.get("click_through", False)))

    def on_toggle_subwin_ct(checked):
        subwin.set_click_through(checked)
        sm = dict(panel.get_settings().get("subtitle_mode") or {})
        sm["click_through"] = checked
        panel.update_subtitle_settings(sm)
        panel.update_settings({"subtitle_mode": sm})

    subwin_ct_action.toggled.connect(on_toggle_subwin_ct)
    menu.addAction(subwin_ct_action)

    def _on_overlay_subtitle_toggle():
        subwin_toggle_action.setChecked(not subwin_toggle_action.isChecked())

    overlay.subtitle_toggled.connect(_on_overlay_subtitle_toggle)

    def _on_panel_subtitle_changed(s):
        subwin.apply_settings(s)
        subwin_ct_action.blockSignals(True)
        subwin_ct_action.setChecked(bool(s.get("click_through", False)))
        subwin_ct_action.blockSignals(False)
        live_trans.apply_obs_settings(s)

    panel.subtitle_settings_changed.connect(_on_panel_subtitle_changed)

    def _on_reset_positions():
        screen = QApplication.primaryScreen()
        geo = screen.availableGeometry()
        subwin.move(100, 100)
        _save_subwin_state()
        ow, oh = overlay.width(), overlay.height()
        overlay.move(geo.right() - ow - 50, geo.bottom() - oh - 100)
        _save_overlay_pos()

    panel.reset_positions.connect(_on_reset_positions)

    menu.addSeparator()

    log_action = QAction(t("tray_show_log"))
    panel_action = QAction(t("tray_show_panel"))

    def on_toggle_log():
        if log_window.isVisible():
            log_window.hide()
        else:
            log_window.show()
            log_window.raise_()

    def on_toggle_panel():
        if panel.isVisible():
            panel.hide()
        else:
            panel.show()
            panel.raise_()
            panel.activateWindow()

    log_action.triggered.connect(on_toggle_log)
    panel_action.triggered.connect(on_toggle_panel)
    menu.addAction(panel_action)
    menu.addAction(log_action)
    menu.addSeparator()

    overlay_menu = QMenu(t("tray_menu_overlay"))

    ct_action = QAction(t("click_through"), checkable=True)
    topmost_action = QAction(t("top_most"), checkable=True)
    topmost_action.setChecked(True)
    autoscroll_action = QAction(t("auto_scroll"), checkable=True)
    autoscroll_action.setChecked(True)
    taskbar_action = QAction(t("taskbar"), checkable=True)

    _opt_actions = {
        "click_through": ct_action,
        "topmost": topmost_action,
        "auto_scroll": autoscroll_action,
        "taskbar": taskbar_action,
    }
    for _name, _act in _opt_actions.items():
        _act.toggled.connect(lambda v, n=_name: overlay.set_option(n, v))
    overlay.option_toggled.connect(
        lambda n, v: _opt_actions[n].setChecked(v) if n in _opt_actions else None
    )

    overlay_menu.addAction(ct_action)
    overlay_menu.addAction(topmost_action)
    overlay_menu.addAction(autoscroll_action)
    overlay_menu.addAction(taskbar_action)
    menu.addMenu(overlay_menu)

    model_menu = QMenu(t("tray_menu_model"))
    model_action_group = QActionGroup(model_menu)
    model_action_group.setExclusive(True)

    def _rebuild_model_menu():
        for a in model_action_group.actions():
            model_action_group.removeAction(a)
        model_menu.clear()
        settings = panel.get_settings()
        models = settings.get("models", [])
        active = settings.get("active_model", 0)
        for i, m in enumerate(models):
            name = m.get("name", m.get("model", "?"))
            action = QAction(name, checkable=True)
            if i == active:
                action.setChecked(True)
            model_action_group.addAction(action)
            action.triggered.connect(lambda checked, idx=i: _on_tray_model_switch(idx))
            model_menu.addAction(action)

    def _on_tray_model_switch(index):
        panel.set_active_model(index)

    def on_overlay_model_switch(index):
        panel.set_active_model(index)
        _rebuild_model_menu()

    model_menu.aboutToShow.connect(_rebuild_model_menu)
    menu.addMenu(model_menu)

    lang_menu = QMenu(t("tray_menu_target_lang"))
    lang_action_group = QActionGroup(lang_menu)
    lang_action_group.setExclusive(True)
    _lang_actions = {}
    lang_more_menu = QMenu(t("tray_more_langs"))

    for code, native in LANGUAGES:
        if code == "auto":
            continue
        action = QAction(f"{code} - {native}", checkable=True)
        lang_action_group.addAction(action)
        action.triggered.connect(lambda checked, lc=code: _on_tray_lang_switch(lc))
        if code in COMMON_LANG_CODES:
            lang_menu.addAction(action)
        else:
            lang_more_menu.addAction(action)
        _lang_actions[code] = action

    lang_menu.addMenu(lang_more_menu)

    current_target = panel.get_settings().get("target_language", "zh")
    if current_target in _lang_actions:
        _lang_actions[current_target].setChecked(True)

    def _on_tray_lang_switch(lang_code):
        overlay.set_target_language(lang_code)
        live_trans._on_target_language_changed(lang_code)

    def _on_overlay_lang_changed(lang_code):
        if lang_code in _lang_actions:
            _lang_actions[lang_code].setChecked(True)

    overlay.target_language_changed.connect(_on_overlay_lang_changed)

    def _on_panel_target_lang(lang_code):
        overlay.set_target_language(lang_code)
        live_trans._on_target_language_changed(lang_code)
        _on_overlay_lang_changed(lang_code)

    panel.target_language_changed.connect(_on_panel_target_lang)

    menu.addMenu(lang_menu)

    asr_lang_menu = QMenu(t("tray_menu_asr_lang"))
    asr_lang_action_group = QActionGroup(asr_lang_menu)
    asr_lang_action_group.setExclusive(True)
    _asr_lang_actions = {}
    asr_more_menu = QMenu(t("tray_more_langs"))

    for code, native in LANGUAGES:
        label = t("asr_lang_auto") if code == "auto" else native
        action = QAction(f"{code} - {label}", checkable=True)
        asr_lang_action_group.addAction(action)
        action.triggered.connect(lambda checked, c=code: _on_tray_asr_lang(c))
        if code in COMMON_LANG_CODES:
            asr_lang_menu.addAction(action)
        else:
            asr_more_menu.addAction(action)
        _asr_lang_actions[code] = action

    asr_lang_menu.addMenu(asr_more_menu)

    current_asr_lang = panel.get_settings().get("asr_language", "auto")
    if current_asr_lang in _asr_lang_actions:
        _asr_lang_actions[current_asr_lang].setChecked(True)

    def _on_tray_asr_lang(code):
        live_trans._set_asr_language(code)
        panel.set_asr_language(code)
        if code in _asr_lang_actions:
            _asr_lang_actions[code].setChecked(True)

    menu.addMenu(asr_lang_menu)
    menu.addSeparator()

    export_menu = QMenu(t("export_menu"))
    export_orig_action = QAction(t("export_original"))
    export_trans_action = QAction(t("export_translation"))
    export_all_action = QAction(t("export_all"))
    export_orig_action.triggered.connect(lambda: overlay.export_messages("original", parent=panel))
    export_trans_action.triggered.connect(lambda: overlay.export_messages("translation", parent=panel))
    export_all_action.triggered.connect(lambda: overlay.export_messages("both", parent=panel))
    export_menu.addAction(export_orig_action)
    export_menu.addAction(export_trans_action)
    export_menu.addAction(export_all_action)
    menu.addMenu(export_menu)
    menu.addSeparator()

    quit_action = QAction(t("quit"))

    _quitting = [False]

    def on_quit(after=None):
        """Shut down; ``after`` runs once every child process has exited."""
        if _quitting[0]:
            return
        _quitting[0] = True
        instance.stop_listening()
        overlay.flush_pending()
        panel.flush_pending()
        # stop() can wait on ASR and in-flight translations; hide everything first
        for window in (overlay, subwin, panel, log_window):
            window.hide()
        tray.hide()
        app.processEvents()
        live_trans.stop()
        instance.release()
        if after is not None:
            try:
                after()
            except Exception:
                log.exception("Post-quit action failed")
        app.quit()

    quit_action.triggered.connect(lambda: on_quit())
    panel.quit_requested.connect(on_quit)
    menu.addAction(quit_action)

    overlay.settings_requested.connect(on_toggle_panel)
    overlay.target_language_changed.connect(live_trans._on_target_language_changed)

    def _on_overlay_source_lang(code):
        _on_tray_asr_lang(code)
        overlay.set_source_language(code)

    def _on_panel_asr_lang_changed(code):
        overlay.set_source_language(code)
        if code in _asr_lang_actions:
            _asr_lang_actions[code].setChecked(True)

    overlay.source_language_changed.connect(_on_overlay_source_lang)
    panel.asr_language_changed.connect(_on_panel_asr_lang_changed)
    overlay.model_switch_requested.connect(on_overlay_model_switch)
    overlay.start_requested.connect(on_resume)
    overlay.stop_requested.connect(on_pause)
    overlay.hide_requested.connect(on_toggle_overlay)
    overlay.quit_requested.connect(lambda: on_quit())

    def _on_anki_requested(word, sentence, translation, ts):
        import anki

        settings = panel.get_settings()

        def _work():
            try:
                anki.add_card(settings, word, sentence, translation, ts)
                overlay.notify(t("anki_added"), word or sentence[:40], True)
            except anki.AnkiError as e:
                log.warning(f"Anki: {e}")
                overlay.notify(t("anki_failed"), str(e), False)

        threading.Thread(target=_work, daemon=True).start()

    overlay.anki_requested.connect(_on_anki_requested)

    tray.setContextMenu(menu)
    tray.show()

    def _on_memory_warning(rss_mb: float):
        tray.showMessage(
            "LiveTranslate",
            t("mem_warning_msg").format(rss=int(rss_mb)),
            QSystemTrayIcon.MessageIcon.Warning,
            10000,
        )

    live_trans.set_memory_warning_callback(_on_memory_warning)

    QTimer.singleShot(500, on_start)

    signal.signal(signal.SIGINT, lambda *_: on_quit())
    # Wake the interpreter periodically so SIGINT is handled during the Qt loop.
    timer = QTimer()
    timer.timeout.connect(lambda: None)
    timer.start(200)

    code = app.exec()
    # Do not wait for non-daemon pool threads of an abandoned hub download; run atexit hooks, then leave.
    atexit._run_exitfuncs()
    logging.shutdown()
    os._exit(code)


if __name__ == "__main__":
    import updater

    updater.bootstrap()
    if updater.handle_cli():
        raise SystemExit(0)
    main()
