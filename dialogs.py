import json
import logging
import re
import sys
import threading

from PySide6.QtCore import QEvent, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)

from model_manager import MODELS_DIR, _MODEL_SIZE_BYTES, dir_size, download_asr, download_silero, sherpa_profile
from local_mt import DownloadCancelled, InvalidArgsError, parse_extra_args
from translator import THINKING_STYLES
from i18n import t, get_lang
from log_window import LogView
from ui_kit import FluentDialog, Row, combo, switch
from qfluentwidgets import (
    CaptionLabel,
    CheckBox,
    DoubleSpinBox,
    FluentIcon as FIF,
    IndeterminateProgressBar,
    LineEdit,
    PasswordLineEdit,
    PlainTextEdit,
    PrimaryPushButton,
    ProgressBar,
    PushButton,
    ScrollArea,
    SpinBox,
    StrongBodyLabel,
    TransparentToolButton,
)

log = logging.getLogger("LiveTranslate.Dialogs")

_ERROR_LIGHT = QColor(176, 32, 32)
_ERROR_DARK = QColor(255, 128, 118)


def available_screen_height(widget: QWidget) -> int:
    """Keeps windows on-screen at high DPI (issue #39: 150% on FHD leaves ~688 logical px)."""
    screen = widget.screen() or QApplication.primaryScreen()
    if screen is None:
        return 600
    return screen.availableGeometry().height() - 60


class _ContentSizedScrollArea(ScrollArea):
    """sizeHint tracks the content instead of QScrollArea's 36x24 font-height cap."""

    def sizeHint(self) -> QSize:
        content = self.widget()
        if content is None:
            return super().sizeHint()
        frame = 2 * self.frameWidth()
        hint = content.sizeHint() + QSize(frame, frame)
        hint.setWidth(hint.width() + self.verticalScrollBar().sizeHint().width())
        return hint


def make_scroll_area(content: QWidget) -> ScrollArea:
    area = _ContentSizedScrollArea()
    area.setWidget(content)
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setStyleSheet("QScrollArea{background:transparent;border:none}")
    area.viewport().setAutoFillBackground(False)
    content.setAutoFillBackground(False)
    return area


SETTINGS_FILE = None
_save_settings = None


class _LogCapture(logging.Handler):
    def __init__(self, callback):
        super().__init__()
        self._callback = callback
        self.thread_id = None
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record):
        if self.thread_id is not None and record.thread != self.thread_id:
            return
        try:
            self._callback(self.format(record))
        except Exception:
            pass


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class _StderrCapture:
    def __init__(self, callback, original, handler=None):
        self._cb = callback
        self._orig = original
        self._handler = handler

    def write(self, text):
        if self._orig:
            self._orig.write(text)
        if not text:
            return
        thread_id = self._handler.thread_id if self._handler else None
        if thread_id is not None and threading.get_ident() != thread_id:
            return
        cleaned = _ANSI_RE.sub("", text)
        for line in cleaned.splitlines():
            line = line.strip()
            if line:
                self._cb(line)

    def flush(self):
        if self._orig:
            self._orig.flush()

    def isatty(self):
        return False


def _section(text: str, first: bool = False) -> QWidget:
    box = QWidget()
    lay = QVBoxLayout(box)
    lay.setContentsMargins(2, 0 if first else 14, 0, 2)
    lay.setSpacing(0)
    lay.addWidget(StrongBodyLabel(text))
    return box


def _line(placeholder: str = "") -> LineEdit:
    edit = LineEdit()
    edit.setMinimumWidth(240)
    edit.setMaximumWidth(320)
    edit.setClearButtonEnabled(True)
    if placeholder:
        edit.setPlaceholderText(placeholder)
    return edit


def _price_box() -> DoubleSpinBox:
    box = DoubleSpinBox()
    box.setRange(0, 999)
    box.setDecimals(2)
    box.setSuffix(t("price_suffix"))
    box.setSpecialValueText("-")
    box.setMinimumWidth(140)
    return box


class _Fold(QWidget):
    toggled = Signal(bool)

    def __init__(self, title: str):
        super().__init__()
        self._open = False
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 10, 0, 0)
        root.setSpacing(4)
        head = QHBoxLayout()
        head.setSpacing(2)
        self._chevron = TransparentToolButton(FIF.CHEVRON_RIGHT_MED)
        self._chevron.setFixedSize(28, 28)
        self._chevron.setCursor(Qt.CursorShape.PointingHandCursor)
        self._chevron.clicked.connect(self.toggle)
        self._title = StrongBodyLabel(title)
        self._title.setCursor(Qt.CursorShape.PointingHandCursor)
        self._title.installEventFilter(self)
        head.addWidget(self._chevron)
        head.addWidget(self._title)
        head.addStretch(1)
        root.addLayout(head)
        self.body = QWidget()
        self.body_lay = QVBoxLayout(self.body)
        self.body_lay.setContentsMargins(0, 0, 0, 0)
        self.body_lay.setSpacing(4)
        self.body.hide()
        root.addWidget(self.body)

    def eventFilter(self, obj, event):
        if obj is self._title and event.type() == QEvent.Type.MouseButtonRelease:
            if event.button() == Qt.MouseButton.LeftButton:
                self.toggle()
            return True
        return super().eventFilter(obj, event)

    def toggle(self):
        self.set_open(not self._open)

    def set_open(self, open_):
        open_ = bool(open_)
        if self._open == open_:
            return
        self._open = open_
        self.body.setVisible(open_)
        self.body.setMinimumHeight(self.body_lay.sizeHint().height() if open_ else 0)
        self._chevron.setIcon(FIF.CHEVRON_DOWN_MED if open_ else FIF.CHEVRON_RIGHT_MED)
        self.toggled.emit(open_)


class _LiveLogDialog(FluentDialog):
    _log_signal = Signal(str)
    _size_signal = Signal(int, int)

    def __init__(self, title: str, parent=None):
        super().__init__(parent, title)
        self.setMinimumWidth(640)
        self._closing = False
        self._cancel = threading.Event()
        self._capturing = False
        self._orig_stderr = None
        self._stderr_swapped = False
        self._error = None
        self._log_signal.connect(self._append_log)
        self._size_signal.connect(self._on_size)
        self._log_handler = _LogCapture(self._log_signal.emit)
        self._log_handler.setLevel(logging.INFO)

        self._root = self.body

    def _build_progress(self, status_text: str) -> QWidget:
        self._status = StrongBodyLabel(status_text)
        self._status.setWordWrap(True)
        self._bar = IndeterminateProgressBar(self, start=False)
        self._size_bar = ProgressBar()
        self._size_bar.setRange(0, 1000)
        self._size_bar.hide()
        self._detail = CaptionLabel("")
        self._log_toggle = PushButton(t("btn_log"))
        self._log_toggle.clicked.connect(self._toggle_log)
        self._log_view = LogView()
        self._log_view.setFixedHeight(220)
        self._log_view.hide()
        self._progress = QWidget()
        lay = QVBoxLayout(self._progress)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        lay.addWidget(self._status)
        lay.addWidget(self._bar)
        lay.addWidget(self._size_bar)
        row = QHBoxLayout()
        row.addWidget(self._detail)
        row.addStretch(1)
        row.addWidget(self._log_toggle)
        lay.addLayout(row)
        lay.addWidget(self._log_view)
        self._progress.hide()
        return self._progress

    def _toggle_log(self):
        self._show_log(not self._log_view.isVisible())

    def _show_log(self, visible: bool):
        if self._log_view.isVisible() == visible:
            return
        delta = self._log_view.height() + 8
        target = self.height() + (delta if visible else -delta)
        self._log_view.setVisible(visible)
        # The layout may already have grown the window; size from the height before the toggle once it settles.
        QTimer.singleShot(0, lambda: self._fit_log_height(target))

    def _fit_log_height(self, target):
        if not self._closing:
            self._progress.layout().activate()
            self.layout().activate()
            self.resize(self.width(), min(max(self.minimumSizeHint().height(), target), available_screen_height(self)))

    def _track_size(self, thread, total: int, root=None):
        """Report download progress as the growth of the models folder while `thread` runs."""
        if total <= 0:
            return
        root = root or MODELS_DIR
        base = dir_size(root)

        def run():
            while thread.is_alive() and not self._closing:
                self._size_signal.emit(max(0, dir_size(root) - base), total)
                thread.join(0.5)

        threading.Thread(target=run, daemon=True).start()

    def _on_size(self, done, total):
        if self._closing or not self._capturing:
            return
        self._bar.hide()
        self._size_bar.show()
        self._size_bar.setValue(min(990, int(done * 1000 / total)))
        self._detail.setText(f"{done / 1024 ** 2:.0f} / {total / 1024 ** 2:.0f} MB")

    def _bind_log_thread(self):
        """Called from the worker thread: keep only its own log lines."""
        self._log_handler.thread_id = threading.get_ident()

    def _append_log(self, text):
        self._log_view.append(text, logging.INFO)

    def _begin_capture(self, stderr=False):
        if self._capturing:
            return
        self._status.setTextColor()
        self._bar.setVisible(True)
        self._bar.setError(False)
        logging.getLogger().addHandler(self._log_handler)
        if stderr:
            self._orig_stderr = sys.stderr
            self._stderr_swapped = True
            sys.stderr = _StderrCapture(self._log_signal.emit, self._orig_stderr, self._log_handler)
        self._capturing = True

    def _end_capture(self):
        if not self._capturing:
            return
        self._capturing = False
        logging.getLogger().removeHandler(self._log_handler)
        if self._stderr_swapped:
            sys.stderr = self._orig_stderr
            self._orig_stderr = None
            self._stderr_swapped = False
        self._bar.stop()

    def _mark_failed(self, message: str):
        self._end_capture()
        self._status.setText(message)
        self._status.setTextColor(_ERROR_LIGHT, _ERROR_DARK)
        self._bar.setVisible(False)
        self._size_bar.setError(True)
        self._log_view.append(message, logging.ERROR)
        self._show_log(True)

    def _mark_ok(self, message: str):
        self._end_capture()
        self._status.setText(message)
        self._status.setTextColor()
        self._bar.setVisible(False)
        self._size_bar.setValue(1000)
        self._log_view.append(message, logging.INFO)

    def _stop_timers(self):
        for name in ("_poll_timer", "_auto_timer", "_kick", "_finish_timer"):
            timer = getattr(self, name, None)
            if timer is not None:
                timer.stop()

    def _schedule_accept(self):
        self._finish_timer = QTimer(self)
        self._finish_timer.setSingleShot(True)
        self._finish_timer.timeout.connect(self.accept)
        self._finish_timer.start(500)

    def _watch_thread(self):
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(200)
        self._poll_timer.timeout.connect(self._check_done)
        self._poll_timer.start()

    def done(self, result):
        if self._closing:
            return
        self._closing = True
        self._cancel.set()
        self._stop_timers()
        self._end_capture()
        super().done(result)


class _ModelLoadDialog(_LiveLogDialog):
    def __init__(self, message, parent=None):
        super().__init__("LiveTranslate", parent)
        self.titleBar.closeBtn.hide()
        self._root.addWidget(self._build_progress(" ".join(str(message).split())))
        self._progress.show()
        self._begin_capture(stderr=False)
        self.resize(680, self.sizeHint().height())

    def reject(self):
        pass


class SetupWizardDialog(_LiveLogDialog):
    def __init__(self, parent=None):
        super().__init__(t("window_setup"), parent)
        self.setMinimumWidth(520)
        self.setMinimumHeight(220)

        default_hub = "ms" if get_lang() == "zh" else "hf"
        self._hub_combo = combo(
            [
                ("ms", t("hub_modelscope_full")),
                ("hf", t("hub_huggingface_full")),
            ],
            default_hub,
            260,
        )
        self._hub_combo.setMaximumWidth(320)
        log.info(
            f"Default hub by lang: {get_lang()} -> "
            f"{'ms (ModelScope)' if default_hub == 'ms' else 'hf (HuggingFace)'}"
        )
        self._root.addWidget(Row(t("group_download_source"), None, self._hub_combo))

        self._proxy_mode = combo(
            [
                ("none", t("proxy_none")),
                ("system", t("proxy_system")),
                ("custom", t("proxy_custom")),
            ],
            "system",
            180,
        )
        self._proxy_url = _line("http://127.0.0.1:7890")
        self._proxy_url.setEnabled(False)
        self._proxy_fold = _Fold(t("row_proxy"))
        self._proxy_fold.body_lay.addWidget(Row(t("row_proxy"), None, self._proxy_mode))
        self._proxy_fold.body_lay.addWidget(Row(t("row_proxy_url"), None, self._proxy_url))
        self._proxy_fold.toggled.connect(lambda _o: QTimer.singleShot(0, self._fit_height))
        self._proxy_fold.toggled.connect(lambda _o: self._reset_countdown())
        self._root.addWidget(self._proxy_fold)

        self._root.addWidget(self._build_progress(""), 1)

        self._download_btn = PrimaryPushButton(t("btn_start_download"))
        self._download_btn.clicked.connect(self._start_download)
        self._cancel_btn = PushButton(t("btn_cancel"))
        self._cancel_btn.clicked.connect(self.reject)
        self.add_buttons(self._cancel_btn, self._download_btn)

        self._countdown = 15
        self._auto_timer = QTimer(self)
        self._auto_timer.setInterval(1000)
        self._auto_timer.timeout.connect(self._tick_countdown)
        self._proxy_mode.currentIndexChanged.connect(self._on_proxy_mode_changed)
        self._proxy_url.textEdited.connect(self._reset_countdown)
        self._hub_combo.currentIndexChanged.connect(self._reset_countdown)
        self._auto_timer.start()
        self._update_btn_countdown()
        self.resize(560, self.sizeHint().height())

    def _fit_height(self):
        self.resize(self.width(), min(self.sizeHint().height(), available_screen_height(self)))

    def _update_btn_countdown(self):
        self._download_btn.setText(f"{t('btn_start_download')} ({self._countdown}s)")

    def _reset_countdown(self):
        if self._capturing:
            return
        self._countdown = 15
        self._auto_timer.start()
        self._update_btn_countdown()

    def _on_proxy_mode_changed(self, _index=0):
        self._proxy_url.setEnabled(self._proxy_mode.currentData() == "custom")
        self._reset_countdown()

    def _download_proxy(self) -> str:
        mode = self._proxy_mode.currentData()
        if mode == "system":
            return "system"
        if mode == "custom":
            return self._proxy_url.text().strip() or "system"
        return "none"

    def _set_inputs(self, enabled: bool):
        self._hub_combo.setEnabled(enabled)
        self._proxy_mode.setEnabled(enabled)
        self._proxy_url.setEnabled(enabled and self._proxy_mode.currentData() == "custom")
        self._download_btn.setEnabled(enabled)

    def _tick_countdown(self):
        self._countdown -= 1
        if self._countdown <= 0:
            self._auto_timer.stop()
            self._start_download()
        else:
            self._update_btn_countdown()

    def _start_download(self):
        if self._capturing:
            return
        self._auto_timer.stop()
        self._download_btn.setText(t("btn_start_download"))
        self._set_inputs(False)
        self._status.setText(t("status_downloading"))
        self._progress.show()
        self.resize(680, min(self.sizeHint().height(), available_screen_height(self)))
        self._proxy = self._download_proxy()
        hub = self._hub_combo.currentData() or "ms"
        self._error = None
        self._begin_capture(stderr=True)
        self._log_handler.thread_id = -1
        self._download_thread = threading.Thread(
            target=self._download_worker, args=(hub, self._proxy), daemon=True
        )
        self._download_thread.start()
        self._track_size(self._download_thread, _MODEL_SIZE_BYTES["silero-vad"] + sherpa_profile("sensevoice-int8")["estimated_bytes"])
        self._watch_thread()

    def _download_worker(self, hub, proxy):
        self._bind_log_thread()
        try:
            download_silero(proxy=proxy)
            download_asr("sherpa", model_size="sensevoice-int8", hub=hub, proxy=proxy, cancel=self._cancel)
        except DownloadCancelled:
            log.info("Download cancelled")
        except Exception as e:
            self._error = str(e)
            log.error(f"Download failed: {e}", exc_info=True)

    def _check_done(self):
        if self._closing or self._download_thread.is_alive():
            return
        self._poll_timer.stop()
        if self._error:
            self._mark_failed(t("download_failed").format(error=self._error))
            self._download_btn.setText(t("btn_retry"))
            self._set_inputs(True)
            return
        self._mark_ok(t("download_complete"))
        hub = self._hub_combo.currentData() or "ms"
        from control_panel import _save_settings

        _save_settings(
            {
                "hub": hub,
                "download_proxy": self._proxy,
                "asr_engine": "sherpa",
                "sherpa_model": "sensevoice-int8",
                "asr_device": "cpu",
                "funasr_model": "sensevoice-small",
                "vad_mode": "silero",
                "vad_threshold": 0.3,
                "energy_threshold": 0.02,
                "min_speech_duration": 1.0,
                "max_speech_duration": 8.0,
                "max_speech_mode": "auto",
                "silence_mode": "auto",
                "silence_duration": 0.8,
                "asr_language": "auto",
                "target_language": "zh",
            }
        )
        self._schedule_accept()


class ModelDownloadDialog(_LiveLogDialog):
    def __init__(self, missing_models, hub="ms", proxy="system", parent=None):
        super().__init__(t("window_download"), parent)
        names = ", ".join(m["name"] for m in missing_models)
        self._root.addWidget(self._build_progress(t("downloading_models").format(names=names)))
        self._progress.show()
        self._cancel_btn = PushButton(t("btn_cancel"))
        self._cancel_btn.clicked.connect(self.reject)
        self.add_buttons(self._cancel_btn)
        self.resize(680, self.sizeHint().height())

        self._missing = missing_models
        self._hub = hub
        self._proxy = proxy
        self._error = None
        self._kick = QTimer(self)
        self._kick.setSingleShot(True)
        self._kick.timeout.connect(self._start_download)
        self._kick.start(100)

    def _start_download(self):
        if self._closing or self._capturing:
            return
        self._begin_capture(stderr=True)
        self._log_handler.thread_id = -1
        self._download_thread = threading.Thread(target=self._download_worker, daemon=True)
        self._download_thread.start()
        self._track_size(self._download_thread, sum(m.get("estimated_bytes") or 0 for m in self._missing))
        self._watch_thread()

    def _download_worker(self):
        self._bind_log_thread()
        try:
            for m in self._missing:
                if m["type"] == "silero-vad":
                    download_silero(proxy=self._proxy)
                elif m["type"] in (
                    "sensevoice",
                    "funasr-nano",
                    "funasr-mlt-nano",
                    "anime-whisper",
                ):
                    download_asr(m["type"], hub=self._hub, proxy=self._proxy, cancel=self._cancel)
                elif m["type"].startswith("sherpa:"):
                    model_key = m["type"].split(":", 1)[1]
                    download_asr(
                        "sherpa",
                        model_size=model_key,
                        hub=self._hub,
                        proxy=self._proxy,
                        cancel=self._cancel,
                    )
                elif m["type"].startswith("funasr:"):
                    model_key = m["type"].split(":", 1)[1]
                    download_asr(
                        "funasr",
                        model_size=model_key,
                        hub=self._hub,
                        proxy=self._proxy,
                        cancel=self._cancel,
                    )
                elif m["type"].startswith("whisper-"):
                    size = m["type"].replace("whisper-", "")
                    download_asr(
                        "whisper", model_size=size, hub=self._hub, proxy=self._proxy, cancel=self._cancel
                    )
        except DownloadCancelled:
            log.info("Download cancelled")
        except Exception as e:
            self._error = str(e)
            log.error(f"Download failed: {e}", exc_info=True)

    def _check_done(self):
        if self._closing or self._download_thread.is_alive():
            return
        self._poll_timer.stop()
        if self._error:
            self._mark_failed(t("download_failed").format(error=self._error))
            return
        self._mark_ok(t("download_complete"))
        self._schedule_accept()


class ModelEditDialog(FluentDialog):
    def __init__(self, parent=None, model_data=None):
        super().__init__(parent, t("dialog_edit_model") if model_data else t("dialog_add_model"))
        self.setMinimumWidth(600)
        self._is_local = bool((model_data or {}).get("local"))

        root = self.body
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(0, 0, 8, 0)
        lay.setSpacing(4)

        self._name = _line()
        self._api_base = _line()
        self._api_key = PasswordLineEdit()
        self._api_key.setMinimumWidth(240)
        self._api_key.setMaximumWidth(320)
        self._model = _line()
        self._proxy_mode = combo(
            [
                ("none", t("proxy_none")),
                ("system", t("proxy_system")),
                ("custom", t("proxy_custom")),
            ],
            "none",
            180,
        )
        self._proxy_url = _line("http://127.0.0.1:7890")
        self._proxy_url.setEnabled(False)
        self._proxy_mode.currentIndexChanged.connect(self._on_proxy_mode_changed)

        lay.addWidget(_section(t("sec_connection"), first=True))
        lay.addWidget(Row(t("row_name"), None, self._name))
        lay.addWidget(Row(t("row_api_base"), None, self._api_base))
        lay.addWidget(Row(t("row_api_key"), None, self._api_key))
        lay.addWidget(Row(t("row_model"), None, self._model))
        lay.addWidget(Row(t("row_proxy"), None, self._proxy_mode))
        lay.addWidget(Row(t("row_proxy_url"), None, self._proxy_url))

        self._streaming = switch()
        self._streaming.setChecked(True)
        self._streaming.setToolTip(t("streaming_hint"))
        self._json_response = switch()
        self._json_response.setToolTip(t("json_response_hint"))
        self._thinking_style = combo([(key, t(f"thinking_style_{key}")) for key in THINKING_STYLES], "auto", 220)
        self._thinking_style.setMaximumWidth(300)
        self._thinking_style.setToolTip(t("thinking_style_hint"))
        self._no_system_role = switch()
        self._no_system_role.setToolTip(t("no_system_role_hint"))
        self._context_turns = SpinBox()
        self._context_turns.setRange(0, 20)
        self._context_turns.setValue(0)
        self._context_turns.setToolTip(t("context_turns_hint"))
        self._context_turns.setMinimumWidth(120)

        lay.addWidget(_section(t("sec_behaviour")))
        lay.addWidget(Row(t("row_streaming"), None, self._streaming))
        lay.addWidget(Row(t("row_json_response"), None, self._json_response))
        lay.addWidget(Row(t("row_thinking"), None, self._thinking_style))
        lay.addWidget(Row(t("row_no_system_role"), None, self._no_system_role))
        lay.addWidget(Row(t("row_context_turns"), None, self._context_turns))

        self._input_price = _price_box()
        self._output_price = _price_box()
        lay.addWidget(_section(t("sec_pricing")))
        lay.addWidget(Row(t("row_input_price"), None, self._input_price))
        lay.addWidget(Row(t("row_output_price"), None, self._output_price))

        self._fold = _Fold(t("label_advanced_params"))
        self._fold.toggled.connect(self._on_fold)
        self._adv_temperature = self._dspin(0.0, 2.0, 0.1, 0.3)
        self._adv_top_p = self._dspin(0.0, 1.0, 0.05, 1.0)
        self._adv_max_tokens = SpinBox()
        self._adv_max_tokens.setRange(1, 32768)
        self._adv_max_tokens.setValue(256)
        self._adv_freq_penalty = self._dspin(-2.0, 2.0, 0.1, 0.0)
        self._adv_presence_penalty = self._dspin(-2.0, 2.0, 0.1, 0.0)
        self._adv_seed = SpinBox()
        self._adv_seed.setRange(0, 2_000_000_000)
        self._adv_rows = {
            "temperature": self._make_override_row(self._adv_temperature),
            "top_p": self._make_override_row(self._adv_top_p),
            "max_tokens": self._make_override_row(self._adv_max_tokens),
            "frequency_penalty": self._make_override_row(self._adv_freq_penalty),
            "presence_penalty": self._make_override_row(self._adv_presence_penalty),
            "seed": self._make_override_row(self._adv_seed),
        }
        for key, (_cb, box, _widget) in self._adv_rows.items():
            self._fold.body_lay.addWidget(Row(t(f"label_{key}"), None, box))

        self._adv_extra_body = PlainTextEdit()
        self._adv_extra_body.setPlaceholderText('{"thinking": {"type": "disabled"}}')
        self._adv_extra_body.setToolTip(t("extra_body_hint"))
        self._adv_extra_body.setFixedHeight(88)
        self._adv_extra_body.setMinimumWidth(260)
        self._adv_extra_body.textChanged.connect(self._on_extra_changed)
        self._extra_error = CaptionLabel("")
        self._extra_error.setTextColor(_ERROR_LIGHT, _ERROR_DARK)
        self._extra_error.setWordWrap(True)
        self._extra_error.hide()
        extra_col = QWidget()
        extra_lay = QVBoxLayout(extra_col)
        extra_lay.setContentsMargins(0, 0, 0, 0)
        extra_lay.setSpacing(2)
        extra_lay.addWidget(self._adv_extra_body)
        extra_lay.addWidget(self._extra_error)
        self._fold.body_lay.addWidget(Row(t("label_extra_body"), None, extra_col))

        self._adv_local_args = None
        self._local_args_error = None
        if self._is_local:
            self._adv_local_args = _line("-ngl 10 -c 4096 --threads 8")
            self._adv_local_args.setMinimumWidth(260)
            self._adv_local_args.setToolTip(t("local_args_hint"))
            self._adv_local_args.textChanged.connect(self._on_local_args_changed)
            self._local_args_error = CaptionLabel("")
            self._local_args_error.setTextColor(_ERROR_LIGHT, _ERROR_DARK)
            self._local_args_error.setWordWrap(True)
            self._local_args_error.hide()
            args_col = QWidget()
            args_lay = QVBoxLayout(args_col)
            args_lay.setContentsMargins(0, 0, 0, 0)
            args_lay.setSpacing(2)
            args_lay.addWidget(self._adv_local_args)
            args_lay.addWidget(self._local_args_error)
            self._fold.body_lay.addWidget(Row(t("label_local_args"), None, args_col))

        lay.addWidget(self._fold)
        lay.addStretch(1)
        root.addWidget(make_scroll_area(content), 1)

        self._cancel_btn = PushButton(t("btn_cancel"))
        self._cancel_btn.clicked.connect(self.reject)
        self._save_btn = PrimaryPushButton(t("btn_save"))
        self._save_btn.setDefault(True)
        self._save_btn.clicked.connect(self._on_accept)
        self.add_buttons(self._cancel_btn, self._save_btn)

        if model_data:
            self._load(model_data)
        self._on_proxy_mode_changed()
        self._fit()

    def _dspin(self, lo, hi, step, value) -> DoubleSpinBox:
        box = DoubleSpinBox()
        box.setRange(lo, hi)
        box.setDecimals(2)
        box.setSingleStep(step)
        box.setValue(value)
        box.setMinimumWidth(120)
        return box

    def _make_override_row(self, widget):
        cb = CheckBox(t("override_enable"))
        cb.setToolTip(t("override_hint"))
        widget.setEnabled(False)
        cb.toggled.connect(widget.setEnabled)
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(8)
        h.addWidget(cb)
        h.addWidget(widget)
        return cb, row, widget

    def _fit(self):
        hint = self.sizeHint()
        self.resize(640, min(max(hint.height(), 480), available_screen_height(self)))

    def _on_fold(self, open_):
        self._fit()
        if open_:
            QTimer.singleShot(0, lambda: self._reveal(self._fold.body))

    def _reveal(self, widget):
        area = self.findChild(_ContentSizedScrollArea)
        if area is None:
            return
        bar = area.verticalScrollBar()

        def go(*_args):
            area.ensureWidgetVisible(widget, 16, 72)

        go()
        bar.rangeChanged.connect(go)

        def stop():
            try:
                bar.rangeChanged.disconnect(go)
            except (RuntimeError, TypeError):
                pass

        QTimer.singleShot(100, stop)

    def _on_proxy_mode_changed(self, _index=0):
        self._proxy_url.setEnabled(self._proxy_mode.currentData() == "custom")

    def _load(self, model_data: dict):
        self._name.setText(model_data.get("name", ""))
        self._api_base.setText(model_data.get("api_base", ""))
        self._api_key.setText(model_data.get("api_key", ""))
        self._model.setText(model_data.get("model", ""))
        proxy = model_data.get("proxy", "none")
        if proxy == "system":
            mode = "system"
        elif proxy not in ("none", "system") and proxy:
            mode = "custom"
            self._proxy_url.setText(proxy)
        else:
            mode = "none"
        index = self._proxy_mode.findData(mode)
        if index >= 0:
            self._proxy_mode.setCurrentIndex(index)
        self._no_system_role.setChecked(bool(model_data.get("no_system_role", False)))
        style = model_data.get("thinking_style")
        if style is None:
            # Legacy no_think bool: false means do not send a disable param.
            style = "auto" if model_data.get("no_think", True) else "off"
        style_idx = self._thinking_style.findData(style)
        if style_idx >= 0:
            self._thinking_style.setCurrentIndex(style_idx)
        self._streaming.setChecked(bool(model_data.get("streaming", True)))
        self._json_response.setChecked(bool(model_data.get("json_response", False)))
        self._context_turns.setValue(int(model_data.get("context_turns", 0)))
        self._input_price.setValue(float(model_data.get("input_price", 0) or 0))
        self._output_price.setValue(float(model_data.get("output_price", 0) or 0))

        overrides = model_data.get("overrides") or {}
        for key, (cb, _row, widget) in self._adv_rows.items():
            if key in overrides and overrides[key] is not None:
                cb.setChecked(True)
                if isinstance(widget, QDoubleSpinBox):
                    widget.setValue(float(overrides[key]))
                else:
                    widget.setValue(int(overrides[key]))
        extra_body = model_data.get("extra_body")
        if extra_body:
            try:
                self._adv_extra_body.setPlainText(
                    json.dumps(extra_body, ensure_ascii=False, indent=2)
                )
            except (TypeError, ValueError):
                pass
        if self._adv_local_args is not None:
            local_args = model_data.get("local_args", "")
            if isinstance(local_args, str):
                self._adv_local_args.setText(local_args)

    def _parse_extra_body(self):
        text = self._adv_extra_body.toPlainText().strip()
        if not text:
            return True, None
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return False, t("extra_body_invalid")
        if not isinstance(data, dict):
            return False, t("extra_body_invalid")
        return True, data

    def _parse_local_args(self):
        if self._adv_local_args is None:
            return True, ""
        text = self._adv_local_args.text().strip()
        if not text:
            return True, ""
        try:
            parse_extra_args(text)
        except InvalidArgsError as exc:
            if exc.managed_flag:
                return False, t("local_args_managed").format(flag=exc.managed_flag)
            return False, t("local_args_invalid")
        return True, text

    def _show_extra_error(self, text: str):
        self._extra_error.setText(text)
        self._extra_error.setVisible(bool(text))

    def _show_local_args_error(self, text: str):
        if self._local_args_error is None:
            return
        self._local_args_error.setText(text)
        self._local_args_error.setVisible(bool(text))

    def _on_extra_changed(self):
        if not self._extra_error.isVisible():
            return
        ok, _msg = self._parse_extra_body()
        if ok:
            self._show_extra_error("")

    def _on_local_args_changed(self):
        if self._local_args_error is None or not self._local_args_error.isVisible():
            return
        ok, _msg = self._parse_local_args()
        if ok:
            self._show_local_args_error("")

    def _on_accept(self):
        ok, message = self._parse_extra_body()
        if not ok:
            self._show_extra_error(message)
            self._fold.set_open(True)
            self._adv_extra_body.setFocus()
            QTimer.singleShot(0, lambda: self._reveal(self._extra_error))
            return
        self._show_extra_error("")
        args_ok, args_msg = self._parse_local_args()
        if not args_ok:
            self._show_local_args_error(args_msg)
            self._fold.set_open(True)
            self._adv_local_args.setFocus()
            QTimer.singleShot(0, lambda: self._reveal(self._local_args_error))
            return
        self._show_local_args_error("")
        self.accept()

    def get_data(self) -> dict:
        mode = self._proxy_mode.currentData()
        if mode == "system":
            proxy = "system"
        elif mode == "custom":
            proxy = self._proxy_url.text().strip() or "none"
        else:
            proxy = "none"
        result = {
            "name": self._name.text().strip(),
            "api_base": self._api_base.text().strip(),
            "api_key": self._api_key.text().strip(),
            "model": self._model.text().strip(),
            "proxy": proxy,
        }
        if self._no_system_role.isChecked():
            result["no_system_role"] = True
        thinking_style = self._thinking_style.currentData()
        if thinking_style != "auto":
            result["thinking_style"] = thinking_style
        if not self._streaming.isChecked():
            result["streaming"] = False
        if self._json_response.isChecked():
            result["json_response"] = True
        if self._context_turns.value() > 0:
            result["context_turns"] = self._context_turns.value()
        if self._input_price.value() > 0:
            result["input_price"] = round(self._input_price.value(), 2)
        if self._output_price.value() > 0:
            result["output_price"] = round(self._output_price.value(), 2)

        overrides = {}
        for key, (cb, _row, widget) in self._adv_rows.items():
            if cb.isChecked():
                val = widget.value()
                if isinstance(widget, QDoubleSpinBox):
                    val = round(val, 2)
                overrides[key] = val
        if overrides:
            result["overrides"] = overrides

        ok, data = self._parse_extra_body()
        if ok and data:
            result["extra_body"] = data
        args_ok, local_args = self._parse_local_args()
        if args_ok and local_args:
            result["local_args"] = local_args
        return result


class ChangelogDialog(FluentDialog):
    """Version notes in a themed text view; shows ``limit`` versions with a link to the rest."""

    def __init__(self, title, sections, parent=None, subtitle="", limit=4, yes_text="", cancel_text=""):
        super().__init__(parent, "LiveTranslate")
        from qfluentwidgets import SubtitleLabel, TextBrowser

        self._sections = list(sections)
        root = self.body
        root.setSpacing(6)
        root.addWidget(SubtitleLabel(title))
        if subtitle:
            cap = CaptionLabel(subtitle)
            cap.setTextColor(QColor(96, 96, 96), QColor(170, 170, 170))
            root.addWidget(cap)
        self._view = TextBrowser()
        self._view.setOpenLinks(False)
        self._view.anchorClicked.connect(self._on_link)
        self._view.setMinimumSize(560, 360)
        root.addSpacing(6)
        root.addWidget(self._view, 1)
        if cancel_text:
            cancel = PushButton(cancel_text)
            cancel.clicked.connect(self.reject)
            self.add_buttons(cancel)
        self.yes_button = PrimaryPushButton(yes_text or t("btn_close"))
        self.yes_button.clicked.connect(self.accept)
        self.add_buttons(self.yes_button)
        self._render(limit)
        self.resize(640, min(620, available_screen_height(self)))

    def _render(self, limit):
        from qfluentwidgets import isDarkTheme, themeColor

        import changelog

        shown = self._sections[:limit] if limit else self._sections
        more = len(self._sections) - len(shown)
        dim = "#9aa0a6" if isDarkTheme() else "#6b7280"
        self._view.setHtml(
            changelog.to_html(shown, themeColor().name(), dim, more, t("changelog_more").format(count=more))
        )

    def _on_link(self, url):
        import changelog
        from PySide6.QtGui import QDesktopServices

        if url.toString() == changelog.MORE_HREF:
            bar = self._view.verticalScrollBar()
            pos = bar.value()
            self._render(0)
            bar.setValue(pos)
        else:
            QDesktopServices.openUrl(url)


_whats_new = None


def show_whats_new(version):
    import changelog

    latest = changelog.load(get_lang())[:1]
    if not latest:
        return None
    global _whats_new
    dlg = ChangelogDialog(t("whats_new_title").format(version=version), latest, None, "", 1)
    dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    dlg.show()
    _whats_new = dlg
    return dlg


def show_changelog(parent=None, version=""):
    import changelog

    sub = t("changelog_current").format(version=version) if version else ""
    ChangelogDialog(t("btn_changelog"), changelog.load(get_lang()), parent, sub).exec()


class TranslationSetupDialog(FluentDialog):
    """First-run choice: online API, a local model, or later. ``choice`` is "api", "local" or None."""

    def __init__(self, parent=None):
        super().__init__(parent, t("window_setup"))
        from qfluentwidgets import SubtitleLabel

        self.choice = None
        root = self.body
        root.addWidget(SubtitleLabel(t("setup_tl_title")))
        api = PrimaryPushButton(FIF.GLOBE, t("setup_tl_api_btn"))
        local = PushButton(FIF.DOWNLOAD, t("setup_tl_local_btn"))
        for button, key in ((api, "api"), (local, "local")):
            button.clicked.connect(lambda _=False, k=key: self._pick(k))
            root.addWidget(Row(t(f"setup_tl_{key}"), t(f"setup_tl_{key}_desc"), button))
        later = PushButton(t("btn_later"))
        later.clicked.connect(self.reject)
        self.add_buttons(later)
        self.setMinimumWidth(560)

    def _pick(self, key):
        self.choice = key
        self.accept()


DEEPSEEK_PRESET = {
    "name": "DeepSeek",
    "api_base": "https://api.deepseek.com/v1",
    "api_key": "",
    "model": "deepseek-flash",
}
