import logging
import re
from html import escape

from PySide6.QtCore import Signal, Slot
from PySide6.QtGui import QFont, QTextCursor
from PySide6.QtWidgets import QApplication, QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import (
    CaptionLabel,
    FluentWidget,
    PushButton,
    SearchLineEdit,
    TextEdit,
    isDarkTheme,
)
from qfluentwidgets.common.config import qconfig

from i18n import t
from ui_kit import combo, switch

_SECRETS = (
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"), "sk-***"),
    (re.compile(r"\b(Bearer\s+)[A-Za-z0-9._~+/=\-]+", re.IGNORECASE), r"\1***"),
    (re.compile(r"\b([A-Za-z][A-Za-z0-9+.\-]*://)[^\s/@]+@"), r"\1***@"),
)


def redact(text: str) -> str:
    for pattern, repl in _SECRETS:
        text = pattern.sub(repl, text)
    return text


class RedactFilter(logging.Filter):
    """Masks API keys, bearer tokens and URL credentials in log output."""

    def filter(self, record):
        try:
            message = record.getMessage()
        except Exception:
            return True
        record.msg = redact(message)
        record.args = None
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = redact(record.exc_text)
        if record.stack_info:
            record.stack_info = redact(record.stack_info)
        return True


def _tone(level: int, text: str) -> str:
    dark = isDarkTheme()
    if "ASR [" in text:
        return "#3dbea8" if dark else "#0b6e64"
    if "Translate:" in text:
        return "#79c0ff" if dark else "#0550ae"
    if "Speech segment" in text:
        return "#e0a070" if dark else "#9a4d12"
    if level >= logging.CRITICAL:
        return "#ff7b72" if dark else "#b42318"
    if level >= logging.ERROR:
        return "#ff7b72" if dark else "#cf222e"
    if level >= logging.WARNING:
        return "#e3b341" if dark else "#9a6700"
    if level >= logging.INFO:
        return "#e6edf3" if dark else "#1f2328"
    return "#8b949e" if dark else "#656d76"


class QLogHandler(logging.Handler):
    def __init__(self, signal):
        super().__init__()
        self._signal = signal

    def emit(self, record):
        self._signal.emit(self.format(record), record.levelno)


class LogView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._entries = []
        self._min_level = logging.INFO
        self._query = ""
        self._follow = True
        self._limit = 2000

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(8)

        bar = QHBoxLayout()
        bar.setSpacing(8)
        self._level = combo(
            [
                (0, t("log_all")),
                (logging.DEBUG, t("log_debug")),
                (logging.INFO, t("log_info")),
                (logging.WARNING, t("log_warning")),
                (logging.ERROR, t("log_error")),
            ],
            logging.INFO,
            120,
        )
        self._level.currentIndexChanged.connect(self._on_level)
        self._search = SearchLineEdit()
        self._search.setPlaceholderText(t("log_search"))
        self._search.setClearButtonEnabled(True)
        self._search.textChanged.connect(self._on_search)
        self._follow_label = CaptionLabel(t("auto_scroll"))
        self._follow_switch = switch()
        self._follow_switch.setChecked(True)
        self._follow_switch.checkedChanged.connect(self._on_follow)
        self._clear_btn = PushButton(t("clear"))
        self._clear_btn.clicked.connect(self.clear)
        self._copy_btn = PushButton(t("btn_copy"))
        self._copy_btn.clicked.connect(self.copy_visible)
        bar.addWidget(self._level)
        bar.addWidget(self._search, 1)
        bar.addWidget(self._follow_label)
        bar.addWidget(self._follow_switch)
        bar.addWidget(self._clear_btn)
        bar.addWidget(self._copy_btn)
        root.addLayout(bar)

        self._edit = TextEdit()
        self._edit.setReadOnly(True)
        self._edit.setUndoRedoEnabled(False)
        self._edit.setAcceptRichText(True)
        font = QFont("Consolas", 9)
        font.setStyleHint(QFont.StyleHint.Monospace)
        self._edit.setFont(font)
        self._edit.document().setDefaultFont(font)
        root.addWidget(self._edit, 1)

        qconfig.themeChanged.connect(self._rebuild)

    def append(self, text, level=logging.INFO):
        lines = [ln for ln in str(text).splitlines() if ln.strip()]
        if not lines:
            return
        level = int(level)
        self._entries.extend((level, ln) for ln in lines)
        if len(self._entries) > self._limit + 500:
            del self._entries[: len(self._entries) - self._limit]
            self._rebuild()
            return
        shown = False
        for ln in lines:
            if self._match(level, ln):
                self._edit.append(self._html(level, ln))
                shown = True
        if shown and self._follow:
            self._edit.moveCursor(QTextCursor.MoveOperation.End)
            bar = self._edit.verticalScrollBar()
            bar.setValue(bar.maximum())

    def clear(self):
        self._entries.clear()
        self._edit.clear()

    def copy_visible(self):
        QApplication.clipboard().setText(self.visible_text())

    def visible_text(self) -> str:
        return self._edit.toPlainText()

    def set_min_level(self, level: int):
        self._min_level = int(level)
        index = self._level.findData(self._min_level)
        if index >= 0:
            self._level.blockSignals(True)
            self._level.setCurrentIndex(index)
            self._level.blockSignals(False)
        self._rebuild()

    def set_query(self, text: str):
        self._search.setText(text)

    def _on_follow(self, follow: bool):
        self._follow = bool(follow)
        if self._follow:
            bar = self._edit.verticalScrollBar()
            bar.setValue(bar.maximum())

    def _on_level(self, _index=0):
        data = self._level.currentData()
        self._min_level = logging.INFO if data is None else int(data)
        self._rebuild()

    def _on_search(self, text: str):
        self._query = text.strip().casefold()
        self._rebuild()

    def _match(self, level: int, line: str) -> bool:
        if level < self._min_level:
            return False
        return not self._query or self._query in line.casefold()

    def _html(self, level: int, line: str) -> str:
        color = _tone(level, line)
        return (
            f'<span style="color:{color}; font-family: Consolas, monospace;">'
            f"{escape(line)}</span>"
        )

    def _rebuild(self, *_args):
        bar = self._edit.verticalScrollBar()
        prev = bar.value()
        self._edit.setUpdatesEnabled(False)
        self._edit.clear()
        for level, line in self._entries:
            if self._match(level, line):
                self._edit.append(self._html(level, line))
        self._edit.setUpdatesEnabled(True)
        if self._follow:
            bar.setValue(bar.maximum())
        else:
            bar.setValue(min(prev, bar.maximum()))


class LogWindow(FluentWidget):
    log_signal = Signal(str, int)

    def __init__(self):
        super().__init__()
        self.setWindowTitle(t("window_log"))
        self.titleBar.setIcon(self.windowIcon())
        self.setMinimumSize(760, 460)
        self.resize(920, 540)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, self.titleBar.height() + 4, 16, 14)
        self._view = LogView()
        layout.addWidget(self._view)
        self.log_signal.connect(self._append_log)

    def get_handler(self):
        handler = QLogHandler(self.log_signal)
        handler.setLevel(logging.DEBUG)
        handler.addFilter(RedactFilter())
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        return handler

    @Slot(str, int)
    def _append_log(self, msg: str, level: int):
        self._view.append(msg, level)
