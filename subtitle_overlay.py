import ctypes
import html
import os
import sys

import psutil
from i18n import t, LANGUAGES
from theme import crisp, fade_limit, migrate_style, overlay_tokens, ui_font
import ui_kit
from PySide6.QtCore import (
    Property, QPoint, QPropertyAnimation, QEasingCurve, QRectF, QSize, Qt, QTimer, QVariantAnimation, Signal, Slot,
)
from PySide6.QtGui import QColor, QCursor, QFont, QPainter, QPainterPath, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

_GWL_EXSTYLE = -20
_WS_EX_TRANSPARENT = 0x20

DEFAULT_STYLE = {
    "preset": "default",
    "scheme": "default",
    "overlay_mode": "dark",
    "bg_color": "#000000",
    "bg_opacity": 240,
    "header_color": "#1a1a2e",
    "header_opacity": 230,
    "border_radius": 8,
    "original_font_family": "Microsoft YaHei UI",
    "translation_font_family": "Microsoft YaHei UI",
    "original_font_size": 11,
    "translation_font_size": 14,
    "original_color": "#cccccc",
    "translation_color": "#ffffff",
    "timestamp_color": "#888899",
    "window_opacity": 95,
}

OPTIONS = ("topmost", "click_through", "auto_scroll", "taskbar")
_OPTION_LABELS = {"topmost": "top_most", "click_through": "click_through",
                  "auto_scroll": "auto_scroll", "taskbar": "taskbar"}

_FADE = (0.0, 0.0, 0.22, 0.22, 0.38)
# Older messages fade, but never below these contrast ratios against the background.
_FADE_FLOOR = {"text": 4.5, "dim": 3.0}


def _set_sheet(widget, sheet: str):
    if widget.styleSheet() != sheet:
        widget.setStyleSheet(sheet)


def _blend(fg: str, bg: str, k: float) -> str:
    if k <= 0:
        return fg
    a, b = QColor(fg), QColor(bg)
    r = round(a.red() + (b.red() - a.red()) * k)
    g = round(a.green() + (b.green() - a.green()) * k)
    bl = round(a.blue() + (b.blue() - a.blue()) * k)
    return QColor(r, g, bl).name()


def _rgba(tk, key, alpha):
    c = QColor(tk[key])
    c.setAlpha(alpha)
    return c


_menu, _action, _submenu = ui_kit.menu, ui_kit.menu_action, ui_kit.submenu


def _icon(name: str, color: str):
    from qfluentwidgets import FluentIcon
    return getattr(FluentIcon, name).icon(color=QColor(color))


class _IconButton(QToolButton):
    def __init__(self, icon_name: str, tip: str, parent=None):
        super().__init__(parent)
        self._icon_name = icon_name
        self._tk = None
        self._active = False
        self.setToolTip(tip)
        self.setFixedSize(26, 26)
        self.setIconSize(QSize(14, 14))
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setAutoRaise(True)

    def set_icon_name(self, name: str):
        self._icon_name = name
        self._refresh()

    def set_active(self, active: bool):
        self._active = active
        self._refresh()

    def apply_tokens(self, tk):
        self._tk = tk
        self._refresh()

    def _refresh(self):
        tk = self._tk
        if tk is None:
            return
        color = tk["accent"] if self._active else tk["chrome"]
        self.setIcon(_icon(self._icon_name, color))
        fg = tk["fg_rgb"]
        self.setStyleSheet(
            f"QToolButton {{ background: transparent; border: none; border-radius: 5px; }}"
            f"QToolButton:hover {{ background: rgba({fg},26); }}"
            f"QToolButton:pressed {{ background: rgba({fg},16); }}"
        )


class _Chip(QLabel):
    clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCursor(QCursor(Qt.CursorShape.PointingHandCursor))
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setFont(ui_font(9))
        self.setFixedHeight(24)
        self._tk = None
        self._src = "auto"
        self._tgt = "zh"
        self._model = ""

    def set_state(self, src=None, tgt=None, model=None):
        if src is not None:
            self._src = src
        if tgt is not None:
            self._tgt = tgt
        if model is not None:
            self._model = model
        self._render()

    def apply_tokens(self, tk):
        self._tk = tk
        fg = tk["fg_rgb"]
        self.setStyleSheet(
            f"QLabel {{ background: rgba({fg},16); border-radius: 11px; padding: 2px 10px; }}"
            f"QLabel:hover {{ background: rgba({fg},30); }}"
        )
        self._render()

    def _render(self):
        tk = self._tk
        if tk is None:
            return
        src = t("asr_lang_auto") if self._src == "auto" else self._src
        model = html.escape(self._model, quote=False)
        self.setText(
            f'<span style="color:{tk["text"]};">{html.escape(src, quote=False)} -&gt; {html.escape(self._tgt, quote=False)}</span>'
            + (f'&nbsp;&nbsp;<span style="color:{tk["meta"]};">{model}</span>' if model else "")
        )

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()


class _Level(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(46, 10)
        self._rms = 0.0
        self._vad = 0.0
        self._tk = None

    def set_values(self, rms, vad):
        rms = max(0.0, min(1.0, rms))
        if abs(rms - self._rms) > 0.01 or (vad > 0.5) != (self._vad > 0.5):
            self._rms, self._vad = rms, vad
            self.update()

    def apply_tokens(self, tk):
        self._tk = tk
        self.update()

    def paintEvent(self, e):
        tk = self._tk
        if tk is None:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        speaking = self._vad > 0.5
        p.setBrush(QColor(tk["ok"]) if speaking else _rgba(tk, "meta", 140))
        p.drawEllipse(QRectF(0, 2, 6, 6))
        track = QRectF(10, 4, 36, 2)
        p.setBrush(_rgba(tk, "meta", 70))
        p.drawRoundedRect(track, 1, 1)
        if self._rms > 0:
            fill = QRectF(track.x(), track.y(), track.width() * self._rms, track.height())
            p.setBrush(QColor(tk["ok"] if speaking else tk["dim"]))
            p.drawRoundedRect(fill, 1, 1)


class MonitorBar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(24)
        h = QHBoxLayout(self)
        h.setContentsMargins(14, 0, 22, 2)
        h.setSpacing(8)
        self._level = _Level()
        self._mic = _Level()
        self._mic.setVisible(False)
        self._mic.setToolTip("MIC")
        h.addWidget(self._level)
        h.addWidget(self._mic)
        self._device = QLabel()
        self._device.setFont(ui_font(8))
        h.addWidget(self._device)
        h.addStretch(1)
        self._stats = QLabel()
        self._stats.setFont(ui_font(8))
        self._stats.setTextFormat(Qt.TextFormat.RichText)
        h.addWidget(self._stats)

        self._proc = psutil.Process(os.getpid())
        self._proc.cpu_percent(interval=None)
        self._cpu = 0
        self._ram_mb = 0.0
        self._gpu_text = "N/A"
        self._asr_device = ""
        self._asr_count = 0
        self._tl_count = 0
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._cost = 0.0
        self._tk = overlay_tokens(DEFAULT_STYLE)

        self._sys_timer = QTimer(self)
        self._sys_timer.timeout.connect(self._update_system)
        self._sys_timer.start(2000)
        self.apply_tokens(self._tk)

    def apply_tokens(self, tk):
        self._tk = tk
        self._level.apply_tokens(tk)
        self._mic.apply_tokens(tk)
        self._refresh_stats()

    def update_audio(self, rms: float, vad: float, mic_rms=None):
        self._level.set_values(rms * 5, vad)
        active = mic_rms is not None
        if self._mic.isVisible() != active:
            self._mic.setVisible(active)
        if active:
            self._mic.set_values(mic_rms * 5, 0.0)

    def update_asr_device(self, device: str):
        self._asr_device = device
        self._refresh_stats()

    def update_pipeline_stats(self, asr_count, tl_count, prompt_tokens, completion_tokens, cost=0.0):
        self._asr_count = asr_count
        self._tl_count = tl_count
        self._prompt_tokens = prompt_tokens
        self._completion_tokens = completion_tokens
        self._cost = cost
        self._refresh_stats()

    def _update_system(self):
        if not self.isVisible():
            return
        try:
            self._cpu = int(self._proc.cpu_percent(interval=None) / (os.cpu_count() or 1))
            self._ram_mb = self._proc.memory_info().rss / 1024 / 1024
        except Exception:
            pass
        torch = sys.modules.get("torch")
        try:
            if torch is not None and torch.cuda.is_available():
                self._gpu_text = f"{torch.cuda.memory_allocated() / 1024 / 1024:.0f} MB"
            else:
                self._gpu_text = "N/A"
        except Exception:
            self._gpu_text = "N/A"
        self._refresh_tooltip()

    def _refresh_tooltip(self):
        self.setToolTip(
            f"CPU {self._cpu}%   RAM {self._ram_mb:.0f} MB   GPU {self._gpu_text}\n"
            f"Tokens {self._prompt_tokens} in / {self._completion_tokens} out"
        )

    def _refresh_stats(self):
        tk = self._tk
        dev = self._asr_device
        dev_color = tk["ok"] if "cuda" in dev.lower() else tk["meta"]
        self._device.setText(dev)
        _set_sheet(self._device, f"color: {dev_color}; background: transparent;")
        total = self._prompt_tokens + self._completion_tokens
        tok = f"{total / 1000:.1f}k" if total >= 1000 else str(total)

        def kv(k, v):
            return f'<span style="color:{tk["meta"]};">{k}</span>&nbsp;<span style="color:{tk["dim"]};">{v}</span>'

        parts = [kv("ASR", self._asr_count), kv("TL", self._tl_count), kv("tok", tok)]
        if self._cost > 0:
            from i18n import get_lang
            symbol = "¥" if get_lang() == "zh" else "$"
            parts.append(f'<span style="color:{tk["cost"]};">{symbol}{self._cost:.4f}</span>')
        self._stats.setText("&nbsp;&nbsp;&nbsp;".join(parts))
        _set_sheet(self._stats, "background: transparent;")
        self._refresh_tooltip()


class _WrapLabel(QLabel):
    """Selectable plain-text label; caches heightForWidth and recolors via palette without relayout."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._hfw = {}
        self._fg = None
        self.setWordWrap(True)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)

    def set_content(self, text: str, color: str):
        if text != self.text():
            self._hfw.clear()
            self.setText(text)
        if color != self._fg:
            self._fg = color
            pal = self.palette()
            pal.setColor(QPalette.ColorRole.WindowText, QColor(color))
            pal.setColor(QPalette.ColorRole.Text, QColor(color))
            self.setPalette(pal)
        self.setVisible(bool(text))

    def color(self) -> str:
        return self._fg

    def setFont(self, font):
        self._hfw.clear()
        super().setFont(font)

    def heightForWidth(self, w):
        h = self._hfw.get(w)
        if h is None:
            if len(self._hfw) > 8:
                self._hfw.clear()
            h = self._hfw[w] = super().heightForWidth(w)
        return h


class _MetaRow(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.setFont(ui_font(8))
        self._text = ""
        self._fg = QColor()
        self._k = 0.0
        self._anim = QPropertyAnimation(self, b"k", self)
        self._anim.setDuration(160)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._set_k(0.0)

    def _get_k(self):
        return self._k

    def _set_k(self, k):
        self._k = k
        self.setFixedHeight(round(self.fontMetrics().height() * k))
        self.setVisible(k > 0.0)
        self.update()

    k = Property(float, _get_k, _set_k)

    def set_content(self, text, fg):
        self._text, self._fg = text, QColor(fg)
        self.update()

    def fade_to(self, visible):
        end = 1.0 if visible else 0.0
        running = self._anim.state() == QPropertyAnimation.State.Running
        if (running and self._anim.endValue() == end) or (not running and self._k == end):
            return
        self._anim.stop()
        self._anim.setStartValue(self._k)
        self._anim.setEndValue(end)
        self._anim.start()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setOpacity(self._k * self._k)
        p.setPen(self._fg)
        p.drawText(self.rect(), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom, self._text)


class ChatMessage(QWidget):
    def __init__(self, msg_id, timestamp, original, source_lang, asr_ms, overlay, parent=None, *, tentative=False):
        super().__init__(parent)
        self._overlay = overlay
        self._original = original
        self._translated = ""
        self._timestamp = timestamp
        self._source_lang = source_lang
        self._asr_ms = asr_ms
        self._translate_ms = None
        self._state = "tentative" if tentative else "pending"
        self._partial = ""
        self._fade = 0.0
        self._intro = 0.0
        self._hover = False
        self._stream_timer = None

        v = QVBoxLayout(self)
        v.setContentsMargins(14, 7, 14, 7)
        v.setSpacing(1)
        self._main = _WrapLabel()
        v.addWidget(self._main)
        self._sub = _WrapLabel()
        v.addWidget(self._sub)
        # Own row so hovering never re-wraps the text.
        self._meta = _MetaRow(self)
        v.addWidget(self._meta)
        self.apply_style()

    @property
    def _style(self):
        return self._overlay._style

    @property
    def _tk(self):
        return self._overlay._tk

    def set_fade(self, k: float):
        if k != self._fade:
            self._fade = k
            self._render()

    def _get_intro(self):
        return self._intro

    def _set_intro(self, k):
        self._intro = k
        self._render()

    intro = Property(float, _get_intro, _set_intro)

    def play_intro(self, duration=240):
        anim = QPropertyAnimation(self, b"intro", self)
        anim.setDuration(duration)
        anim.setStartValue(1.0)
        anim.setEndValue(0.0)
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim.start(QPropertyAnimation.DeletionPolicy.DeleteWhenStopped)

    def apply_style(self):
        s = self._style
        self._main.setFont(crisp(QFont(s["translation_font_family"], s["translation_font_size"])))
        self._sub.setFont(crisp(QFont(s["original_font_family"], s["original_font_size"])))
        self._render()

    def _color(self, key):
        fg, bg = self._tk[key], self._tk["bg"]
        fade = self._fade
        if fade and key in _FADE_FLOOR:
            fade = min(fade, fade_limit(fg, bg, _FADE_FLOOR[key]))
        return _blend(fg, bg, max(fade, self._intro))

    def _render(self):
        tk = self._tk
        orig = self._original
        text = self._partial if self._state == "streaming" else self._translated
        main, main_color = text, self._color("text")
        sub, sub_color = orig, self._color("dim")
        if self._state == "tentative":
            main, sub_color = "", self._color("meta")
        elif self._state == "pending":
            main, main_color = "...", tk["meta"]
        elif self._state == "same":
            main, sub = orig, ""
        elif text.startswith("[") and text.endswith("]"):
            main, main_color = text[1:-1], tk["error"]
        self._main.set_content(main, main_color)
        self._sub.set_content(sub, sub_color)
        self._render_meta()

    def _render_meta(self):
        show = self._hover and not self._overlay._compact
        if show:
            bits = [self._timestamp, self._source_lang, f"ASR {self._asr_ms:.0f}ms"]
            if self._translate_ms:
                bits.append(f"TL {self._translate_ms:.0f}ms")
            self._meta.set_content("  ".join(bits), self._tk["meta"])
        self._meta.fade_to(show)

    def enterEvent(self, e):
        self._hover = True
        self._render_meta()

    def leaveEvent(self, e):
        self._hover = False
        self._render_meta()

    def set_tentative(self, text: str):
        self._original = text
        self._translated = ""
        self._partial = ""
        self._state = "tentative"
        self._render()

    def update_streaming(self, partial_text: str):
        self._partial = partial_text
        self._state = "streaming"
        if self._stream_timer is None:
            self._stream_timer = QTimer(self)
            self._stream_timer.setSingleShot(True)
            self._stream_timer.setInterval(50)
            self._stream_timer.timeout.connect(self._render)
        if not self._stream_timer.isActive():
            self._render()
            self._stream_timer.start()

    def set_translation(self, translated: str, translate_ms: float):
        if self._stream_timer is not None:
            self._stream_timer.stop()
        self._translated = translated or ""
        self._translate_ms = translate_ms
        self._state = "done" if translated else "same"
        self._render()

    def selected_word(self) -> str:
        label = self._main if self._state == "same" else self._sub
        return label.selectedText().strip()

    def _send_to_anki(self):
        self._overlay.anki_requested.emit(
            self.selected_word(), self._original, self._translated, self._timestamp
        )

    def contextMenuEvent(self, event):
        menu = _menu(self)
        clip = QApplication.clipboard()
        _action(menu, t("copy_translation"), lambda: clip.setText(self._translated), "COPY")
        _action(menu, t("copy_original"), lambda: clip.setText(self._original))
        _action(menu, t("copy_all"), lambda: clip.setText(f"{self._original}\n{self._translated}"))
        menu.addSeparator()
        _action(menu, t("anki_add"), self._send_to_anki, "ADD")
        self._overlay._add_export_menu(menu)
        _action(menu, t("clear_list"), self._overlay._on_clear, "BROOM")
        menu.exec(event.globalPos())


def _size_limit(screen):
    area = screen.availableGeometry()
    return QSize(area.width() * 4 // 5, area.height() * 4 // 5)


class _ResizeGrip(QWidget):
    def __init__(self, parent):
        super().__init__(parent)
        self.setFixedSize(14, 14)
        self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        self._start_pos = None

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            window = self.window()
            self._start_pos = e.globalPosition().toPoint()
            self._start_size = window.size()
            screen = QApplication.screenAt(window.pos()) or window.screen()
            self._limit = _size_limit(screen).expandedTo(self._start_size)

    def mouseMoveEvent(self, e):
        if self._start_pos is not None and e.buttons() & Qt.MouseButton.LeftButton:
            delta = e.globalPosition().toPoint() - self._start_pos
            size = self._start_size + QSize(delta.x(), delta.y())
            self.window()._set_overlay_size(size.boundedTo(self._limit))

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self._start_pos = None


class _Header(QWidget):
    drag_finished = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._drag_pos = None

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = e.globalPosition().toPoint() - self.window().frameGeometry().topLeft()

    def mouseMoveEvent(self, e):
        if self._drag_pos is not None and e.buttons() & Qt.MouseButton.LeftButton:
            cursor = e.globalPosition().toPoint()
            if QApplication.screenAt(cursor) is not None:
                self.window().move(cursor - self._drag_pos)

    def mouseReleaseEvent(self, e):
        if self._drag_pos is not None:
            self._drag_pos = None
            self.drag_finished.emit()

    def mouseDoubleClickEvent(self, e):
        w = self.window()
        if hasattr(w, "toggle_mode"):
            w.toggle_mode()


class SubtitleOverlay(QWidget):
    add_message_signal = Signal(int, str, str, str, float)
    update_translation_signal = Signal(int, str, float)
    update_streaming_signal = Signal(int, str)
    update_tentative_signal = Signal(str)
    clear_signal = Signal()
    update_monitor_signal = Signal(float, float, object)
    update_stats_signal = Signal(int, int, int, int, float)
    update_asr_device_signal = Signal(str)

    settings_requested = Signal()
    target_language_changed = Signal(str)
    source_language_changed = Signal(str)
    model_switch_requested = Signal(int)
    start_requested = Signal()
    stop_requested = Signal()
    hide_requested = Signal()
    quit_requested = Signal()
    subtitle_toggled = Signal()
    mode_changed = Signal(str)
    position_changed = Signal()
    option_toggled = Signal(str, bool)
    cleared = Signal()
    anki_requested = Signal(str, str, str, str)
    notice_signal = Signal(str, str, bool)

    def __init__(self):
        super().__init__()
        self._messages = {}
        self._tentative = None
        self._max_messages = 50
        self._options = {"topmost": True, "click_through": False, "auto_scroll": True, "taskbar": False}
        self._compact = False
        self._running = False
        self._models = []
        self._model_index = 0
        self._src = "auto"
        self._tgt = "zh"
        self._height_before_compact = None
        self._mode_anim = None
        self._style = dict(DEFAULT_STYLE)
        self._tk = overlay_tokens(DEFAULT_STYLE)
        self._pos_save_timer = QTimer(self)
        self._pos_save_timer.setSingleShot(True)
        self._pos_save_timer.setInterval(500)
        self._pos_save_timer.timeout.connect(self.position_changed.emit)
        self._preferred_size = None
        self._correcting_size = False
        self._last_saved_geo = None
        self._setup_ui()

        self.add_message_signal.connect(self._on_add_message)
        self.update_translation_signal.connect(self._on_update_translation)
        self.update_streaming_signal.connect(self._on_update_streaming)
        self.update_tentative_signal.connect(self._on_update_tentative)
        self.clear_signal.connect(self._on_clear)
        self.update_monitor_signal.connect(self._on_update_monitor)
        self.update_stats_signal.connect(self._on_update_stats)
        self.update_asr_device_signal.connect(self._on_update_asr_device)
        self.notice_signal.connect(self._on_notice)

    def _setup_ui(self):
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool
        )
        self.setWindowTitle("LiveTranslate")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)

        geo = QApplication.primaryScreen().availableGeometry()
        width, height = 560, 420
        self.setGeometry(geo.right() - width - 20, geo.bottom() - height - 60, width, height)
        self.setMinimumSize(360, 120)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._header = _Header()
        self._header.setFixedHeight(38)
        self._header.drag_finished.connect(self.position_changed)
        hh = QHBoxLayout(self._header)
        hh.setContentsMargins(12, 0, 8, 0)
        hh.setSpacing(2)
        self._chip = _Chip()
        self._chip.clicked.connect(self._show_chip_menu)
        hh.addWidget(self._chip)
        hh.addStretch(1)

        self._run_btn = _IconButton("PLAY", t("running"))
        self._run_btn.clicked.connect(self._on_start_stop)
        self._sub_btn = _IconButton("FONT", t("subtitle"))
        self._sub_btn.clicked.connect(self.subtitle_toggled.emit)
        self._set_btn = _IconButton("SETTING", t("settings"))
        self._set_btn.clicked.connect(self.settings_requested.emit)
        self._more_btn = _IconButton("MORE", "")
        self._more_btn.clicked.connect(self._show_more_menu)
        self._hide_btn = _IconButton("HIDE", t("hide"))
        self._hide_btn.clicked.connect(self.hide_requested.emit)
        self._buttons = [self._run_btn, self._sub_btn, self._set_btn, self._more_btn, self._hide_btn]
        for b in self._buttons:
            hh.addWidget(b)
        root.addWidget(self._header)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self._msg_container = QWidget()
        self._msg_container.setStyleSheet("background: transparent;")
        self._msg_layout = QVBoxLayout(self._msg_container)
        self._msg_layout.setContentsMargins(0, 4, 0, 4)
        self._msg_layout.setSpacing(0)
        self._msg_layout.addStretch()
        self._empty = QLabel()
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty.setFont(ui_font(9))
        self._msg_layout.addWidget(self._empty)
        self._msg_layout.addStretch()
        self._scroll.setWidget(self._msg_container)
        root.addWidget(self._scroll, 1)

        self._monitor = MonitorBar()
        root.addWidget(self._monitor)

        self._grip = _ResizeGrip(self)

        self._ct_timer = QTimer(self)
        self._ct_timer.timeout.connect(self._check_click_through)
        self._scroll_timer = QTimer(self)
        self._scroll_timer.setSingleShot(True)
        self._scroll_timer.setInterval(16)
        self._scroll_timer.timeout.connect(self._animate_scroll)
        self._scroll_anim = QPropertyAnimation(self._scroll.verticalScrollBar(), b"value", self)
        self._scroll_anim.setDuration(220)
        self._scroll_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._scroll_max = 0
        self._scroll.verticalScrollBar().rangeChanged.connect(self._on_scroll_range)
        self._style = None
        self.apply_style(DEFAULT_STYLE)
        self._update_empty()

    def paintEvent(self, e):
        s, tk = self._style, self._tk
        r = float(s.get("border_radius", 8))
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(rect, r, r)
        bg = QColor(tk["bg"])
        bg.setAlpha(int(s.get("bg_opacity", 240)))
        p.fillPath(path, bg)
        hdr = QColor(tk["header"])
        hdr.setAlpha(int(s.get("header_opacity", 230)))
        p.save()
        p.setClipRect(QRectF(0, 0, self.width(), self._header.height()))
        p.fillPath(path, hdr)
        p.restore()
        edge = QColor(tk["text"])
        edge.setAlpha(28)
        p.setPen(edge)
        p.drawPath(path)
        dot = _rgba(tk, "meta", 120)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(dot)
        x0, y0 = self.width() - 6, self.height() - 6
        for dx, dy in ((0, 0), (-4, 0), (0, -4)):
            p.drawEllipse(QRectF(x0 + dx - 1, y0 + dy - 1, 2, 2))

    def restore_geometry(self, x, y, width, height):
        # Keep a window spanning displays if its header is still reachable.
        screen = None
        limit = QSize()
        for candidate in QApplication.screens():
            limit = limit.expandedTo(_size_limit(candidate))
            bounds = candidate.availableGeometry()
            if (type(x) is int and type(y) is int
                    and bounds.left() <= x + 50 <= bounds.right()
                    and bounds.top() <= y + 20 <= bounds.bottom()):
                screen = candidate

        if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
            width, height = self.width(), self.height()
        if screen is not None and width <= limit.width() and height <= limit.height():
            self._set_overlay_size(QSize(width, height))
            self.move(x, y)
            return

        target = screen or QApplication.primaryScreen()
        area = target.availableGeometry()
        limit = _size_limit(target)
        self._set_overlay_size(QSize(min(width, limit.width()), min(height, limit.height())))
        if screen is None:
            x = area.right() - self.width() - 20
            y = area.bottom() - self.height() - 60
        self.move(
            max(area.left(), min(x, area.right() - self.width() + 1)),
            max(area.top(), min(y, area.bottom() - self.height() + 1)),
        )

    def _set_overlay_size(self, size):
        self._preferred_size = size.expandedTo(self.minimumSize())
        self.resize(self._preferred_size)

    def showEvent(self, event):
        super().showEvent(event)
        if self._preferred_size is None:
            self._preferred_size = self.size()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Windows can rescale both dimensions during and after a mixed-DPI drag.
        if not self._correcting_size and self._preferred_size is not None and self.size() != self._preferred_size:
            self._correcting_size = True
            try:
                self.resize(self._preferred_size)
            finally:
                self._correcting_size = False
        self._grip.move(self.width() - self._grip.width(), self.height() - self._grip.height())
        self._grip.raise_()
        self._schedule_pos_save()

    def moveEvent(self, event):
        super().moveEvent(event)
        self._schedule_pos_save()

    def flush_pending(self):
        if self._pos_save_timer.isActive():
            self._pos_save_timer.stop()
            self.position_changed.emit()

    def _schedule_pos_save(self):
        if not self.isVisible():
            return
        geo = (self.x(), self.y(), self.width(), self.height())
        if geo != self._last_saved_geo:
            self._last_saved_geo = geo
            self._pos_save_timer.start()

    def _update_empty(self):
        has = bool(self._messages) or self._tentative is not None
        self._empty.setVisible(not has)
        if not has:
            self._empty.setText(t("ov_listening") if self._running else t("ov_paused"))
            _set_sheet(self._empty, f"color: {self._tk['meta']}; background: transparent;")

    def _show_chip_menu(self):
        menu = _menu(self, radio=True)
        src_menu = _submenu(menu, t("source_label").rstrip(":： "), "MICROPHONE", radio=True)
        tgt_menu = _submenu(menu, t("target_label").rstrip(":： "), "LANGUAGE", radio=True)
        for m in (src_menu, tgt_menu):
            m.setMaxVisibleItems(14)
        for code, native in LANGUAGES:
            label = t("asr_lang_auto") if code == "auto" else f"{native} ({code})"
            _action(src_menu, label, lambda _=False, c=code: self._pick_source(c), checked=code == self._src)
            if code != "auto":
                _action(tgt_menu, label, lambda _=False, c=code: self._pick_target(c), checked=code == self._tgt)
        if self._models:
            menu.addSeparator()
            for i, m in enumerate(self._models):
                _action(menu, m.get("name", m.get("model", "?")),
                        lambda _=False, idx=i: self._pick_model(idx), checked=i == self._model_index)
        menu.exec(self._chip.mapToGlobal(QPoint(0, self._chip.height() + 4)))

    def _pick_source(self, code):
        self.set_source_language(code)
        self.source_language_changed.emit(code)

    def _pick_target(self, code):
        self.set_target_language(code)
        self.target_language_changed.emit(code)

    def _pick_model(self, idx):
        self._model_index = idx
        self._sync_chip()
        self.model_switch_requested.emit(idx)

    def _add_export_menu(self, menu):
        sub = _submenu(menu, t("export_menu"), "SAVE")
        _action(sub, t("export_translation"), lambda: self.export_messages("translation"))
        _action(sub, t("export_original"), lambda: self.export_messages("original"))
        _action(sub, t("export_all"), lambda: self.export_messages("both"))
        return sub

    def _show_more_menu(self):
        menu = _menu(self, radio=False)
        for name in OPTIONS:
            _action(menu, t(_OPTION_LABELS[name]), lambda v=False, n=name: self.set_option(n, v),
                    checked=self._options[name])
        _action(menu, t("mode_compact"),
                lambda v=False: self.set_mode("compact" if v else "full", emit=True), checked=self._compact)
        menu.addSeparator()
        _action(menu, t("clear"), self._on_clear, "BROOM")
        self._add_export_menu(menu)
        menu.addSeparator()
        _action(menu, t("quit"), self.quit_requested.emit, "POWER_BUTTON")
        menu.view.setMinimumWidth(menu.view.width() + 48)
        menu.adjustSize()
        menu.exec(self._more_btn.mapToGlobal(QPoint(0, self._more_btn.height() + 4)))

    def option(self, name: str) -> bool:
        return self._options[name]

    def set_option(self, name: str, value: bool):
        value = bool(value)
        if self._options.get(name) == value:
            return
        self._options[name] = value
        if name == "topmost":
            self._set_window_flag(Qt.WindowType.WindowStaysOnTopHint, value)
        elif name == "taskbar":
            self._set_window_flag(Qt.WindowType.Tool, not value)
        elif name == "click_through":
            self._set_click_through(value)
        elif name == "auto_scroll" and value:
            self._scroll_to_bottom()
        self.option_toggled.emit(name, value)

    def _set_window_flag(self, flag, on):
        visible = self.isVisible()
        self.setWindowFlag(flag, on)
        if visible:
            self.show()

    def _set_click_through(self, enabled: bool):
        if enabled:
            self._ct_timer.start(50)
            return
        self._ct_timer.stop()
        hwnd = int(self.winId())
        style = ctypes.windll.user32.GetWindowLongW(hwnd, _GWL_EXSTYLE)
        if style & _WS_EX_TRANSPARENT:
            ctypes.windll.user32.SetWindowLongW(hwnd, _GWL_EXSTYLE, style & ~_WS_EX_TRANSPARENT)

    def _check_click_through(self):
        local = self.mapFromGlobal(QCursor.pos())
        hwnd = int(self.winId())
        style = ctypes.windll.user32.GetWindowLongW(hwnd, _GWL_EXSTYLE)
        in_header = 0 <= local.x() <= self.width() and 0 <= local.y() < self._header.height()
        want = style & ~_WS_EX_TRANSPARENT if in_header else style | _WS_EX_TRANSPARENT
        if want != style:
            ctypes.windll.user32.SetWindowLongW(hwnd, _GWL_EXSTYLE, want)

    def _on_start_stop(self):
        if self._running:
            self.stop_requested.emit()
        else:
            self.start_requested.emit()

    def set_running(self, running: bool):
        self._running = running
        self._run_btn.set_icon_name("PAUSE" if running else "PLAY")
        self._run_btn.setToolTip(t("paused") if running else t("running"))
        self._update_empty()

    def set_subtitle_checked(self, checked: bool):
        self._sub_btn.set_active(checked)

    def toggle_mode(self):
        self.set_mode("full" if self._compact else "compact", emit=True)

    def set_mode(self, mode: str, emit: bool = False):
        compact = mode == "compact"
        if compact == self._compact:
            return
        self._compact = compact
        self._monitor.setVisible(not compact)
        self._header.setFixedHeight(32 if compact else 38)
        for msg in self._messages.values():
            msg._render_meta()
        self.update()
        if emit:
            self.mode_changed.emit(mode)
            self._animate_mode(compact)

    def _animate_mode(self, compact):
        if self._mode_anim and self._mode_anim.state() != QPropertyAnimation.State.Stopped:
            self._mode_anim.stop()
        if compact:
            self._height_before_compact = self.height()
            target_h = max(self.minimumHeight(), 160)
        else:
            target_h = self._height_before_compact or 420
        actual_h = self.frameGeometry().height()
        if abs(actual_h - target_h) < 10:
            self._set_overlay_size(QSize(self.width(), target_h))
            return
        anim = QVariantAnimation()
        anim.valueChanged.connect(self._set_overlay_size)
        anim.setDuration(180)
        anim.setStartValue(QSize(self.width(), actual_h))
        anim.setEndValue(QSize(self.width(), target_h))
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim.finished.connect(self._scroll_to_bottom)
        self._mode_anim = anim
        anim.start()

    @Slot(float, float, object)
    def _on_update_monitor(self, rms, vad_conf, mic_rms):
        self._monitor.update_audio(rms, vad_conf, mic_rms)

    @Slot(int, int, int, int, float)
    def _on_update_stats(self, asr_count, tl_count, prompt_tokens, completion_tokens, cost):
        self._monitor.update_pipeline_stats(asr_count, tl_count, prompt_tokens, completion_tokens, cost)

    @Slot(str)
    def _on_update_asr_device(self, device):
        self._monitor.update_asr_device(device)

    @Slot(int, str, str, str, float)
    def _on_add_message(self, msg_id, timestamp, original, source_lang, asr_ms):
        msg = ChatMessage(msg_id, timestamp, original, source_lang, asr_ms, self)
        self._messages[msg_id] = msg
        if self._tentative is not None:
            insert_at = self._msg_layout.indexOf(self._tentative)
        else:
            insert_at = self._msg_layout.count() - 2
            if self.isVisible():
                msg.play_intro()
        self._msg_layout.insertWidget(insert_at, msg)
        while len(self._messages) > self._max_messages:
            old = self._messages.pop(min(self._messages))
            self._msg_layout.removeWidget(old)
            old.deleteLater()
        self._refresh_fade()
        self._update_empty()
        self._schedule_scroll()

    def _refresh_fade(self):
        ids = sorted(self._messages, reverse=True)
        for rank, mid in enumerate(ids):
            self._messages[mid].set_fade(_FADE[min(rank, len(_FADE) - 1)])

    @Slot(int, str, float)
    def _on_update_translation(self, msg_id, translated, translate_ms):
        msg = self._messages.get(msg_id)
        if msg:
            msg.set_translation(translated, translate_ms)
            self._schedule_scroll()

    def _on_update_streaming(self, msg_id, partial_text):
        msg = self._messages.get(msg_id)
        if msg:
            msg.update_streaming(partial_text)
            self._schedule_scroll()

    def _remove_tentative(self):
        msg = self._tentative
        self._tentative = None
        if msg is None:
            return
        self._msg_layout.removeWidget(msg)
        msg.deleteLater()
        self._update_empty()

    @Slot(str)
    def _on_update_tentative(self, text: str):
        text = (text or "").strip()
        if not text:
            self._remove_tentative()
            return
        if self._tentative is None:
            msg = ChatMessage(-1, "", text, "", 0.0, self, tentative=True)
            self._tentative = msg
            self._msg_layout.insertWidget(self._msg_layout.indexOf(self._empty), msg)
            if self.isVisible():
                msg.play_intro()
        else:
            self._tentative.set_tentative(text)
        self._update_empty()
        self._schedule_scroll()

    @Slot()
    def _on_clear(self):
        for msg in self._messages.values():
            self._msg_layout.removeWidget(msg)
            msg.deleteLater()
        self._messages.clear()
        self._remove_tentative()
        self._update_empty()
        self.cleared.emit()

    def _schedule_scroll(self):
        if self._options["auto_scroll"] and not self._scroll_timer.isActive():
            self._scroll_timer.start()

    def _on_scroll_range(self, _min, maximum):
        # Content can grow after a scroll was scheduled (throttled streaming, hover meta); stay pinned to the bottom.
        sb = self._scroll.verticalScrollBar()
        pinned = sb.value() >= self._scroll_max - 2 or self._scroll_anim.state() != QPropertyAnimation.State.Stopped
        self._scroll_max = maximum
        if pinned and maximum > sb.value():
            self._schedule_scroll()

    def _animate_scroll(self):
        if not self._options["auto_scroll"]:
            return
        sb = self._scroll.verticalScrollBar()
        target = sb.maximum()
        anim = self._scroll_anim
        if anim.state() != QPropertyAnimation.State.Stopped:
            if anim.endValue() == target:
                return
            anim.stop()
        if sb.value() == target:
            return
        if not self.isVisible():
            sb.setValue(target)
            return
        start = max(sb.value(), target - self._scroll.viewport().height())
        anim.setStartValue(start)
        anim.setEndValue(target)
        anim.start()

    def _scroll_to_bottom(self):
        if not self._options["auto_scroll"]:
            return
        self._scroll_anim.stop()
        sb = self._scroll.verticalScrollBar()
        sb.setValue(sb.maximum())

    def apply_style(self, style: dict):
        style = style or {}
        s = {**DEFAULT_STYLE, **migrate_style(style)}
        if "font_family" in s and "original_font_family" not in style:
            s["original_font_family"] = s["font_family"]
            s["translation_font_family"] = s["font_family"]
        if s == self._style:
            return
        tk = overlay_tokens(s)
        self._style, self._tk = s, tk
        self.setWindowOpacity(s["window_opacity"] / 100.0)
        fg = tk["fg_rgb"]
        self._scroll.setStyleSheet(
            "QScrollArea { border: none; background: transparent; }"
            "QScrollBar:vertical { width: 6px; background: transparent; margin: 2px; }"
            f"QScrollBar::handle:vertical {{ background: rgba({fg},60); border-radius: 3px; min-height: 24px; }}"
            f"QScrollBar::handle:vertical:hover {{ background: rgba({fg},110); }}"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }"
            "QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }"
        )
        for b in self._buttons:
            b.apply_tokens(tk)
        self._chip.apply_tokens(tk)
        self._monitor.apply_tokens(tk)
        for msg in self._messages.values():
            msg.apply_style()
        if self._tentative is not None:
            self._tentative.apply_style()
        self._update_empty()
        self.update()

    def _sync_chip(self):
        model = ""
        if 0 <= self._model_index < len(self._models):
            m = self._models[self._model_index]
            model = m.get("name", m.get("model", ""))
        self._chip.set_state(self._src, self._tgt, model)

    def export_messages(self, mode: str, parent=None):
        if not self._messages:
            ui_kit.message(parent or self, "LiveTranslate", t("export_empty"), t("btn_ok"))
            return
        from datetime import datetime
        suffix = {"original": "original", "translation": "translation", "both": "all"}.get(mode, "all")
        default_name = f"livetrans_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{suffix}.txt"
        path, _ = QFileDialog.getSaveFileName(parent or self, t("export_dialog_title"), default_name, t("export_filter"))
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.export_text(mode))
        except OSError as e:
            ui_kit.message(parent or self, "LiveTranslate", t("export_failed").format(error=str(e)), t("btn_ok"))

    def export_text(self, mode: str) -> str:
        lines = []
        for msg_id in sorted(self._messages):
            msg = self._messages[msg_id]
            ts, orig, trans = msg._timestamp, msg._original or "", msg._translated or ""
            if mode == "original":
                lines.append(f"[{ts}] {orig}")
            elif mode == "translation":
                if trans:
                    lines.append(f"[{ts}] {trans}")
            else:
                lines.append(f"[{ts}] {orig}")
                if trans:
                    lines.append(f"  -> {trans}")
                lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def add_message(self, msg_id, timestamp, original, source_lang, asr_ms):
        self.add_message_signal.emit(msg_id, timestamp, original, source_lang, asr_ms)

    def update_translation(self, msg_id, translated, translate_ms):
        self.update_translation_signal.emit(msg_id, translated, translate_ms)

    def update_streaming(self, msg_id, partial_text):
        self.update_streaming_signal.emit(msg_id, partial_text)

    def update_tentative(self, text: str):
        self.update_tentative_signal.emit(text or "")

    def update_monitor(self, rms, vad_conf, mic_rms=None):
        self.update_monitor_signal.emit(rms, vad_conf, mic_rms)

    def update_stats(self, asr_count, tl_count, prompt_tokens, completion_tokens, cost=0.0):
        self.update_stats_signal.emit(asr_count, tl_count, prompt_tokens, completion_tokens, cost)

    def update_asr_device(self, device: str):
        self.update_asr_device_signal.emit(device)

    def set_target_language(self, lang: str):
        self._tgt = lang
        self._sync_chip()

    def set_source_language(self, lang: str):
        self._src = lang
        self._sync_chip()

    def set_models(self, models: list, active_index: int = 0):
        self._models = list(models or [])
        self._model_index = active_index
        self._sync_chip()

    def notify(self, title: str, content: str = "", ok: bool = True):
        self.notice_signal.emit(title, content, ok)

    @Slot(str, str, bool)
    def _on_notice(self, title, content, ok):
        from qfluentwidgets import InfoBar, InfoBarPosition
        fn = InfoBar.success if ok else InfoBar.error
        fn(title, content, duration=2500 if ok else 5000, position=InfoBarPosition.TOP, parent=self)

    def clear(self):
        self.clear_signal.emit()
