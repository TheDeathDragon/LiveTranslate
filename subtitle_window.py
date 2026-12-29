import ctypes
import time
from pathlib import Path

from PySide6.QtCore import (
    Qt, QEvent, QPoint, QPointF, QRect, Signal, Slot, Property,
    QPropertyAnimation, QParallelAnimationGroup, QEasingCurve, QTimer, QTextBoundaryFinder,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QPainter,
    QPainterPath,
    QPen,
    QBrush,
    QPixmap,
)
from PySide6.QtWidgets import QApplication, QWidget, QVBoxLayout

from subtitle_layout import LEGACY_LAYOUT as _LEGACY_LAYOUT, SHRINK_MIN as _SHRINK_MIN, layout_options
from theme import _rgb

# WS_EX_TRANSPARENT passes clicks through to the window behind (video player / browser).
_GWL_EXSTYLE = -20
_WS_EX_TRANSPARENT = 0x20


def _resolve_image_path(path: str) -> str:
    if not path:
        return ""
    p = Path(path)
    if p.is_absolute():
        return str(p) if p.exists() else ""
    from paths import bundle_dir

    resolved = bundle_dir() / p
    return str(resolved) if resolved.exists() else ""


DEFAULT_SUBTITLE_WIN_SETTINGS = {
    "enabled": False,
    "sentences": 1,
    "window_width": 1000,
    "line_spacing": 8,
    "bg_color": "#000000",
    "bg_opacity": 76,
    "bg_image": "",
    "border_radius": 8,
    "auto_hide_timeout": 5,
    "auto_hide_animation": "fade",
    "auto_hide_duration": 300,
    "click_through": False,
    "obs_enabled": False,
    "obs_port": 7355,
    "obs_lan": False,
    "obs_css": "",
    "layout_mode": "wrap",
    "max_lines": 2,
    "overflow_keep": "tail",
    "fixed_height": True,
    "grow": "up",
    "lines": [
        {
            "type": "original",
            "enabled": True,
            "font_family": "Microsoft YaHei UI",
            "font_size": 24,
            "color": "#FFFFFF",
            "opacity": 255,
            "outline_enabled": True,
            "outline_color": "#000000",
            "outline_width": 2,
            "align": "center",
            "bg_image": "",
            "entry_animation": "none",
            "exit_animation": "none",
            "animation_duration": 300,
        },
        {
            "type": "translation",
            "lang": "zh",
            "enabled": True,
            "font_family": "Microsoft YaHei UI",
            "font_size": 28,
            "color": "#FFD700",
            "opacity": 255,
            "outline_enabled": True,
            "outline_color": "#000000",
            "outline_width": 2,
            "align": "center",
            "bg_image": "",
            "entry_animation": "none",
            "exit_animation": "none",
            "animation_duration": 300,
        },
    ],
}


def _merge_settings(base, override):
    result = {**base}
    if override and "layout_mode" not in override:
        result.update(_LEGACY_LAYOUT)
    for k, v in (override or {}).items():
        if k == "lines" and isinstance(v, list):
            result["lines"] = v
        else:
            result[k] = v
    return result


_NO_START = frozenset("、。，．,.：；？！!?)]}〕〉》」』】〙〗〟’”»ヽヾーぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ々〻‐゠–〜～・%‰℃")
_NO_END = frozenset("([{〔〈《「『【〘〖〝‘“«￥$£")


def _is_hangul(ch):
    return "\uac00" <= ch <= "\ud7a3" or "\u1100" <= ch <= "\u11ff" or "\u3130" <= ch <= "\u318f"


def _break_points(text: str) -> list:
    """Line-break opportunities (UAX #14 via Qt), with CJK kinsoku and Korean breaking only at spaces."""
    u16 = {}
    off = 0
    for i, ch in enumerate(text):
        u16[off] = i
        off += 2 if ord(ch) > 0xFFFF else 1
    u16[off] = len(text)
    finder = QTextBoundaryFinder(QTextBoundaryFinder.BoundaryType.Line, text)
    points = []
    pos = finder.toNextBoundary()
    while pos != -1:
        i = u16.get(pos)
        if i is not None and 0 < i < len(text):
            a, b = text[i - 1], text[i]
            if not (_is_hangul(a) and _is_hangul(b)) and b not in _NO_START and a not in _NO_END:
                points.append(i)
        pos = finder.toNextBoundary()
    points.append(len(text))
    return points


def wrap_text(text: str, fm: QFontMetrics, width: float) -> list:
    if not text:
        return []
    if width <= 0 or fm.horizontalAdvance(text) <= width:
        return [text]
    points = _break_points(text)
    lines, start, n = [], 0, len(text)
    while start < n:
        rest = text[start:].rstrip()
        if fm.horizontalAdvance(rest) <= width:
            if rest:
                lines.append(rest)
            break
        best = None
        for p in points:
            if p <= start:
                continue
            if fm.horizontalAdvance(text[start:p].rstrip()) <= width:
                best = p
            else:
                break
        if best is None:
            lo, hi = start + 1, n
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if fm.horizontalAdvance(text[start:mid]) <= width:
                    lo = mid
                else:
                    hi = mid - 1
            best = lo
            while best - start > 1 and best < n and text[best] in _NO_START:
                best -= 1
        lines.append(text[start:best].rstrip())
        start = best
        while start < n and text[start] == " ":
            start += 1
    return lines


def balance_lines(text: str, fm: QFontMetrics, width: float) -> list:
    """Re-wrap narrower when the last line is a short orphan, keeping the same line count."""
    lines = wrap_text(text, fm, width)
    if len(lines) < 2:
        return lines
    last = lines[-1]
    if fm.horizontalAdvance(last) > width * 0.2 and len(last.strip()) > 2:
        return lines
    lo, hi = width * 0.5, float(width)
    for _ in range(10):
        mid = (lo + hi) / 2
        if len(wrap_text(text, fm, mid)) > len(lines):
            lo = mid
        else:
            hi = mid
    return wrap_text(text, fm, hi)


def _ellipsize(lines: list, n: int, keep: str, fm: QFontMetrics, width: float) -> list:
    if len(lines) <= n:
        return lines
    if keep == "tail":
        kept = lines[-n:]
        first = kept[0]
        while first and fm.horizontalAdvance("..." + first) > width:
            first = first[1:]
        return ["..." + first.lstrip()] + kept[1:]
    kept = lines[:n]
    last = kept[-1]
    while last and fm.horizontalAdvance(last + "...") > width:
        last = last[:-1]
    return kept[:-1] + [last.rstrip() + "..."]


_SLIDE = {
    "slide_left": ("slide_offset_x", -1),
    "slide_right": ("slide_offset_x", 1),
    "slide_up": ("slide_offset_y", 1),
    "slide_down": ("slide_offset_y", -1),
}
class _SubtitleTextWidget(QWidget):
    """Outlined, word-wrapped subtitle text rendered from a cached pixmap, with entry/exit animations."""

    height_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._text = ""
        self._wrapped_lines = []
        self._font = QFont("Microsoft YaHei UI", 24)
        self._color = QColor(255, 255, 255)
        self._outline_enabled = True
        self._outline_color = QColor(0, 0, 0)
        self._outline_width = 2
        self._align = "center"
        self._bg_pixmap = None
        self._text_cache = None
        self._last_width = 0
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

        self._content_opacity_val = 1.0
        self._slide_offset_x_val = 0.0
        self._slide_offset_y_val = 0.0
        self._entry_animation = "none"
        self._exit_animation = "none"
        self._animation_duration = 300
        self._anim_group = None
        self._anim_kind = None
        self._pending_text = None
        self.line_ids = ()
        self._layout = layout_options(_LEGACY_LAYOUT)
        self._draw_font = self._font
        self._history = []
        self._total_lines = 0
        self._roll_val = 0.0
        self._roll_anim = None
        self._balanced = False
        self._balance_timer = QTimer(self)
        self._balance_timer.setSingleShot(True)
        self._balance_timer.setInterval(800)
        self._balance_timer.timeout.connect(self._balance_now)

    def _get_content_opacity(self):
        return self._content_opacity_val

    def _set_content_opacity(self, val):
        self._content_opacity_val = val
        self.update()

    content_opacity = Property(float, _get_content_opacity, _set_content_opacity)

    def _get_slide_offset_x(self):
        return self._slide_offset_x_val

    def _set_slide_offset_x(self, val):
        self._slide_offset_x_val = val
        self.update()

    slide_offset_x = Property(float, _get_slide_offset_x, _set_slide_offset_x)

    def _get_slide_offset_y(self):
        return self._slide_offset_y_val

    def _set_slide_offset_y(self, val):
        self._slide_offset_y_val = val
        self.update()

    slide_offset_y = Property(float, _get_slide_offset_y, _set_slide_offset_y)

    def _get_roll(self):
        return self._roll_val

    def _set_roll(self, val):
        self._roll_val = val
        self.update()

    roll = Property(float, _get_roll, _set_roll)

    def set_layout(self, opts: dict):
        if opts == self._layout:
            return
        if opts["mode"] != "rollup":
            self._history.clear()
        self._layout = dict(opts)
        self._text_cache = None
        self._update_height()
        self.update()

    def set_config(self, cfg: dict):
        self._font = QFont(cfg.get("font_family", "Microsoft YaHei UI"), cfg.get("font_size", 24))
        c = QColor(cfg.get("color", "#FFFFFF"))
        c.setAlpha(cfg.get("opacity", 255))
        self._color = c
        self._outline_enabled = cfg.get("outline_enabled", True)
        self._outline_color = QColor(cfg.get("outline_color", "#000000"))
        self._outline_width = cfg.get("outline_width", 2)
        self._align = cfg.get("align", "center")
        resolved = _resolve_image_path(cfg.get("bg_image", ""))
        self._bg_pixmap = QPixmap(resolved) if resolved else None
        self._entry_animation = cfg.get("entry_animation", "none")
        self._exit_animation = cfg.get("exit_animation", "none")
        self._animation_duration = cfg.get("animation_duration", 300)
        self._text_cache = None
        self._update_height()
        self.update()

    def set_text(self, text: str, animate: bool = True):
        if self._layout["mode"] == "rollup":
            if text != self._text:
                if self._text and not text.startswith(self._text):
                    self._history = (self._history + [self._text])[-8:]
                self._replace_text(text)
            return
        if self._anim_kind == "out" and self._pending_text is not None:
            self._pending_text = text
            return
        if text == self._text:
            return
        if not animate:
            self._replace_text(text)
            return
        if self._text and self._exit_animation != "none":
            self._pending_text = text
            self.animate_out(callback=self._apply_pending_text)
            return
        self._apply_text_immediate(text)

    def _apply_pending_text(self):
        text = self._pending_text or ""
        self._pending_text = None
        self._apply_text_immediate(text)

    def _replace_text(self, text: str):
        """Swap the text in place, keeping any running entry animation."""
        self._text = text
        self._text_cache = None
        self._balanced = False
        if text and self._layout["mode"] != "rollup":
            self._balance_timer.start()
        before = self._total_lines
        self._update_height()
        self._start_roll(before)
        self.update()
        self.height_changed.emit()
        if not text:
            self._stop_all_animations()

    def _apply_text_immediate(self, text: str):
        self._stop_all_animations()
        self._content_opacity_val = 1.0
        self._slide_offset_x_val = 0.0
        self._slide_offset_y_val = 0.0
        self._pending_text = None
        self._replace_text(text)
        if text:
            self.animate_in()

    def _stop_all_animations(self):
        if self._anim_group is not None:
            self._anim_group.stop()
            self._anim_group.deleteLater()
        self._anim_group = None
        self._anim_kind = None

    def _anim(self, prop: str, start: float, end: float, duration: int, curve):
        a = QPropertyAnimation(self, prop.encode(), self)
        a.setDuration(duration)
        a.setStartValue(float(start))
        a.setEndValue(float(end))
        a.setEasingCurve(curve)
        return a

    def _slide_distance(self, prop: str) -> float:
        return float((self.width() or 200) if prop == "slide_offset_x" else (self.height() or 40))

    def _run(self, kind: str, group, callback=None):
        def done():
            if self._anim_group is group:
                self._anim_group = None
                self._anim_kind = None
            group.deleteLater()
            if callback:
                callback()
        group.finished.connect(done)
        self._anim_group = group
        self._anim_kind = kind
        group.start()

    def animate_in(self):
        anim_type = self._entry_animation
        if anim_type == "none":
            self._content_opacity_val = 1.0
            self._slide_offset_x_val = 0.0
            self._slide_offset_y_val = 0.0
            self.update()
            return
        dur = self._animation_duration
        curve = QEasingCurve.Type.OutCubic
        group = QParallelAnimationGroup(self)
        group.addAnimation(self._anim("content_opacity", 0.0, 1.0, dur, curve))
        if anim_type in _SLIDE:
            prop, sign = _SLIDE[anim_type]
            start = getattr(self, f"_{prop}_val") or sign * self._slide_distance(prop)
            group.addAnimation(self._anim(prop, start, 0.0, dur, curve))
        self._content_opacity_val = 0.0
        self.update()
        self._run("in", group)

    def animate_out(self, callback=None, anim_type=None, duration=None):
        if anim_type is None:
            anim_type = self._exit_animation
        if duration is None:
            duration = self._animation_duration
        self._stop_all_animations()
        if anim_type == "none":
            self._content_opacity_val = 0.0
            self.update()
            if callback:
                callback()
            return
        curve = QEasingCurve.Type.InCubic
        group = QParallelAnimationGroup(self)
        group.addAnimation(self._anim("content_opacity", self._content_opacity_val, 0.0, duration, curve))
        if anim_type in _SLIDE:
            prop, sign = _SLIDE[anim_type]
            end = -sign * self._slide_distance(prop) if prop == "slide_offset_y" else sign * self._slide_distance(prop)
            group.addAnimation(self._anim(prop, getattr(self, f"_{prop}_val"), end, duration, curve))
        self._run("out", group, callback)

    def _avail_width(self) -> float:
        ow = self._outline_width if self._outline_enabled else 0
        return self.width() - ow * 2

    def split_text(self, text: str) -> list:
        return wrap_text(text, QFontMetrics(self._font), self._avail_width()) or [text]

    def _balance_now(self):
        if self._balanced or not self._text:
            return
        self._balanced = True
        old = self._wrapped_lines
        self._rewrap()
        if self._wrapped_lines != old:
            self._text_cache = None
            self.update()

    def _rewrap(self):
        opts = self._layout
        width = self._avail_width()
        n = opts["max_lines"]
        font = self._font
        if not self._text and not (opts["mode"] == "rollup" and self._history):
            self._draw_font = font
            self._wrapped_lines = []
            self._total_lines = 0
            return
        if opts["mode"] == "rollup":
            fm = QFontMetrics(font)
            lines = [ln for past in self._history for ln in wrap_text(past, fm, width)]
            lines += wrap_text(self._text, fm, width)
            self._total_lines = len(lines)
            self._draw_font = font
            self._wrapped_lines = lines[-n:] if n else lines
            return
        wrap = balance_lines if self._balanced else wrap_text
        lines = wrap(self._text, QFontMetrics(font), width)
        if opts["mode"] == "shrink" and n and len(lines) > n:
            k = 1.0
            while k > _SHRINK_MIN + 1e-6 and len(lines) > n:
                k = max(_SHRINK_MIN, k - 0.05)
                font = QFont(self._font)
                font.setPointSizeF(self._font.pointSizeF() * k)
                lines = wrap(self._text, QFontMetrics(font), width)
        self._draw_font = font
        if n and len(lines) > n:
            if opts["mode"] == "wrap":
                lines = lines[-n:] if opts["keep"] == "tail" else lines[:n]
            else:
                lines = _ellipsize(lines, n, opts["keep"], QFontMetrics(font), width)
        self._total_lines = len(lines)
        self._wrapped_lines = lines

    def _start_roll(self, before: int):
        if self._layout["mode"] != "rollup" or before <= 0 or self._total_lines <= before:
            return
        step = QFontMetrics(self._font).lineSpacing()
        start = self._roll_val + step * min(self._total_lines - before, max(self._layout["max_lines"], 1))
        if self._roll_anim is not None:
            self._roll_anim.stop()
        self._roll_anim = self._anim("roll", start, 0.0, 220, QEasingCurve.Type.OutCubic)
        self._roll_val = start
        self._roll_anim.start()

    def base_height(self) -> int:
        ow = self._outline_width if self._outline_enabled else 0
        n = self._layout["max_lines"] if self._layout["fixed"] else 1
        return QFontMetrics(self._font).lineSpacing() * n + ow * 2 + 4

    def desired_height(self) -> int:
        ow = self._outline_width if self._outline_enabled else 0
        if self._layout["fixed"]:
            return QFontMetrics(self._font).lineSpacing() * self._layout["max_lines"] + ow * 2 + 4
        n = max(len(self._wrapped_lines), 1)
        return QFontMetrics(self._draw_font).lineSpacing() * n + ow * 2 + 4

    def _update_height(self):
        self._rewrap()
        self.setFixedHeight(self.desired_height())

    def event(self, e):
        if e.type() in (QEvent.Type.DevicePixelRatioChange, QEvent.Type.ScreenChangeInternal):
            self._text_cache = None
            self.update()
        return super().event(e)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        w = self.width()
        if w != self._last_width:
            self._last_width = w
            self._rewrap()
            self._text_cache = None
            self.setFixedHeight(self.desired_height())

    def _render_text_pixmap(self):
        lines = self._wrapped_lines or [self._text]
        w = self.width()
        h = self.desired_height()
        if w <= 0 or h <= 0:
            self._text_cache = None
            return

        dpr = self.devicePixelRatioF()
        pw, ph = int(w * dpr), int(h * dpr)
        if pw <= 0 or ph <= 0:
            self._text_cache = None
            return

        pix = QPixmap(pw, ph)
        pix.setDevicePixelRatio(dpr)
        pix.fill(QColor(0, 0, 0, 0))

        painter = QPainter(pix)
        if not painter.isActive():
            self._text_cache = None
            return
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        fm = QFontMetrics(self._draw_font)
        ow = self._outline_width if self._outline_enabled else 0
        block = fm.lineSpacing() * len(lines)
        free = max(0, h - ow * 2 - 4 - block)
        grow = self._layout["grow"]
        y = ow + 2 + fm.ascent() + (free if grow == "up" else free / 2 if grow == "center" else 0)

        path = QPainterPath()
        for line in lines:
            text_w = fm.horizontalAdvance(line)
            if self._align == "center":
                lx = (w - text_w) / 2
            elif self._align == "right":
                lx = w - text_w - ow
            else:
                lx = ow
            path.addText(lx, y, self._draw_font, line)
            y += fm.lineSpacing()

        if self._outline_enabled and self._outline_width > 0:
            pen = QPen(self._outline_color, self._outline_width * 2,
                       Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(self._color))
        painter.drawPath(path)
        painter.end()

        self._text_cache = pix

    def paintEvent(self, event):
        if not self._wrapped_lines or self._content_opacity_val <= 0.0:
            return

        if self._text_cache is None:
            self._render_text_pixmap()
        if self._text_cache is None:
            return

        painter = QPainter(self)
        painter.setOpacity(self._content_opacity_val)

        if self._bg_pixmap and not self._bg_pixmap.isNull():
            painter.drawPixmap(self.rect(), self._bg_pixmap)

        dx, dy = self._slide_offset_x_val, self._slide_offset_y_val + self._roll_val
        if self._roll_val:
            painter.setClipRect(self.rect())
        if dx or dy:
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawPixmap(QPointF(dx, dy), self._text_cache)
        painter.end()


TENTATIVE_SENTENCE_ID = -1


class SubtitleWindow(QWidget):
    """Text-only subtitle window for OBS capture; middle-click drag, fixed width, height fits the text."""

    upsert_original_signal = Signal(int, str)
    update_translation_signal = Signal(int, str, str)
    position_changed = Signal()
    window_closed = Signal()

    def __init__(self, settings=None, embedded=False):
        super().__init__()
        self._embedded = embedded
        self._settings = _merge_settings(DEFAULT_SUBTITLE_WIN_SETTINGS, settings)
        self._text_widgets = []
        self._sentences = []
        self._pending_sentence = None
        self._early_translations = {}
        self._drag_pos = None
        self._bg_pixmap = None
        self._click_through = bool(self._settings.get("click_through", False))
        # Qt clears the extended style on show/raise/flag changes, so re-assert it on a timer.
        self._ct_timer = QTimer(self)
        self._ct_timer.setInterval(500)
        self._ct_timer.timeout.connect(self._apply_click_through)
        self._auto_hide_timer = QTimer(self)
        self._auto_hide_timer.setSingleShot(True)
        self._auto_hide_timer.timeout.connect(self._on_auto_hide_timeout)
        self._is_hidden_by_timeout = False
        self._pending_segment_timers = []
        # A new sentence waits until the current one has been shown this long.
        self._last_insert_time = 0.0
        self._min_display_ms = 1500
        self._height_anim = None
        self._animating_height = False
        self._internal_move = False
        self._anchor_bottom = None
        self._anchor_top = None
        self._center_anchor = None
        self._shrink_timer = QTimer(self)
        self._shrink_timer.setSingleShot(True)
        self._shrink_timer.setInterval(1000)
        self._shrink_timer.timeout.connect(lambda: self._fit_height_animated(force=True))
        # Each outlined-text render costs tens of ms, so streaming updates are coalesced.
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(60)
        self._refresh_timer.timeout.connect(self._refresh_display)

        self._setup_ui()
        self.upsert_original_signal.connect(self._on_upsert_original)
        self.update_translation_signal.connect(self._on_update_translation)

    @staticmethod
    def _is_pos_visible(x, y, margin=50):
        for screen in QApplication.screens():
            geo = screen.availableGeometry()
            if geo.left() <= x + margin and x < geo.right() and geo.top() <= y + margin and y < geo.bottom():
                return True
        return False

    def _screen_geometry(self, x=None, y=None):
        px = (self.x() if x is None else x) + self.width() // 2
        py = (self.y() if y is None else y) + self.height() // 2
        screen = QApplication.screenAt(QPoint(px, py)) or self.screen() or QApplication.primaryScreen()
        return screen.geometry() if screen is not None else None

    def _clamp_y(self, y: int, height: int) -> int:
        if self._embedded:
            return y
        geo = self._screen_geometry()
        if geo is None:
            return y
        max_y = geo.top() + geo.height() - height
        return max(geo.top(), min(y, max_y))

    def _clear_anchors(self):
        self._anchor_bottom = None
        self._anchor_top = None
        self._center_anchor = None

    def _move_internal(self, x: int, y: int):
        self._internal_move = True
        try:
            super().move(x, y)
        finally:
            self._internal_move = False

    def move(self, *args):
        super().move(*args)
        if not self._internal_move and not self._animating_height:
            self._clear_anchors()

    def _clamp_to_screen(self):
        if self._embedded:
            return
        x, y = self.x(), self.y()
        if self._is_pos_visible(x, y):
            return
        screen = QApplication.screenAt(QPoint(x, y))
        if screen is None:
            screen = QApplication.primaryScreen()
        geo = screen.availableGeometry()
        nx = max(geo.left(), min(x, geo.right() - self.width()))
        ny = max(geo.top(), min(y, geo.bottom() - self.height()))
        self._move_internal(nx, ny)
        self._clear_anchors()

    def _apply_saved_position(self, saved_x, saved_y):
        if self._embedded:
            return
        self._shrink_timer.stop()
        if self._height_anim and self._height_anim.state() != QPropertyAnimation.State.Stopped:
            self._animating_height = False
            self._height_anim.stop()
        cur_h = self._calc_target_height()
        base_h = self._calc_base_height()
        self.setFixedHeight(cur_h)
        x = self.x() if saved_x is None else int(saved_x)
        base_y = self.y() if saved_y is None else int(saved_y)
        self._clear_anchors()
        grow = layout_options(self._settings)["grow"]
        if grow == "up":
            self._anchor_bottom = base_y + base_h
            y = self._anchor_bottom - cur_h
        elif grow == "down":
            self._anchor_top = base_y
            y = base_y
        else:
            self._center_anchor = base_y + base_h / 2
            y = round(self._center_anchor - cur_h / 2)
        if self._is_pos_visible(x, base_y):
            geo = self._screen_geometry(x, base_y)
            if geo is not None:
                max_y = geo.top() + geo.height() - cur_h
                y = max(geo.top(), min(y, max_y))
            self._move_internal(x, y)
        else:
            self._move_internal(x, y)
            self._clamp_to_screen()

    def saved_position(self) -> QPoint:
        base_h = self._calc_base_height()
        grow = layout_options(self._settings)["grow"]
        if grow == "up":
            bottom = self._anchor_bottom if self._anchor_bottom is not None else (self.y() + self.height())
            return QPoint(self.x(), bottom - base_h)
        if grow == "down":
            top = self._anchor_top if self._anchor_top is not None else self.y()
            return QPoint(self.x(), top)
        center = self._center_anchor if self._center_anchor is not None else (self.y() + self.height() / 2)
        return QPoint(self.x(), round(center - base_h / 2))

    def _setup_ui(self):
        s = self._settings
        if not self._embedded:
            self.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
            )
            self.setWindowTitle("LiveTranslate Subtitle")
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedWidth(s.get("window_width", 1000))

        self._main_layout = QVBoxLayout(self)
        self._main_layout.setContentsMargins(0, 0, 0, 0)
        self._main_layout.setSpacing(0)

        self._content = QWidget()
        self._content.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(16, 8, 16, 8)
        self._content_layout.setSpacing(s.get("line_spacing", 8))

        self._rebuild_text_widgets()

        self._main_layout.addWidget(self._content)

        self._apply_background()
        # Size the window before positioning so upward/centered growth does not
        # shift saved_y by Qt's default 480 px unshown widget height.
        self.setFixedHeight(self._calc_target_height())
        if not self._embedded:
            saved_x = s.get("window_x")
            saved_y = s.get("window_y")
            if saved_x is not None and saved_y is not None and self._is_pos_visible(saved_x, saved_y):
                self._apply_saved_position(saved_x, saved_y)
            else:
                self._apply_saved_position(100, 100)
            self.set_click_through(self._click_through)

    def _rebuild_text_widgets(self):
        while self._content_layout.count():
            item = self._content_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self._text_widgets = []

        opts = layout_options(self._settings)
        # Spare height while a shrink is pending goes to the side the window grows towards.
        if opts["grow"] in ("up", "center"):
            self._content_layout.addStretch(1)
        for line_cfg in self._settings.get("lines", []):
            if not line_cfg.get("enabled", True):
                continue
            tw = _SubtitleTextWidget()
            tw.set_config(line_cfg)
            tw.set_layout(opts)
            tw.height_changed.connect(self._fit_height_animated)
            self._text_widgets.append(tw)
            self._content_layout.addWidget(tw)
        if opts["grow"] in ("down", "center"):
            self._content_layout.addStretch(1)

    def _apply_background(self):
        s = self._settings
        resolved = _resolve_image_path(s.get("bg_image", ""))
        if resolved:
            self._bg_pixmap = QPixmap(resolved)
            self._content.setStyleSheet("background: transparent;")
        else:
            self._bg_pixmap = None
            color = s.get("bg_color", "#000000")
            opacity = s.get("bg_opacity", 0)
            if opacity == 0:
                self._content.setStyleSheet("background: transparent;")
            else:
                rgba = f"rgba({_rgb(color)},{opacity})"
                radius = s.get("border_radius", 8)
                self._content.setStyleSheet(f"background: {rgba}; border-radius: {radius}px;")
        self.update()

    def _calc_base_height(self):
        margins = self._content_layout.contentsMargins()
        spacing = self._content_layout.spacing()
        total = margins.top() + margins.bottom()
        for i, tw in enumerate(self._text_widgets):
            total += tw.base_height()
            if i > 0:
                total += spacing
        return max(total, 20)

    def _calc_target_height(self):
        margins = self._content_layout.contentsMargins()
        spacing = self._content_layout.spacing()
        total = margins.top() + margins.bottom()
        for i, tw in enumerate(self._text_widgets):
            total += tw.desired_height()
            if i > 0:
                total += spacing
        return max(total, 20)

    def _target_y(self, old_h, new_h):
        grow = layout_options(self._settings)["grow"]
        if grow == "up":
            if self._anchor_bottom is None:
                self._anchor_bottom = self.y() + old_h
            return self._clamp_y(self._anchor_bottom - new_h, new_h)
        if grow == "down":
            if self._anchor_top is None:
                self._anchor_top = self.y()
            return self._clamp_y(self._anchor_top, new_h)
        if self._center_anchor is None:
            self._center_anchor = self.y() + old_h / 2
        return self._clamp_y(round(self._center_anchor - new_h / 2), new_h)

    def _fit_height_snap(self):
        self._shrink_timer.stop()
        new_h = self._calc_target_height()
        old_h = self.height()
        if new_h == old_h:
            return
        if self._height_anim and self._height_anim.state() != QPropertyAnimation.State.Stopped:
            self._animating_height = False
            self._height_anim.stop()
        target_y = self._target_y(old_h, new_h)
        self.setFixedHeight(new_h)
        self._move_internal(self.x(), target_y)
        self._clamp_to_screen()

    def _fit_height_animated(self, force=False):
        new_h = self._calc_target_height()
        old_h = self.height()
        if new_h == old_h:
            self._shrink_timer.stop()
            return
        if new_h < old_h and not force:
            # Streaming text often flips between line counts; only shrink once it settles.
            if not self._shrink_timer.isActive():
                self._shrink_timer.start()
            return
        self._shrink_timer.stop()
        running = self._height_anim and self._height_anim.state() != QPropertyAnimation.State.Stopped
        if running:
            self._animating_height = False
            self._height_anim.stop()
        target_y = self._target_y(old_h, new_h)
        self.setMinimumHeight(min(old_h, new_h))
        self.setMaximumHeight(max(old_h, new_h))

        anim = QPropertyAnimation(self, b"geometry")
        anim.setDuration(150)
        anim.setStartValue(QRect(self.x(), self.y(), self.width(), old_h))
        anim.setEndValue(QRect(self.x(), target_y, self.width(), new_h))
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        def on_finished():
            if self._height_anim is not anim:
                return
            self._animating_height = False
            self.setFixedHeight(new_h)
            self._clamp_to_screen()
        anim.finished.connect(on_finished)

        self._height_anim = anim
        self._animating_height = True
        anim.start()

    def apply_settings(self, settings: dict):
        prev_x = self._settings.get("window_x")
        prev_y = self._settings.get("window_y")
        prev_grow = layout_options(self._settings)["grow"]
        self._settings = _merge_settings(DEFAULT_SUBTITLE_WIN_SETTINGS, settings)
        if layout_options(self._settings)["grow"] != prev_grow:
            self._clear_anchors()
        self._rebuild_text_widgets()
        self._content_layout.setSpacing(self._settings.get("line_spacing", 8))

        w = self._settings.get("window_width", 1000)
        self.setFixedWidth(w)

        self._apply_background()
        self._refresh_display()
        if not self._embedded and settings and ("window_x" in settings or "window_y" in settings):
            new_x = self._settings.get("window_x")
            new_y = self._settings.get("window_y")
            if (new_x, new_y) != (prev_x, prev_y):
                self._apply_saved_position(new_x, new_y)
        self._fit_height_snap()
        if not self._embedded:
            self.set_click_through(self._settings.get("click_through", False))
        self._restart_auto_hide_timer()

    def _restart_auto_hide_timer(self):
        timeout = self._settings.get("auto_hide_timeout", 0)
        self._auto_hide_timer.stop()
        if timeout > 0 and self._sentences:
            self._auto_hide_timer.setInterval(timeout * 1000)
            self._auto_hide_timer.start()

    def _on_auto_hide_timeout(self):
        if self._is_hidden_by_timeout:
            return
        self._is_hidden_by_timeout = True
        anim_type = self._settings.get("auto_hide_animation", "fade")
        duration = self._settings.get("auto_hide_duration", 300)
        for tw in self._text_widgets:
            tw.animate_out(anim_type=anim_type, duration=duration)

    def _restore_from_auto_hide(self):
        if not self._is_hidden_by_timeout:
            return
        self._is_hidden_by_timeout = False
        anim_type = self._settings.get("auto_hide_animation", "fade")
        duration = self._settings.get("auto_hide_duration", 300)
        restore_type = anim_type
        if anim_type == "slide_down":
            restore_type = "slide_up"
        elif anim_type == "slide_up":
            restore_type = "slide_down"
        elif anim_type == "slide_left":
            restore_type = "slide_right"
        elif anim_type == "slide_right":
            restore_type = "slide_left"

        for tw in self._text_widgets:
            tw._stop_all_animations()
            tw._content_opacity_val = 0.0
            if restore_type == "slide_left":
                tw._slide_offset_x_val = float(-(tw.width() or 200))
            elif restore_type == "slide_right":
                tw._slide_offset_x_val = float(tw.width() or 200)
            elif restore_type == "slide_up":
                tw._slide_offset_y_val = float(tw.height() or 40)
            elif restore_type == "slide_down":
                tw._slide_offset_y_val = float(-(tw.height() or 40))
            tw.update()
            old_entry = tw._entry_animation
            old_dur = tw._animation_duration
            tw._entry_animation = restore_type if restore_type != "none" else "fade"
            tw._animation_duration = duration
            tw.animate_in()
            tw._entry_animation = old_entry
            tw._animation_duration = old_dur

    def set_click_through(self, enabled: bool):
        self._click_through = bool(enabled)
        if self._click_through:
            if not self._ct_timer.isActive():
                self._ct_timer.start()
        else:
            self._ct_timer.stop()
        self._apply_click_through()

    def _apply_click_through(self):
        try:
            hwnd = int(self.winId())
            style = ctypes.windll.user32.GetWindowLongW(hwnd, _GWL_EXSTYLE)
            if self._click_through:
                if not (style & _WS_EX_TRANSPARENT):
                    ctypes.windll.user32.SetWindowLongW(
                        hwnd, _GWL_EXSTYLE, style | _WS_EX_TRANSPARENT
                    )
            elif style & _WS_EX_TRANSPARENT:
                ctypes.windll.user32.SetWindowLongW(
                    hwnd, _GWL_EXSTYLE, style & ~_WS_EX_TRANSPARENT
                )
        except Exception:
            pass

    def showEvent(self, event):
        super().showEvent(event)
        if not self._embedded:
            self._apply_click_through()

    def moveEvent(self, event):
        super().moveEvent(event)
        if not self._internal_move and not self._animating_height:
            self._clear_anchors()

    def mousePressEvent(self, event):
        if not self._embedded and event.button() == Qt.MouseButton.MiddleButton:
            self._shrink_timer.stop()
            if self._height_anim and self._height_anim.state() != QPropertyAnimation.State.Stopped:
                self._animating_height = False
                self._height_anim.stop()
                self.setFixedHeight(self.height())
            self._clear_anchors()
            self._drag_pos = (
                event.globalPosition().toPoint()
                - self.frameGeometry().topLeft()
            )
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_pos and event.buttons() & Qt.MouseButton.MiddleButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            if self._drag_pos:
                self._drag_pos = None
                self.position_changed.emit()
        super().mouseReleaseEvent(event)

    def closeEvent(self, event):
        self.window_closed.emit()
        super().closeEvent(event)

    def paintEvent(self, event):
        if self._bg_pixmap and not self._bg_pixmap.isNull():
            painter = QPainter(self)
            painter.drawPixmap(self.rect(), self._bg_pixmap)
            painter.end()
        super().paintEvent(event)

    def upsert_original(self, msg_id: int, original: str):
        self.upsert_original_signal.emit(int(msg_id), original or "")

    def update_translation(self, msg_id: int, lang: str, text: str):
        self.update_translation_signal.emit(int(msg_id), lang or "", text or "")

    def _find_sentence(self, msg_id: int):
        for sentence in self._sentences:
            if sentence.get("id") == msg_id:
                return sentence
        return None

    def _sentence_switch_delay_ms(self) -> int:
        if not self._sentences or self._last_insert_time <= 0:
            return 0
        elapsed = time.monotonic() * 1000 - self._last_insert_time
        return max(0, int(self._min_display_ms - elapsed))

    def _set_tentative_sentence(self, original: str):
        original = (original or "").strip()
        self._sentences = [s for s in self._sentences if s.get("id") != TENTATIVE_SENTENCE_ID]
        if original:
            self._sentences.append(
                {"id": TENTATIVE_SENTENCE_ID, "original": original, "translations": {}}
            )
            self._restart_auto_hide_timer()
        self._request_refresh()

    @Slot(int, str)
    def _on_upsert_original(self, msg_id: int, original: str):
        if msg_id == TENTATIVE_SENTENCE_ID:
            self._set_tentative_sentence(original)
            return
        existing = self._find_sentence(msg_id)
        if existing is not None:
            existing["original"] = original
            early = self._early_translations.pop(msg_id, None)
            if early:
                existing["translations"].update(early)
            self._request_refresh()
            self._restart_auto_hide_timer()
            return
        if self._pending_sentence and self._pending_sentence["id"] == msg_id:
            self._pending_sentence["original"] = original
            early = self._early_translations.pop(msg_id, None)
            if early:
                self._pending_sentence["translations"].update(early)
            return
        self._schedule_sentence(msg_id, original)

    @Slot(int, str, str)
    def _on_update_translation(self, msg_id: int, lang: str, text: str):
        existing = self._find_sentence(msg_id)
        if existing is not None:
            existing["translations"][lang] = text
            self._request_refresh()
            self._restart_auto_hide_timer()
            return
        if self._pending_sentence and self._pending_sentence["id"] == msg_id:
            self._pending_sentence["translations"][lang] = text
            return
        self._early_translations.setdefault(msg_id, {})[lang] = text

    def _schedule_sentence(self, msg_id: int, original: str, translations=None):
        merged = dict(translations or {})
        merged.update(self._early_translations.pop(msg_id, {}))
        if self._pending_sentence and self._pending_sentence["id"] == msg_id:
            merged = {**self._pending_sentence["translations"], **merged}
        elif self._pending_sentence:
            self._early_translations.pop(self._pending_sentence["id"], None)
        self._cancel_pending_segments()
        delay = self._sentence_switch_delay_ms()
        if delay <= 0:
            self._upsert_sentence(msg_id, original, merged)
            return
        self._pending_sentence = {
            "id": msg_id,
            "original": original,
            "translations": merged,
        }
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.setInterval(delay)
        timer.timeout.connect(self._flush_pending_sentence)
        timer.start()
        self._pending_segment_timers.append(timer)

    def _flush_pending_sentence(self):
        pending = self._pending_sentence
        self._pending_sentence = None
        self._pending_segment_timers.clear()
        if not pending:
            return
        self._upsert_sentence(pending["id"], pending["original"], pending["translations"])

    def _upsert_sentence(self, msg_id: int, original: str, translations: dict):
        merged = dict(translations or {})
        merged.update(self._early_translations.pop(msg_id, {}))
        existing = self._find_sentence(msg_id)
        if existing is not None:
            existing["original"] = original
            existing["translations"].update(merged)
        else:
            max_sentences = self._settings.get("sentences", 1) or 1
            tentative = [s for s in self._sentences if s.get("id") == TENTATIVE_SENTENCE_ID]
            real = [s for s in self._sentences if s.get("id") != TENTATIVE_SENTENCE_ID]
            real.append({"id": msg_id, "original": original, "translations": merged})
            if len(real) > max_sentences:
                dropped = real[:-max_sentences]
                real = real[-max_sentences:]
                for sentence in dropped:
                    self._early_translations.pop(sentence.get("id"), None)
            self._sentences = real + tentative
            self._last_insert_time = time.monotonic() * 1000

        if self._is_hidden_by_timeout:
            self._restore_from_auto_hide()

        self._refresh_display()
        self._restart_auto_hide_timer()

    def _cancel_pending_segments(self):
        for timer in self._pending_segment_timers:
            timer.stop()
            timer.deleteLater()
        self._pending_segment_timers.clear()
        self._pending_sentence = None

    @staticmethod
    def _translation_text(sentence: dict, lang: str) -> str:
        tl = sentence.get("translations") or {}
        if lang and tl.get(lang):
            return tl[lang]
        if tl.get(""):
            return tl[""]
        return next((v for v in tl.values() if v), "")

    def _request_refresh(self):
        if not self._refresh_timer.isActive():
            self._refresh_timer.start()

    def _refresh_display(self):
        self._refresh_timer.stop()
        if not self._sentences:
            for tw in self._text_widgets:
                tw.line_ids = ()
                tw.set_text("")
            self._fit_height_snap()
            return

        lines_cfg = [ln for ln in self._settings.get("lines", []) if ln.get("enabled", True)]
        for tw, cfg in zip(self._text_widgets, lines_cfg):
            parts = []
            if cfg.get("type", "original") == "original":
                parts = [(s.get("id"), s["original"]) for s in self._sentences if s.get("original")]
            else:
                lang = cfg.get("lang", "")
                for sentence in self._sentences:
                    if sentence.get("id") == TENTATIVE_SENTENCE_ID:
                        continue
                    text = self._translation_text(sentence, lang)
                    if text:
                        parts.append((sentence.get("id"), text))
            text = " | ".join(p[1] for p in parts)
            ids = tuple(p[0] for p in parts if p[0] != TENTATIVE_SENTENCE_ID)
            # Streaming partials and tentative growth update in place; only a new sentence animates.
            animate = ids != tw.line_ids and not (tw._text and text.startswith(tw._text))
            tw.line_ids = ids
            tw.set_text(text, animate)

    def shows_original(self) -> bool:
        return any(
            cfg.get("enabled", True) and cfg.get("type", "original") == "original"
            for cfg in self._settings.get("lines", [])
        )

    def get_target_languages(self) -> set:
        langs = set()
        for cfg in self._settings.get("lines", []):
            if cfg.get("enabled", True) and cfg.get("type") == "translation":
                lang = cfg.get("lang", "")
                if lang:
                    langs.add(lang)
        return langs

    def clear(self):
        self._sentences.clear()
        self._early_translations.clear()
        self._cancel_pending_segments()
        self._refresh_timer.stop()
        self._auto_hide_timer.stop()
        self._is_hidden_by_timeout = False
        for tw in self._text_widgets:
            tw._stop_all_animations()
            tw._content_opacity_val = 1.0
            tw._slide_offset_x_val = 0.0
            tw._slide_offset_y_val = 0.0
            tw.set_text("")
            tw._history.clear()
            tw._update_height()
        self._fit_height_snap()
