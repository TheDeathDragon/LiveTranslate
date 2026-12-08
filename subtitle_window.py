import ctypes
import time
from pathlib import Path

from PySide6.QtCore import (
    Qt, QEvent, QPoint, QPointF, QRect, Signal, Slot, Property,
    QPropertyAnimation, QParallelAnimationGroup, QEasingCurve, QTimer,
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
    for k, v in (override or {}).items():
        if k == "lines" and isinstance(v, list):
            result["lines"] = v
        else:
            result[k] = v
    return result


_SLIDE = {
    "slide_left": ("slide_offset_x", -1),
    "slide_right": ("slide_offset_x", 1),
    "slide_up": ("slide_offset_y", 1),
    "slide_down": ("slide_offset_y", -1),
}
_BREAK_CHARS = frozenset(' ,，。、!！?？;；:：.')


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
        self._update_height()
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

    def split_text(self, text: str) -> list:
        fm = QFontMetrics(self._font)
        ow = self._outline_width if self._outline_enabled else 0
        avail_w = self.width() - ow * 2
        if avail_w <= 0 or fm.horizontalAdvance(text) <= avail_w:
            return [text]

        segments = []
        while text:
            if fm.horizontalAdvance(text) <= avail_w:
                segments.append(text)
                break
            lo, hi = 1, len(text)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if fm.horizontalAdvance(text[:mid]) <= avail_w:
                    lo = mid
                else:
                    hi = mid - 1
            best = lo
            break_at = best
            for j in range(best - 1, max(best // 2, 0), -1):
                if text[j] in _BREAK_CHARS:
                    break_at = j + 1
                    break
            segments.append(text[:break_at].rstrip())
            text = text[break_at:].lstrip()

        return segments or [text]

    def _rewrap(self):
        self._wrapped_lines = self.split_text(self._text) if self._text else []

    def desired_height(self) -> int:
        fm = QFontMetrics(self._font)
        ow = self._outline_width if self._outline_enabled else 0
        n = max(len(self._wrapped_lines), 1)
        return fm.lineSpacing() * n + ow * 2 + 4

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

        fm = QFontMetrics(self._font)
        ow = self._outline_width if self._outline_enabled else 0
        y = ow + fm.ascent()

        path = QPainterPath()
        for line in lines:
            text_w = fm.horizontalAdvance(line)
            if self._align == "center":
                lx = (w - text_w) / 2
            elif self._align == "right":
                lx = w - text_w - ow
            else:
                lx = ow
            path.addText(lx, y, self._font, line)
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
        if not self._text or self._content_opacity_val <= 0.0:
            return

        if self._text_cache is None:
            self._render_text_pixmap()
        if self._text_cache is None:
            return

        painter = QPainter(self)
        painter.setOpacity(self._content_opacity_val)

        if self._bg_pixmap and not self._bg_pixmap.isNull():
            painter.drawPixmap(self.rect(), self._bg_pixmap)

        dx, dy = self._slide_offset_x_val, self._slide_offset_y_val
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

    def __init__(self, settings=None):
        super().__init__()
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

    def _clamp_to_screen(self):
        x, y = self.x(), self.y()
        if self._is_pos_visible(x, y):
            return
        screen = QApplication.screenAt(QPoint(x, y))
        if screen is None:
            screen = QApplication.primaryScreen()
        geo = screen.availableGeometry()
        nx = max(geo.left(), min(x, geo.right() - self.width()))
        ny = max(geo.top(), min(y, geo.bottom() - self.height()))
        self.move(nx, ny)

    def _setup_ui(self):
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setWindowTitle("LiveTranslate Subtitle")
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        s = self._settings
        w = s.get("window_width", 1000)
        saved_x = s.get("window_x")
        saved_y = s.get("window_y")
        if saved_x is not None and saved_y is not None:
            if self._is_pos_visible(saved_x, saved_y):
                self.move(saved_x, saved_y)
            else:
                self.move(100, 100)
        else:
            self.move(100, 100)
        self.setFixedWidth(w)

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
        self._fit_height_animated()
        self.set_click_through(self._click_through)

    def _rebuild_text_widgets(self):
        for w in self._text_widgets:
            self._content_layout.removeWidget(w)
            w.deleteLater()
        self._text_widgets = []

        for line_cfg in self._settings.get("lines", []):
            if not line_cfg.get("enabled", True):
                continue
            tw = _SubtitleTextWidget()
            tw.set_config(line_cfg)
            tw.height_changed.connect(self._fit_height_animated)
            self._text_widgets.append(tw)
            self._content_layout.addWidget(tw)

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

    def _calc_target_height(self):
        margins = self._content_layout.contentsMargins()
        spacing = self._content_layout.spacing()
        total = margins.top() + margins.bottom()
        for i, tw in enumerate(self._text_widgets):
            total += tw.desired_height()
            if i > 0:
                total += spacing
        return max(total, 20)

    def _fit_height_snap(self):
        new_h = self._calc_target_height()
        old_h = self.height()
        if new_h == old_h:
            return
        if self._height_anim and self._height_anim.state() != QPropertyAnimation.State.Stopped:
            self._height_anim.stop()
        self.move(self.x(), self.y() - (new_h - old_h) // 2)
        self.setFixedHeight(new_h)
        self._clamp_to_screen()
        self.position_changed.emit()

    def _fit_height_animated(self):
        new_h = self._calc_target_height()
        old_h = self.height()
        if new_h == old_h:
            return
        if self._height_anim and self._height_anim.state() != QPropertyAnimation.State.Stopped:
            self._height_anim.stop()

        target_y = self.y() - (new_h - old_h) // 2
        self.setMinimumHeight(min(old_h, new_h))
        self.setMaximumHeight(max(old_h, new_h))

        anim = QPropertyAnimation(self, b"geometry")
        anim.setDuration(150)
        anim.setStartValue(QRect(self.x(), self.y(), self.width(), old_h))
        anim.setEndValue(QRect(self.x(), target_y, self.width(), new_h))
        anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        def on_finished():
            self.setFixedHeight(new_h)
            self._clamp_to_screen()
            self.position_changed.emit()
        anim.finished.connect(on_finished)

        self._height_anim = anim
        anim.start()

    def apply_settings(self, settings: dict):
        self._settings = _merge_settings(DEFAULT_SUBTITLE_WIN_SETTINGS, settings)
        self._rebuild_text_widgets()
        self._content_layout.setSpacing(self._settings.get("line_spacing", 8))

        w = self._settings.get("window_width", 1000)
        self.setFixedWidth(w)

        self._apply_background()
        self._refresh_display()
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
        self._apply_click_through()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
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
        self._fit_height_snap()
