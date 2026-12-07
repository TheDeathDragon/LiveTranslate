"""Subtitle window settings embedded in the control panel."""

import os
from pathlib import Path

from PySide6.QtCore import QEvent, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFontDatabase
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    BodyLabel,
    ColorPickerButton,
    ComboBox,
    FluentIcon as FIF,
    LineEdit,
    MessageBox,
    MessageBoxBase,
    PlainTextEdit,
    PrimaryPushButton,
    PushButton,
    Slider,
    SmoothScrollArea,
    SpinBox,
    StrongBodyLabel,
    TransparentToolButton,
)

from dialogs import available_screen_height, make_scroll_area
from i18n import LANGUAGES, t
from subtitle_window import DEFAULT_SUBTITLE_WIN_SETTINGS, _merge_settings
from ui_kit import Row, combo, switch

_PROJECT_DIR = Path(__file__).parent

_ANIMATIONS = (
    ("none", "subwin_anim_none"),
    ("fade", "subwin_anim_fade"),
    ("slide_left", "subwin_anim_slide_left"),
    ("slide_right", "subwin_anim_slide_right"),
    ("slide_up", "subwin_anim_slide_up"),
    ("slide_down", "subwin_anim_slide_down"),
)
_HIDE_ANIMS = (
    ("none", "subwin_anim_none"),
    ("fade", "subwin_anim_fade"),
    ("slide_down", "subwin_anim_slide_down"),
)
_ALIGNS = (
    ("left", "subwin_align_left"),
    ("center", "subwin_align_center"),
    ("right", "subwin_align_right"),
)
_NEW_LINE = {
    "type": "translation",
    "lang": "en",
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
}


def _labeled(pairs):
    return [(value, t(key)) for value, key in pairs]


def _as_int(value, default):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _project_relative(path: str) -> str:
    try:
        rel = os.path.relpath(path, _PROJECT_DIR)
    except ValueError:
        return path
    if rel.startswith(".."):
        return path
    return rel.replace("\\", "/")


def _adopt(settings):
    merged = _merge_settings(DEFAULT_SUBTITLE_WIN_SETTINGS, settings)
    merged["lines"] = [dict(line) for line in (merged.get("lines") or [])]
    return merged


def _has_position(settings):
    return bool(settings) and ("window_x" in settings or "window_y" in settings)


def _font_combo(family: str):
    box = ComboBox()
    fams = [name for name in QFontDatabase.families() if not name.startswith("@")]
    box.addItems(fams)
    box.setMaxVisibleItems(14)
    box.setMinimumWidth(220)
    _set_font(box, family)
    return box


def _set_font(box, family):
    if not family:
        return
    index = box.findText(family)
    if index < 0:
        box.addItem(family)
        index = box.count() - 1
    if index >= 0:
        box.setCurrentIndex(index)


def _set_combo(box, value):
    if value in (None, ""):
        return
    index = box.findData(value)
    if index < 0:
        box.addItem(str(value), userData=value)
        index = box.findData(value)
    if index >= 0:
        box.setCurrentIndex(index)


def _color_button(hex_color: str, title: str):
    button = ColorPickerButton(QColor(hex_color or "#000000"), title)
    button.setFixedSize(64, 28)
    return button


def _spin(low, high, suffix=""):
    box = SpinBox()
    box.setRange(low, high)
    if suffix:
        box.setSuffix(suffix)
    return box


def _bare_switch(checked):
    return switch(checked)


def _button_bar(button, top=6):
    bar = QHBoxLayout()
    bar.setContentsMargins(0, top, 0, 0)
    bar.addWidget(button)
    bar.addStretch(1)
    holder = QWidget()
    holder.setLayout(bar)
    return holder


def _image_buttons(edit, on_change):
    select = PushButton(t("subwin_bg_image_select"))
    clear = PushButton(t("subwin_bg_image_clear"))

    def _select():
        path, _ = QFileDialog.getOpenFileName(
            edit.window(),
            t("subwin_bg_image_select"),
            "",
            "Images (*.png *.webp *.jpg *.jpeg *.bmp)",
        )
        if not path:
            return
        edit.setText(_project_relative(path))
        on_change()

    def _clear():
        edit.setText("")
        on_change()

    select.clicked.connect(_select)
    clear.clicked.connect(_clear)
    return select, clear


class LineEditDialog(MessageBoxBase):
    """Edits one subtitle text line."""

    def __init__(self, cfg: dict, parent=None):
        self._cfg = dict(cfg or {})
        self._host = None
        if parent is None:
            self._host = QWidget()
            self._host.resize(720, 680)
            parent = self._host
        super().__init__(parent)
        self.setWindowTitle(t("subwin_edit_line"))
        self.yesButton.setText(t("btn_ok"))
        self.cancelButton.setText(t("subwin_cancel"))
        self.widget.setFixedWidth(520)
        self.viewLayout.setContentsMargins(18, 12, 18, 4)
        self.viewLayout.setSpacing(8)
        self.buttonGroup.setFixedHeight(58)
        self.buttonLayout.setContentsMargins(16, 8, 16, 8)
        self._color_hex = self._cfg.get("color", "#FFFFFF")
        self._outline_hex = self._cfg.get("outline_color", "#000000")
        self._opacity_raw = _as_int(self._cfg.get("opacity", 255), 255)
        self._build()

    def _build(self):
        scroll = SmoothScrollArea(self.widget)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea{background:transparent;border:none}")
        body = QWidget()
        body.setObjectName("lineEditBody")
        body.setStyleSheet("#lineEditBody{background:transparent}")
        self._form = QVBoxLayout(body)
        self._form.setContentsMargins(0, 0, 4, 0)
        self._form.setSpacing(2)
        scroll.setWidget(body)

        self._enabled = _bare_switch(self._cfg.get("enabled", True))
        self._pair(t("row_subwin_enabled"), self._enabled)

        self._type = combo(
            [("original", t("subwin_original")), ("translation", t("subwin_translation"))],
            self._cfg.get("type", "original"),
            200,
        )
        self._type.currentIndexChanged.connect(self._sync_lang)
        self._pair(t("row_subwin_type"), self._type)

        self._lang = combo(
            [(code, f"{code} - {native}") for code, native in LANGUAGES if code != "auto"],
            self._cfg.get("lang", "zh"),
            200,
        )
        self._lang_row = self._pair(t("row_subwin_lang"), self._lang)

        self._font = _font_combo(self._cfg.get("font_family", "Microsoft YaHei UI"))
        self._pair(t("row_subwin_font"), self._font)

        self._size = _spin(8, 120, " pt")
        self._size.setObjectName("line-font-size")
        self._size.setValue(_as_int(self._cfg.get("font_size", 24), 24))
        self._pair(t("row_subwin_size"), self._size)

        self._color = _color_button(self._color_hex, t("row_subwin_color"))
        self._color.colorChanged.connect(self._on_color)
        self._pair(t("row_subwin_color"), self._color)

        self._align = combo(_labeled(_ALIGNS), self._cfg.get("align", "center"), 160)
        self._pair(t("row_subwin_align"), self._align)

        self._group(t("subwin_outline"))
        self._outline = _bare_switch(self._cfg.get("outline_enabled", True))
        self._pair(t("row_subwin_outline"), self._outline)
        self._outline_color = _color_button(self._outline_hex, t("row_subwin_outline_color"))
        self._outline_color.colorChanged.connect(self._on_outline_color)
        self._pair(t("row_subwin_outline_color"), self._outline_color)
        self._outline_width = _spin(0, 10, " px")
        self._outline_width.setValue(_as_int(self._cfg.get("outline_width", 2), 2))
        self._pair(t("row_subwin_outline_width"), self._outline_width)

        self._group(t("subwin_animation"))
        anims = _labeled(_ANIMATIONS)
        self._entry = combo(anims, self._cfg.get("entry_animation", "none"), 160)
        self._pair(t("row_subwin_entry"), self._entry)
        self._exit = combo(anims, self._cfg.get("exit_animation", "none"), 160)
        self._pair(t("row_subwin_exit"), self._exit)
        self._duration = _spin(50, 3000, " ms")
        self._duration.setValue(_as_int(self._cfg.get("animation_duration", 300), 300))
        self._pair(t("row_subwin_anim_ms"), self._duration)

        self._opacity = _spin(0, 100, "%")
        self._opacity.setValue(round(self._opacity_raw / 255 * 100))
        self._opacity.valueChanged.connect(self._on_opacity)
        self._pair(t("row_subwin_opacity"), self._opacity)

        self._image = LineEdit()
        self._image.setReadOnly(True)
        self._image.setText(self._cfg.get("bg_image", "") or "")
        self._image.setFixedWidth(148)
        select, clear = _image_buttons(self._image, lambda: None)
        image_box = QWidget()
        image_lay = QHBoxLayout(image_box)
        image_lay.setContentsMargins(0, 0, 0, 0)
        image_lay.setSpacing(6)
        image_lay.addWidget(self._image)
        image_lay.addWidget(select)
        image_lay.addWidget(clear)
        self._pair(t("row_subwin_image"), image_box)

        for box in (self._type, self._lang, self._font, self._align, self._entry, self._exit):
            box.setFixedWidth(200)
        for box in (self._size, self._opacity, self._outline_width, self._duration):
            box.setFixedWidth(120)

        title = StrongBodyLabel(t("subwin_edit_line"))
        self.viewLayout.addWidget(title)
        self.viewLayout.addWidget(scroll)
        scroll.setFixedHeight(min(body.sizeHint().height() + 2, 620))
        self._sync_lang()

    def _group(self, text, first=False):
        if not first:
            self._form.addSpacing(6)
        self._form.addWidget(StrongBodyLabel(text))

    def _pair(self, label, control):
        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 1, 0, 1)
        lay.setSpacing(12)
        name = BodyLabel(label)
        name.setMinimumWidth(108)
        lay.addWidget(name)
        lay.addStretch(1)
        lay.addWidget(control, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._form.addWidget(row)
        return row

    def _sync_lang(self, *_):
        self._lang_row.setVisible(self._type.currentData() == "translation")

    def _on_color(self, color):
        self._color_hex = color.name()

    def _on_outline_color(self, color):
        self._outline_hex = color.name()

    def _on_opacity(self, value):
        self._opacity_raw = round(value / 100 * 255)

    def get_config(self) -> dict:
        kind = self._type.currentData() or self._cfg.get("type", "original")
        cfg = {
            **self._cfg,
            "type": kind,
            "enabled": self._enabled.isChecked(),
            "font_family": self._font.currentText() or self._cfg.get("font_family", "Microsoft YaHei UI"),
            "font_size": self._size.value(),
            "color": self._color_hex,
            "opacity": self._opacity_raw,
            "align": self._align.currentData() or self._cfg.get("align", "center"),
            "outline_enabled": self._outline.isChecked(),
            "outline_color": self._outline_hex,
            "outline_width": self._outline_width.value(),
            "bg_image": self._image.text(),
            "entry_animation": self._entry.currentData() or self._cfg.get("entry_animation", "none"),
            "exit_animation": self._exit.currentData() or self._cfg.get("exit_animation", "none"),
            "animation_duration": self._duration.value(),
        }
        if kind == "translation":
            cfg["lang"] = self._lang.currentData() or self._cfg.get("lang", "zh")
        return cfg


class SubtitleSettingsWidget(QWidget):
    """Subtitle settings body. Drop into a ui_kit.Page; it does not scroll itself."""

    settings_changed = Signal(dict)

    def __init__(self, current_settings=None, parent=None):
        super().__init__(parent)
        self._settings = _adopt(current_settings)
        self._pos_set = _has_position(current_settings)
        self._loading = True
        self._editing = False
        self._line_rows = {}
        self._bg_color_hex = "#000000"
        self._bg_opacity_raw = 0
        self._debounce_timer = QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.setInterval(200)
        self._debounce_timer.timeout.connect(self._emit_settings)
        self._build_ui()
        self._apply_widgets()
        self._loading = False

    def update_settings(self, settings: dict):
        self._debounce_timer.stop()
        self._settings = _adopt(settings)
        self._pos_set = _has_position(settings)
        self._loading = True
        self._apply_widgets()
        self._loading = False

    def get_settings(self) -> dict:
        self._emit_settings()
        return dict(self._settings)

    def _build_ui(self):
        self._lay = QVBoxLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(4)

        self._section(t("sec_subwin_window"))
        self._width = _spin(200, 3840, " px")
        self._width.setSingleStep(10)
        self._width.valueChanged.connect(self._on_change)
        self._lay.addWidget(Row(t("row_subwin_width"), None, self._width))

        self._spacing = _spin(0, 40, " px")
        self._spacing.valueChanged.connect(self._on_change)
        self._lay.addWidget(Row(t("row_subwin_spacing"), None, self._spacing))

        self._x = _spin(-32000, 32000)
        self._y = _spin(-32000, 32000)
        self._x.setPrefix("X ")
        self._y.setPrefix("Y ")
        self._x.setFixedWidth(168)
        self._y.setFixedWidth(168)
        self._x.valueChanged.connect(self._on_pos)
        self._y.valueChanged.connect(self._on_pos)
        pos = Row(t("row_subwin_pos"), None, self._x)
        pos.add(self._y)
        self._lay.addWidget(pos)

        self._opacity_slider = Slider(Qt.Orientation.Horizontal)
        self._opacity_slider.setRange(0, 100)
        self._opacity_slider.setFixedWidth(220)
        self._opacity_label = BodyLabel("0%")
        self._opacity_label.setFixedWidth(44)
        self._opacity_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._opacity_slider.valueChanged.connect(self._on_opacity)
        opacity_box = QWidget()
        opacity_lay = QHBoxLayout(opacity_box)
        opacity_lay.setContentsMargins(0, 0, 0, 0)
        opacity_lay.setSpacing(10)
        opacity_lay.addWidget(self._opacity_slider)
        opacity_lay.addWidget(self._opacity_label)
        self._opacity_row = Row(t("row_subwin_opacity"), None, opacity_box)
        self._lay.addWidget(self._opacity_row)

        self._auto_hide = _spin(0, 120, " s")
        self._auto_hide.setSpecialValueText(t("subwin_off"))
        self._auto_hide.valueChanged.connect(self._on_change)
        self._lay.addWidget(Row(t("row_subwin_autohide"), None, self._auto_hide))

        self._hide_anim = combo(_labeled(_HIDE_ANIMS), "fade", 160)
        self._hide_anim.currentIndexChanged.connect(self._on_change)
        self._lay.addWidget(Row(t("row_subwin_hide_anim"), None, self._hide_anim))

        self._hide_dur = _spin(50, 3000, " ms")
        self._hide_dur.valueChanged.connect(self._on_change)
        self._lay.addWidget(Row(t("row_subwin_hide_ms"), None, self._hide_dur))

        self._click = switch()
        self._click.checkedChanged.connect(self._on_change)
        self._lay.addWidget(Row(t("row_subwin_click"), t("desc_subwin_click"), self._click))

        self._bg_color = _color_button("#000000", t("row_subwin_bg"))
        self._bg_color.colorChanged.connect(self._on_bg_color)
        self._bg_row = Row(t("row_subwin_bg"), None, self._bg_color)
        self._lay.addWidget(self._bg_row)

        self._radius = _spin(0, 30, " px")
        self._radius.valueChanged.connect(self._on_change)
        self._lay.addWidget(Row(t("row_subwin_radius"), None, self._radius))

        self._image = LineEdit()
        self._image.setReadOnly(True)
        self._image.setMinimumWidth(120)
        self._image.setMaximumWidth(260)
        select, clear = _image_buttons(self._image, self._on_image)
        image_row = Row(t("row_subwin_image"), None, self._image)
        image_row.add(select)
        image_row.add(clear)
        self._lay.addWidget(image_row)

        reset = PushButton(FIF.SYNC, t("subwin_reset"))
        reset.clicked.connect(self._on_reset)
        self._lay.addWidget(_button_bar(reset, top=8))

        self._section(t("sec_subwin_lines"))
        self._lines_box = QWidget()
        self._lines_lay = QVBoxLayout(self._lines_box)
        self._lines_lay.setContentsMargins(0, 0, 0, 0)
        self._lines_lay.setSpacing(4)
        self._lay.addWidget(self._lines_box)
        add = PrimaryPushButton(FIF.ADD, t("btn_add"))
        add.clicked.connect(self._add_line)
        self._lay.addWidget(_button_bar(add, top=6))

        self._section(t("sec_obs"))
        self._obs_enabled = switch()
        self._obs_enabled.checkedChanged.connect(self._on_change)
        self._obs_enable_row = Row(t("row_obs_enable"), t("desc_obs_stopped"), self._obs_enabled)
        self._lay.addWidget(self._obs_enable_row)

        self._obs_port = _spin(1, 65535)
        self._obs_port.setValue(7355)
        self._obs_port.valueChanged.connect(self._on_change)
        self._lay.addWidget(Row(t("row_obs_port"), None, self._obs_port))

        self._obs_lan = switch()
        self._obs_lan.checkedChanged.connect(self._on_change)
        self._lay.addWidget(Row(t("row_obs_lan"), t("desc_obs_lan"), self._obs_lan))

        copy_url = PushButton(FIF.COPY, t("btn_obs_copy"))
        copy_url.clicked.connect(self._copy_obs_url)
        open_browser = PushButton(FIF.LINK, t("btn_obs_open"))
        open_browser.clicked.connect(self._open_obs_url)
        url_row = Row(t("row_obs_url"), None, copy_url)
        url_row.add(open_browser)
        self._lay.addWidget(url_row)

        self._obs_css = PlainTextEdit()
        self._obs_css.setFixedHeight(96)
        self._obs_css.setMinimumWidth(240)
        self._obs_css.textChanged.connect(self._on_change)
        self._lay.addWidget(Row(t("row_obs_css"), None, self._obs_css))
        self._obs_url = ""

    def _section(self, text):
        self._lay.addSpacing(14)
        self._lay.addWidget(StrongBodyLabel(text))
        self._lay.addSpacing(2)

    def _apply_widgets(self):
        s = self._settings
        self._width.setValue(_as_int(s.get("window_width", 1000), 1000))
        self._spacing.setValue(_as_int(s.get("line_spacing", 8), 8))
        self._x.setValue(_as_int(s.get("window_x", 100), 100))
        self._y.setValue(_as_int(s.get("window_y", 100), 100))
        self._bg_color_hex = s.get("bg_color", "#000000") or "#000000"
        self._bg_color.setColor(QColor(self._bg_color_hex))
        # Keep the 0-255 value so percent rounding does not change untouched settings.
        self._bg_opacity_raw = _as_int(s.get("bg_opacity", 0), 0)
        percent = round(self._bg_opacity_raw / 255 * 100)
        self._opacity_slider.setValue(percent)
        self._opacity_label.setText(f"{percent}%")
        self._radius.setValue(_as_int(s.get("border_radius", 8), 8))
        self._image.setText(s.get("bg_image", "") or "")
        self._auto_hide.setValue(_as_int(s.get("auto_hide_timeout", 0), 0))
        _set_combo(self._hide_anim, s.get("auto_hide_animation", "fade"))
        self._hide_dur.setValue(_as_int(s.get("auto_hide_duration", 300), 300))
        self._click.setChecked(bool(s.get("click_through", False)))
        self._obs_enabled.setChecked(bool(s.get("obs_enabled", False)))
        self._obs_port.setValue(_as_int(s.get("obs_port", 7355), 7355))
        self._obs_lan.setChecked(bool(s.get("obs_lan", False)))
        self._obs_css.setPlainText(s.get("obs_css") or "")
        self._sync_bg()
        self._refresh_lines()

    def _sync_bg(self):
        plain = not self._image.text().strip()
        self._bg_row.setEnabled(plain)
        self._opacity_row.setEnabled(plain)

    def _on_image(self):
        self._sync_bg()
        self._on_change()

    def _on_bg_color(self, color):
        if self._loading:
            return
        self._bg_color_hex = color.name()
        self._schedule_emit()

    def _on_opacity(self, value):
        self._opacity_label.setText(f"{value}%")
        if self._loading:
            return
        self._bg_opacity_raw = round(value / 100 * 255)
        self._schedule_emit()

    def _on_pos(self, *_):
        if self._loading:
            return
        self._pos_set = True
        self._schedule_emit()

    def _on_change(self, *_):
        if self._loading:
            return
        self._schedule_emit()

    def _on_reset(self):
        box = MessageBox(t("subwin_reset"), t("subwin_reset_confirm"), self.window())
        if not box.exec():
            return
        self.update_settings(dict(DEFAULT_SUBTITLE_WIN_SETTINGS))
        self._schedule_emit()

    def _refresh_lines(self):
        self._line_rows.clear()
        while self._lines_lay.count():
            item = self._lines_lay.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        lines = self._settings.get("lines") or []
        for index, cfg in enumerate(lines):
            self._lines_lay.addWidget(self._line_card(index, cfg, len(lines)))

    def _line_card(self, index, cfg, count):
        if cfg.get("type") == "translation":
            title = f"{t('subwin_translation')} | {cfg.get('lang', 'zh')}"
        else:
            title = t("subwin_original")
        align_key = {"left": "subwin_align_left", "right": "subwin_align_right"}.get(
            cfg.get("align"), "subwin_align_center"
        )
        head = f"{cfg.get('font_family', '')}  {cfg.get('font_size', 24)} pt | {t(align_key)}"
        tail = [str(cfg.get("color", "#FFFFFF"))]
        if cfg.get("outline_enabled", True):
            tail.append(t("subwin_outline"))
        entry = cfg.get("entry_animation", "none")
        if entry and entry != "none":
            tail.append(t(dict(_ANIMATIONS).get(entry, entry)))
        row = Row(title, head + "\n" + " | ".join(tail))
        row.installEventFilter(self)
        self._line_rows[row] = index

        switch = _bare_switch(cfg.get("enabled", True))
        switch.setToolTip(t("row_subwin_enabled"))
        switch.checkedChanged.connect(lambda on, i=index: self._set_enabled(i, on))
        edit = PushButton(FIF.EDIT, t("btn_edit"))
        edit.setObjectName(f"line-edit-{index}")
        edit.clicked.connect(lambda _=False, i=index: self._edit_line(i))
        up = TransparentToolButton(FIF.UP)
        up.setToolTip(t("tip_move_up"))
        up.setEnabled(index > 0)
        up.clicked.connect(lambda _=False, i=index: self._move_line(i, -1))
        down = TransparentToolButton(FIF.DOWN)
        down.setToolTip(t("tip_move_down"))
        down.setEnabled(index < count - 1)
        down.clicked.connect(lambda _=False, i=index: self._move_line(i, 1))
        remove = TransparentToolButton(FIF.DELETE)
        remove.setToolTip(t("btn_remove"))
        remove.setEnabled(count > 1)
        remove.clicked.connect(lambda _=False, i=index: self._remove_line(i))
        row.add(switch)
        row.add(edit)
        row.add(up)
        row.add(down)
        row.add(remove)
        return row

    def eventFilter(self, obj, event):
        index = self._line_rows.get(obj)
        if index is not None and event.type() == QEvent.Type.MouseButtonDblClick:
            self._edit_line(index)
            return True
        return super().eventFilter(obj, event)

    def _set_enabled(self, index, on):
        if self._loading:
            return
        lines = [dict(line) for line in self._settings.get("lines", [])]
        if not 0 <= index < len(lines):
            return
        if bool(lines[index].get("enabled", True)) == bool(on):
            return
        lines[index]["enabled"] = bool(on)
        self._settings["lines"] = lines
        self._refresh_lines()
        self._schedule_emit()

    def _edit_line(self, index):
        if self._editing:
            return
        lines = self._settings.get("lines", [])
        if not 0 <= index < len(lines):
            return
        self._editing = True
        try:
            dialog = LineEditDialog(lines[index], self.window())
            if not dialog.exec():
                return
            updated = [dict(line) for line in lines]
            updated[index] = dialog.get_config()
            self._settings["lines"] = updated
            self._refresh_lines()
            self._schedule_emit()
        finally:
            self._editing = False

    def _add_line(self):
        dialog = LineEditDialog(dict(_NEW_LINE), self.window())
        if not dialog.exec():
            return
        lines = [dict(line) for line in self._settings.get("lines", [])]
        lines.append(dialog.get_config())
        self._settings["lines"] = lines
        self._refresh_lines()
        self._schedule_emit()

    def _remove_line(self, index):
        lines = [dict(line) for line in self._settings.get("lines", [])]
        if len(lines) <= 1 or not 0 <= index < len(lines):
            return
        lines.pop(index)
        self._settings["lines"] = lines
        self._refresh_lines()
        self._schedule_emit()

    def _move_line(self, index, delta):
        lines = [dict(line) for line in self._settings.get("lines", [])]
        other = index + delta
        if other < 0 or other >= len(lines):
            return
        lines[index], lines[other] = lines[other], lines[index]
        self._settings["lines"] = lines
        self._refresh_lines()
        self._schedule_emit()

    def _schedule_emit(self):
        self._debounce_timer.start()

    def _collect(self):
        data = {
            "line_spacing": self._spacing.value(),
            "window_width": self._width.value(),
            "bg_color": self._bg_color_hex,
            "bg_opacity": int(self._bg_opacity_raw),
            "border_radius": self._radius.value(),
            "bg_image": self._image.text(),
            "auto_hide_timeout": self._auto_hide.value(),
            "auto_hide_animation": self._hide_anim.currentData() or "fade",
            "auto_hide_duration": self._hide_dur.value(),
            "click_through": self._click.isChecked(),
            "obs_enabled": self._obs_enabled.isChecked(),
            "obs_port": self._obs_port.value(),
            "obs_lan": self._obs_lan.isChecked(),
            "obs_css": self._obs_css.toPlainText(),
            "lines": self._settings.get("lines", []),
        }
        if self._pos_set:
            data["window_x"] = self._x.value()
            data["window_y"] = self._y.value()
        return data

    def _emit_settings(self):
        self._debounce_timer.stop()
        self._settings.update(self._collect())
        self.settings_changed.emit(self._settings)

    def set_obs_status(self, status, url="", port=0):
        self._obs_url = url or ""
        port = port or self._obs_port.value()
        if status == "running" and url:
            text = t("desc_obs_running").format(url=url)
        elif status == "port_in_use":
            text = t("desc_obs_port_busy").format(port=port)
        elif status == "error":
            text = t("desc_obs_error")
        else:
            text = t("desc_obs_stopped")
        self._obs_enable_row.set_desc(text)

    def _obs_target_url(self):
        if self._obs_url:
            return self._obs_url
        return f"http://127.0.0.1:{self._obs_port.value()}/"

    def _copy_obs_url(self):
        QApplication.clipboard().setText(self._obs_target_url())

    def _open_obs_url(self):
        QDesktopServices.openUrl(QUrl(self._obs_target_url()))


class SubtitleSettingsDialog(QDialog):
    """Standalone dialog wrapper for SubtitleSettingsWidget."""

    settings_changed = Signal(dict)

    def __init__(self, current_settings=None, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._widget = SubtitleSettingsWidget(current_settings, self)
        self._widget.settings_changed.connect(self.settings_changed.emit)
        layout.addWidget(make_scroll_area(self._widget))
        self.setWindowTitle(t("subwin_settings"))
        self.setMinimumSize(520, 400)
        self.resize(560, min(640, available_screen_height(self)))

    def get_settings(self) -> dict:
        return self._widget.get_settings()
