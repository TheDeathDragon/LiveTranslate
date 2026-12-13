from PySide6.QtCore import QEvent, Signal
from PySide6.QtGui import QActionGroup, QCursor, QFont, QGuiApplication
from PySide6.QtWidgets import QSystemTrayIcon

import ui_kit
from i18n import COMMON_LANG_CODES, LANGUAGES, t
from subtitle_overlay import _OPTION_LABELS, OPTIONS

EXPORT_MODES = (
    ("translation", "export_translation"),
    ("original", "export_original"),
    ("both", "export_all"),
)
_LANG_VISIBLE = 14


def lang_label(code, native):
    return t("asr_lang_auto") if code == "auto" else f"{native} ({code})"


class TrayIcon(QSystemTrayIcon):
    """Notification-area icon with a Fluent menu; a passive view that main wires to the app."""

    refresh_requested = Signal()
    overlay_toggled = Signal(bool)
    subtitle_toggled = Signal(bool)
    pause_toggled = Signal(bool)
    target_language_selected = Signal(str)
    source_language_selected = Signal(str)
    model_selected = Signal(int)
    option_toggled = Signal(str, bool)
    subtitle_click_through_toggled = Signal(bool)
    export_requested = Signal(str)
    settings_requested = Signal()
    log_requested = Signal()
    quit_requested = Signal()

    def __init__(self, icon=None, parent=None):
        super().__init__(parent)
        if icon is not None:
            self.setIcon(icon)
        self.setToolTip(t("tray_tooltip"))
        self._model_key = None
        self._model_group = None
        self.menu = self._build()
        self.menu.aboutToShow.connect(self.refresh_requested)
        self.setContextMenu(self.menu)
        self.menu.installEventFilter(self)
        self.activated.connect(self._on_activated)

    def _build(self):
        m = ui_kit.menu(radio=False, tray=True)
        add = ui_kit.menu_action
        self._overlay = add(m, t("tray_menu_overlay"), self.overlay_toggled, "CHAT", checked=True)
        self._subtitle = add(m, t("subwin_show"), self.subtitle_toggled, "FONT", checked=False)
        self._pause = add(m, t("tray_pause"), self.pause_toggled, "PAUSE", checked=False)
        m.addSeparator()
        self._source = self._lang_menu(m, t("tray_menu_asr_lang"), "MICROPHONE",
                                       self.source_language_selected, with_auto=True)
        self._target = self._lang_menu(m, t("tray_menu_target_lang"), "LANGUAGE",
                                       self.target_language_selected, with_auto=False)
        self._models = ui_kit.submenu(m, t("tray_menu_model"), "ROBOT", radio=True)
        self.set_models([], 0)
        m.addSeparator()
        opts = ui_kit.submenu(m, t("tray_window_options"), "LAYOUT", radio=False)
        self._options = {
            name: add(opts, t(_OPTION_LABELS[name]),
                      lambda v=False, n=name: self.option_toggled.emit(n, v), checked=False)
            for name in OPTIONS
        }
        opts.addSeparator()
        self._subtitle_ct = add(opts, t("subwin_click_through_tray"),
                                self.subtitle_click_through_toggled, checked=False)
        export = ui_kit.submenu(m, t("export_menu"), "SAVE")
        for mode, key in EXPORT_MODES:
            add(export, t(key), lambda _=False, md=mode: self.export_requested.emit(md))
        m.addSeparator()
        add(m, t("settings"), self.settings_requested, "SETTING")
        add(m, t("tray_log"), self.log_requested, "DOCUMENT")
        m.addSeparator()
        add(m, t("quit"), self.quit_requested, "POWER_BUTTON")
        item = self._overlay.property("item")
        font = QFont(m.view.font())
        font.setWeight(QFont.Weight.DemiBold)
        item.setFont(font)
        ui_kit.fit_submenus(m)
        return m

    def _lang_menu(self, parent, title, icon, signal, with_auto):
        sub = ui_kit.submenu(parent, title, icon, radio=True)
        group = QActionGroup(sub)
        actions = {}
        common = True
        for code, native in LANGUAGES:
            if code == "auto" and not with_auto:
                continue
            if common and code not in COMMON_LANG_CODES:
                common = False
                sub.addSeparator()
            a = ui_kit.menu_action(sub, lang_label(code, native),
                                   lambda _=False, c=code: signal.emit(c), checked=False)
            group.addAction(a)
            actions[code] = a
        sub.setMaxVisibleItems(_LANG_VISIBLE)
        return actions

    def eventFilter(self, obj, event):
        if obj is self.menu and event.type() == QEvent.Type.Show:
            self._keep_menu_off_taskbar()
        return super().eventFilter(obj, event)

    def _keep_menu_off_taskbar(self):
        # Qt anchors the popup at the cursor, which sits on the taskbar; clamp to the work area like native menus.
        screen = QGuiApplication.screenAt(QCursor.pos()) or self.menu.screen()
        if screen is None:
            return
        area, geo = screen.availableGeometry(), self.menu.geometry()
        x = max(area.left(), min(geo.x(), area.right() - geo.width() + 1))
        y = max(area.top(), min(geo.y(), area.bottom() - geo.height() + 1))
        if (x, y) != (geo.x(), geo.y()):
            self.menu.move(x, y)

    def _on_activated(self, reason):
        # Windows reports a double-click as Trigger + DoubleClick, so only Trigger acts.
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            self.refresh_requested.emit()
            self._overlay.trigger()

    def set_overlay_visible(self, visible: bool):
        self._overlay.setChecked(bool(visible))

    def set_subtitle_visible(self, visible: bool):
        self._subtitle.setChecked(bool(visible))

    def set_paused(self, paused: bool):
        self._pause.setChecked(bool(paused))

    def set_target_language(self, code: str):
        if code in self._target:
            self._target[code].setChecked(True)

    def set_source_language(self, code: str):
        if code in self._source:
            self._source[code].setChecked(True)

    def set_option(self, name: str, value: bool):
        if name in self._options:
            self._options[name].setChecked(bool(value))

    def set_subtitle_click_through(self, enabled: bool):
        self._subtitle_ct.setChecked(bool(enabled))

    def set_models(self, models, active: int):
        names = tuple(m.get("name", m.get("model", "?")) for m in models)
        key = (names, active)
        if key == self._model_key:
            return
        self._model_key = key
        old = list(self._models.menuActions())
        self._models.clear()
        for a in old:
            a.deleteLater()
        if self._model_group is not None:
            self._model_group.deleteLater()
        self._model_group = QActionGroup(self._models)
        if not names:
            ui_kit.menu_action(self._models, t("tray_no_models")).setEnabled(False)
            return
        for i, name in enumerate(names):
            a = ui_kit.menu_action(self._models, name,
                                   lambda _=False, idx=i: self.model_selected.emit(idx),
                                   checked=i == active)
            self._model_group.addAction(a)

    def bind_overlay(self, overlay):
        for name in OPTIONS:
            self.set_option(name, overlay.option(name))
        self.option_toggled.connect(overlay.set_option)
        overlay.option_toggled.connect(self.set_option)
        overlay.target_language_changed.connect(self.set_target_language)
        overlay.source_language_changed.connect(self.set_source_language)
