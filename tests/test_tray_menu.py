import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QSystemTrayIcon

from i18n import COMMON_LANG_CODES, LANGUAGES, t
from subtitle_overlay import OPTIONS, SubtitleOverlay
from tray_menu import TrayIcon

MODELS = [{"name": "A"}, {"name": "B", "model": "b"}, {"model": "only-id"}]


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def tray(qapp):
    w = TrayIcon()
    yield w
    w.deleteLater()


def entries(menu):
    out = []
    for i in range(menu.view.count()):
        item = menu.view.item(i)
        if item.data(Qt.ItemDataRole.DecorationRole) == "seperator":
            out.append("-")
            continue
        obj = item.data(Qt.ItemDataRole.UserRole)
        out.append(obj.title() + " >" if hasattr(obj, "menuActions") else obj.text())
    return out


def submenu(tray, title):
    return next(s for s in tray.menu._subMenus if s.title() == title)


def action(menu, text):
    return next(a for a in menu.menuActions() if a.text() == text)


def checked(menu):
    return [a.text() for a in menu.menuActions() if a.isChecked()]


def record(signal):
    seen = []
    signal.connect(lambda *a: seen.append(a[0] if len(a) == 1 else a))
    return seen


def test_top_level_structure(tray):
    assert entries(tray.menu) == [
        t("tray_menu_overlay"), t("subwin_show"), t("tray_pause"), "-",
        t("tray_menu_asr_lang") + " >", t("tray_menu_target_lang") + " >", t("tray_menu_model") + " >", "-",
        t("tray_window_options") + " >", t("export_menu") + " >", "-",
        t("settings"), t("tray_log"), "-",
        t("quit"),
    ]
    assert tray.contextMenu() is tray.menu
    assert type(tray.menu).__name__ == "CheckableSystemTrayMenu"


def test_default_item_is_first_and_bold(tray):
    first = tray.menu.view.item(0)
    assert first.data(Qt.ItemDataRole.UserRole).text() == t("tray_menu_overlay")
    assert first.font().weight() >= QFont.Weight.DemiBold
    assert all(tray.menu.view.item(i).font().weight() < QFont.Weight.DemiBold
               for i in range(1, tray.menu.view.count()))


def test_labels_avoid_special_symbols(tray):
    menus = [tray.menu, *tray.menu._subMenus]
    texts = [a.text() for m in menus for a in m.menuActions()] + [m.title() for m in tray.menu._subMenus]
    for ch in "…→✓✔•▶":
        assert not any(ch in s for s in texts)


def test_toggle_items_emit_and_setters_do_not(tray):
    overlay_seen = record(tray.overlay_toggled)
    pause_seen = record(tray.pause_toggled)
    sub_seen = record(tray.subtitle_toggled)
    tray.set_overlay_visible(False)
    tray.set_paused(True)
    tray.set_subtitle_visible(True)
    assert overlay_seen == pause_seen == sub_seen == []
    assert checked(tray.menu) == [t("subwin_show"), t("tray_pause")]
    action(tray.menu, t("tray_menu_overlay")).trigger()
    action(tray.menu, t("tray_pause")).trigger()
    action(tray.menu, t("subwin_show")).trigger()
    assert overlay_seen == [True] and pause_seen == [False] and sub_seen == [False]


def test_left_click_refreshes_then_toggles_overlay(tray):
    order = []
    tray.refresh_requested.connect(lambda: order.append("refresh"))
    tray.overlay_toggled.connect(lambda v: order.append(("overlay", v)))
    tray._on_activated(QSystemTrayIcon.ActivationReason.Trigger)
    assert order == ["refresh", ("overlay", False)]
    tray._on_activated(QSystemTrayIcon.ActivationReason.DoubleClick)
    tray._on_activated(QSystemTrayIcon.ActivationReason.Context)
    assert order == ["refresh", ("overlay", False)]


def test_menu_show_requests_refresh(tray):
    seen = record(tray.refresh_requested)
    tray.menu.aboutToShow.emit()
    assert len(seen) == 1


def test_language_menus(tray):
    src = submenu(tray, t("tray_menu_asr_lang"))
    tgt = submenu(tray, t("tray_menu_target_lang"))
    codes = [c for c, _ in LANGUAGES]
    assert len(src.menuActions()) == len(codes)
    assert len(tgt.menuActions()) == len(codes) - 1
    assert src.menuActions()[0].text() == t("asr_lang_auto")
    n_common = len([c for c in codes if c in COMMON_LANG_CODES])
    assert entries(src)[n_common] == "-" and entries(src).count("-") == 1
    assert entries(tgt)[n_common - 1] == "-" and entries(tgt).count("-") == 1
    assert "(ja)" in tgt.menuActions()[0].text()

    tray.set_target_language("ja")
    tray.set_target_language("zh")
    tray.set_source_language("auto")
    tray.set_target_language("xx")
    assert checked(tgt) == ["中文 (zh)"]
    assert checked(src) == [t("asr_lang_auto")]

    tgt_seen = record(tray.target_language_selected)
    src_seen = record(tray.source_language_selected)
    action(tgt, "English (en)").trigger()
    action(src, "日本語 (ja)").trigger()
    action(src, "日本語 (ja)").trigger()
    assert tgt_seen == ["en"] and src_seen == ["ja", "ja"]
    assert checked(tgt) == ["English (en)"] and checked(src) == ["日本語 (ja)"]


def test_models_rebuild_and_select(tray):
    menu = submenu(tray, t("tray_menu_model"))
    placeholder = menu.menuActions()
    assert [a.text() for a in placeholder] == [t("tray_no_models")]
    assert not placeholder[0].isEnabled()

    tray.set_models(MODELS, 1)
    assert [a.text() for a in menu.menuActions()] == ["A", "B", "only-id"]
    assert checked(menu) == ["B"]
    before = menu.menuActions()
    tray.set_models(MODELS, 1)
    assert menu.menuActions() == before

    seen = record(tray.model_selected)
    action(menu, "only-id").trigger()
    assert seen == [2] and checked(menu) == ["only-id"]
    tray.set_models(MODELS[:1], 0)
    assert [a.text() for a in menu.menuActions()] == ["A"] and checked(menu) == ["A"]
    tray.set_models([], 0)
    assert [a.text() for a in menu.menuActions()] == [t("tray_no_models")]


def test_window_options_and_export(tray):
    opts = submenu(tray, t("tray_window_options"))
    assert entries(opts)[-2:] == ["-", t("subwin_click_through_tray")]
    opt_seen = record(tray.option_toggled)
    ct_seen = record(tray.subtitle_click_through_toggled)
    tray.set_option("taskbar", True)
    tray.set_option("bogus", True)
    tray.set_subtitle_click_through(True)
    assert opt_seen == [] and ct_seen == []
    assert checked(opts) == [t("taskbar"), t("subwin_click_through_tray")]
    action(opts, t("click_through")).trigger()
    action(opts, t("subwin_click_through_tray")).trigger()
    assert opt_seen == [("click_through", True)] and ct_seen == [False]

    export = submenu(tray, t("export_menu"))
    modes = record(tray.export_requested)
    for a in export.menuActions():
        a.trigger()
    assert modes == ["translation", "original", "both"]


def test_plain_actions(tray):
    seen = []
    tray.settings_requested.connect(lambda: seen.append("settings"))
    tray.log_requested.connect(lambda: seen.append("log"))
    tray.quit_requested.connect(lambda: seen.append("quit"))
    for key in ("settings", "tray_log", "quit"):
        action(tray.menu, t(key)).trigger()
    assert seen == ["settings", "log", "quit"]


def test_bind_overlay_syncs_both_ways(tray):
    ov = SubtitleOverlay()
    try:
        ov.set_option("click_through", True)
        tray.bind_overlay(ov)
        opts = submenu(tray, t("tray_window_options"))
        state = {name: ov.option(name) for name in OPTIONS}
        assert {name: tray._options[name].isChecked() for name in OPTIONS} == state

        ov.set_option("topmost", False)
        assert not tray._options["topmost"].isChecked()
        action(opts, t("auto_scroll")).trigger()
        assert ov.option("auto_scroll") is False
        assert not tray._options["auto_scroll"].isChecked()

        ov._pick_target("ko")
        ov._pick_source("en")
        assert checked(submenu(tray, t("tray_menu_target_lang"))) == ["한국어 (ko)"]
        assert checked(submenu(tray, t("tray_menu_asr_lang"))) == ["English (en)"]
    finally:
        ov.set_option("click_through", False)
        ov.close()
        ov.deleteLater()


def test_menu_follows_app_theme(tray):
    from qfluentwidgets import Theme, qconfig, setTheme

    original = qconfig.theme
    try:
        setTheme(Theme.LIGHT)
        light = tray.menu.styleSheet()
        sub_light = submenu(tray, t("export_menu")).styleSheet()
        setTheme(Theme.DARK)
        assert tray.menu.styleSheet() != light
        assert submenu(tray, t("export_menu")).styleSheet() != sub_light
    finally:
        setTheme(original)


def test_menu_stays_inside_the_work_area(tray, monkeypatch):
    from PySide6.QtCore import QPoint, QRect

    import tray_menu

    class _Screen:
        def availableGeometry(self):
            return QRect(0, 0, 1000, 700)

    monkeypatch.setattr(tray_menu.QGuiApplication, "screenAt", staticmethod(lambda _pos: _Screen()))
    tray.menu.adjustSize()
    tray.menu.move(QPoint(950, 690))
    tray.menu.show()
    geo = tray.menu.geometry()
    tray.menu.hide()
    assert QRect(0, 0, 1000, 700).contains(geo)
