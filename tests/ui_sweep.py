"""Exercise every visible control of the panel, overlay and subtitle window.

Run directly (a native crash kills the process, so it is not collected by pytest):
    QT_QPA_PLATFORM=offscreen python tests/ui_sweep.py
Dialogs are cancelled, downloads, deletions and external launches are recorded
instead of run. Exits non-zero when any Python exception or error log appears.
"""

import faulthandler
import logging
import os
import sys
import threading
import time
import traceback
from pathlib import Path

faulthandler.enable()
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QElapsedTimer  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QAbstractButton,
    QAbstractSlider,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QLineEdit,
    QMessageBox,
    QScrollBar,
    QWidget,
)

app = QApplication([])

problems = []
events = []


def _hook(kind):
    def hook(*args):
        exc = args[0] if kind == "thread" else args
        if kind == "thread":
            text = "".join(traceback.format_exception(exc.exc_type, exc.exc_value, exc.exc_traceback))
        else:
            text = "".join(traceback.format_exception(*exc))
        problems.append(f"[{kind} exception] {text}")
        sys.stderr.write(text)
    return hook


sys.excepthook = _hook("slot")
threading.excepthook = _hook("thread")


class _Errors(logging.Handler):
    def emit(self, record):
        if record.levelno >= logging.ERROR:
            problems.append(f"[log {record.name}] {record.getMessage()}")


logging.getLogger().addHandler(_Errors())
logging.getLogger("LiveTranslate").setLevel(logging.INFO)


def record(name):
    def fn(*args, **kwargs):
        events.append(name)
        return None
    return fn


QDialog.exec = lambda self, *a: (events.append(f"dialog {type(self).__name__}"), 0)[1]
QDialog.open = lambda self, *a: events.append(f"dialog {type(self).__name__}")
QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: ("", ""))
QFileDialog.getOpenFileName = staticmethod(lambda *a, **k: ("", ""))
QFileDialog.getExistingDirectory = staticmethod(lambda *a, **k: "")
for name in ("information", "warning", "critical", "question"):
    setattr(QMessageBox, name, staticmethod(lambda *a, n=name, **k: events.append(f"qmessagebox {n}") or 0))
os.startfile = record("startfile")

from PySide6.QtGui import QDesktopServices  # noqa: E402

QDesktopServices.openUrl = staticmethod(record("openUrl"))

import asr_runtime  # noqa: E402
import control_panel  # noqa: E402
import dialogs  # noqa: E402
import local_mt  # noqa: E402
import main  # noqa: E402
import model_manager  # noqa: E402
import theme  # noqa: E402
import frame_clock  # noqa: E402

for mod in (control_panel, dialogs, model_manager, main):
    for fn in ("download_asr", "download_silero", "delete_storage_entry", "_save_settings"):
        if hasattr(mod, fn):
            setattr(mod, fn, record(fn))
local_mt.install = record("local_mt.install")
local_mt.LocalServer.start = record("LocalServer.start")
local_mt.LocalServer.base_url = property(lambda self: "http://127.0.0.1:9/v1")
asr_runtime.install = record("asr_runtime.install")
dialogs.ModelDownloadDialog._start_download = record("ModelDownloadDialog._start_download")
control_panel.uninstaller = lambda: None
control_panel._load_saved_settings = lambda: None
import tempfile  # noqa: E402

_scratch = tempfile.TemporaryDirectory(dir=ROOT / ".tmp" if (ROOT / ".tmp").is_dir() else None, ignore_cleanup_errors=True)
main.transcripts_dir = lambda: Path(_scratch.name)
control_panel.transcripts_dir = main.transcripts_dir

theme.apply_app_font("")
theme.apply_app_theme({})
frame_clock.install()


def settle(ms=60):
    timer = QElapsedTimer()
    timer.start()
    while timer.elapsed() < ms:
        app.processEvents()
        time.sleep(0.002)


def alive(w):
    try:
        w.objectName()
        return True
    except RuntimeError:
        return False


def label(w):
    try:
        text = w.text() if hasattr(w, "text") and callable(w.text) else ""
    except Exception:
        text = ""
    return f"{type(w).__name__}({text!r})"


def sweep(root: QWidget, where: str, skip=()):
    widgets = [w for w in root.findChildren(QWidget) if alive(w)]
    done = 0
    for w in widgets:
        if not alive(w) or not w.isVisibleTo(root) or not w.isEnabled():
            continue
        if any(isinstance(w, s) for s in skip):
            continue
        name = f"{where}: {label(w)}"
        before = len(problems)
        try:
            if isinstance(w, QComboBox) or all(hasattr(w, n) for n in ("setCurrentIndex", "currentIndex", "count", "addItem")):
                original = w.currentIndex()
                for i in range(w.count()):
                    if not alive(w):
                        break
                    w.setCurrentIndex(i)
                    settle(30)
                if alive(w):
                    w.setCurrentIndex(original)
            elif isinstance(w, QAbstractSpinBox) and hasattr(w, "setValue"):
                original = w.value()
                for v in (w.minimum(), w.maximum(), original):
                    if alive(w):
                        w.setValue(v)
                        w.editingFinished.emit()
                        settle(20)
            elif isinstance(w, QAbstractSlider) and not isinstance(w, QScrollBar):
                original = w.value()
                for v in (w.minimum(), w.maximum(), original):
                    if alive(w):
                        w.setValue(v)
                        settle(20)
            elif isinstance(w, QLineEdit) and not w.isReadOnly():
                original = w.text()
                w.setText("sweep test")
                w.editingFinished.emit()
                settle(20)
                if alive(w):
                    w.setText(original)
                    w.editingFinished.emit()
            elif isinstance(w, QAbstractButton):
                if w.isCheckable():
                    w.click()
                    settle(40)
                    if alive(w):
                        w.click()
                else:
                    w.click()
                settle(60)
                for popup in QApplication.topLevelWidgets():
                    if alive(popup) and popup.isVisible() and type(popup).__name__ in ("RoundMenu", "CheckableMenu"):
                        popup.close()
            else:
                continue
        except Exception:
            problems.append(f"[sweep] {name}\n{traceback.format_exc()}")
        done += 1
        if len(problems) > before:
            problems[before] = f"while operating {name}\n" + problems[before]
    return done


def sweep_menu(menu, where):
    count = 0
    for sub in list(getattr(menu, "_subMenus", [])):
        count += sweep_menu(sub, f"{where} > {sub.title()}")
    for action in list(menu.actions()):
        sub = action.menu()
        if sub is not None:
            count += sweep_menu(sub, f"{where} > {action.text()}")
            continue
        if action.isSeparator() or not action.isEnabled():
            continue
        before = len(problems)
        try:
            action.trigger()
            settle(40)
        except Exception:
            problems.append(f"[menu] {where} > {action.text()}\n{traceback.format_exc()}")
        if len(problems) > before:
            problems[before] = f"while triggering {where} > {action.text()}\n" + problems[before]
        count += 1
    return count


def open_menus():
    return [w for w in QApplication.topLevelWidgets() if alive(w) and w.isVisible() and "Menu" in type(w).__name__]


def sweep_popup_menus(where):
    count = 0
    for menu in open_menus():
        count += sweep_menu(menu, where)
        if alive(menu):
            menu.close()
    return count


MODELS = [
    {"name": "A", "api_base": "http://127.0.0.1:9/v1", "api_key": "k", "model": "a"},
    {"name": "B", "api_base": "http://127.0.0.1:9/v1", "api_key": "k", "model": "b", "streaming": False, "json_response": True},
    {**local_mt.model_entry("hy-mt3-1.8b"), "name": "Local"},
]

VARIANTS = {
    "default": {"asr_engine": "sherpa", "vad_mode": "silero", "theme_mode": "system"},
    "whisper": {
        "asr_engine": "whisper", "vad_mode": "energy", "silence_mode": "fixed", "theme_mode": "dark",
        "subtitle_stability": "stable", "incremental_asr": False, "asr_stabilization": "legacy",
        "style": {"scheme": "custom", "overlay_mode": "light"}, "hub": "hf",
    },
    "remote": {"asr_engine": "remote-whisper", "vad_mode": "disabled", "theme_mode": "light", "active_model": 1},
}


def run_variant(name, extra):
    from qframelesswindow import TitleBarButton
    from subtitle_overlay import SubtitleOverlay
    from subtitle_window import SubtitleWindow

    config = main.load_config()
    saved = {
        "hub": "ms", "asr_device": "cpu", "asr_language": "ja", "target_language": "zh",
        "models": MODELS, "active_model": 0, "subtitle_mode": {"enabled": True}, **extra,
    }
    theme.apply_app_theme(saved)
    live = main.LiveTranslateApp(config)
    live._switch_asr_engine = record("switch_asr_engine")
    overlay = SubtitleOverlay()
    subwin = SubtitleWindow()
    panel = control_panel.ControlPanel(config, saved_settings=saved)
    live.set_overlay(overlay)
    live.set_subtitle_window(subwin)
    live.set_panel(panel)
    overlay.set_models(MODELS, saved.get("active_model", 0))
    if "style" in extra:
        overlay.apply_style(extra["style"])
    for i, (src, tl) in enumerate((("こんにちは。", "你好。"), ("元気ですか？", "你好吗？"), ("エラー", "[翻译失败]"))):
        overlay.add_message(i, "00:00:0%d" % i, src, "ja", 10.0)
        overlay.update_translation(i, tl, 20.0)
    overlay.update_tentative("まだ")
    overlay.show()
    subwin.show()
    panel.show()
    settle(300)

    totals = {}
    for page, _icon, text, _pos in panel._pages:
        panel.switchTo(page)
        settle(200)
        totals[f"{name} panel/{text}"] = sweep(page, f"{name} panel/{text}", skip=(TitleBarButton,))
    totals[f"{name} overlay"] = sweep(overlay, f"{name} overlay", skip=(TitleBarButton,))
    overlay._show_chip_menu()
    settle(100)
    totals[f"{name} overlay menus"] = sweep_popup_menus(f"{name} overlay chip menu")
    overlay._show_more_menu()
    settle(100)
    totals[f"{name} overlay menus"] += sweep_popup_menus(f"{name} overlay more menu")
    from tray_menu import TrayIcon

    tray = TrayIcon()
    tray.bind_overlay(overlay)
    tray.refresh_requested.connect(lambda: tray.set_models(MODELS, saved.get("active_model", 0)))
    tray.export_requested.connect(lambda mode: overlay.export_messages(mode, parent=panel))
    tray.menu.aboutToShow.emit()
    totals[f"{name} tray menu"] = sweep_menu(tray.menu, f"{name} tray menu")
    tray.deleteLater()
    live._shutdown_obs()
    for w in (panel, overlay, subwin):
        w.close()
        w.deleteLater()
    settle(200)
    return totals


def sweep_dialogs():
    import changelog
    from qframelesswindow import TitleBarButton
    from log_window import LogWindow
    from subtitle_settings import LineEditDialog

    host = QWidget()
    host.resize(1000, 700)
    host.show()
    makers = {
        "ModelEditDialog(edit)": lambda: dialogs.ModelEditDialog(host, model_data=MODELS[1]),
        "ModelEditDialog(add)": lambda: dialogs.ModelEditDialog(host),
        "SetupWizardDialog": lambda: dialogs.SetupWizardDialog(),
        "TranslationSetupDialog": lambda: dialogs.TranslationSetupDialog(),
        "ModelDownloadDialog": lambda: dialogs.ModelDownloadDialog([{"name": "x", "type": "whisper-tiny", "estimated_bytes": 1}]),
        "_ModelLoadDialog": lambda: dialogs._ModelLoadDialog("Loading"),
        "ChangelogDialog": lambda: dialogs.ChangelogDialog("Changelog", changelog.load("zh")),
        "_LocalModelDialog": lambda: control_panel._LocalModelDialog(host),
        "_WhisperRuntimeDialog": lambda: control_panel._WhisperRuntimeDialog(host, info={}),
        "LineEditDialog": lambda: LineEditDialog({}, host),
        "LogWindow": lambda: LogWindow(),
    }
    totals = {}
    for name, make in makers.items():
        try:
            dlg = make()
        except Exception:
            problems.append(f"[dialog] constructing {name}\n{traceback.format_exc()}")
            continue
        dlg.show()
        settle(150)
        totals[f"dialog {name}"] = sweep(dlg, f"dialog {name}", skip=(TitleBarButton,))
        if alive(dlg):
            dlg.close()
            dlg.deleteLater()
        settle(100)
    host.close()
    return totals


def run():
    totals = {}
    for name, extra in VARIANTS.items():
        totals.update(run_variant(name, extra))
    totals.update(sweep_dialogs())
    for mode in ("dark", "light", "system"):
        for accent in list(theme.ACCENTS):
            theme.apply_app_theme({"theme_mode": mode, "accent_color": accent})
            settle(20)
    return totals


if __name__ == "__main__":
    started = time.time()
    totals = run()
    print("controls exercised:", sum(totals.values()))
    for key, n in totals.items():
        print(f"  {key}: {n}")
    print("events:", sorted(set(events)))
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for p in problems:
            print("-" * 60)
            print(p)
    print(f"done in {time.time() - started:.0f}s")
    sys.exit(1 if problems else 0)
