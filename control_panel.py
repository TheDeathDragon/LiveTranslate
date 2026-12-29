import json
import logging
import os
import threading
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase
from PySide6.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import (
    Action,
    BodyLabel,
    CaptionLabel,
    CardWidget,
    CheckBox,
    ColorPickerButton,
    ComboBox,
    DoubleSpinBox,
    FluentIcon as FIF,
    FluentWindow,
    IconWidget,
    InfoBadge,
    EditableComboBox,
    LineEdit,
    MessageBox,
    MessageBoxBase,
    ProgressBar,
    NavigationItemPosition,
    PlainTextEdit,
    PrimaryPushButton,
    PushButton,
    RoundMenu,
    Slider,
    SpinBox,
    StrongBodyLabel,
    SubtitleLabel,
    TextEdit,
    TransparentToolButton,
)

import theme
import transcript_writer
from benchmark import run_benchmark
from dialogs import ModelEditDialog, available_screen_height
from model_manager import (
    DEFAULT_FUNASR_MODEL,
    DEFAULT_SHERPA_MODEL,
    MODELS_DIR,
    _WHISPER_SIZES,
    dir_size,
    engine_available,
    format_size,
    funasr_model_options,
    funasr_supports_padding,
    delete_storage_entry,
    scan_storage,
    list_local_faster_whisper_models,
    migrate_funasr_settings,
    normalize_funasr_model_key,
    normalize_sherpa_model_key,
    resolve_custom_whisper_model,
    sherpa_model_options,
    torch_available,
)
from i18n import LANGUAGES, get_lang, t
from paths import app_version, install_root, settings_path, transcripts_dir, uninstaller
from subtitle_settings import SubtitleSettingsWidget
from ui_kit import Page, Row, SwatchRow, combo, message, muted, switch

log = logging.getLogger("LiveTranslate.Panel")

SETTINGS_FILE = settings_path()

PROMPT_KEYS = ["daily", "esports", "anime", "webid"]


def _load_saved_settings() -> dict | None:
    try:
        if SETTINGS_FILE.exists():
            data = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
            migrate_funasr_settings(data)
            log.info(f"Loaded saved settings from {SETTINGS_FILE}")
            return data
    except Exception as e:
        log.warning(f"Failed to load settings: {e}")
    return None


def _save_settings(settings: dict):
    try:
        tmp = SETTINGS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(SETTINGS_FILE)
        log.info(f"Settings saved to {SETTINGS_FILE}")
    except Exception as e:
        log.warning(f"Failed to save settings: {e}")


def _lang_items(include_auto: bool):
    items = []
    for code, native in LANGUAGES:
        if code == "auto":
            if include_auto:
                items.append((code, t("asr_lang_auto")))
            continue
        items.append((code, native))
    return items


def _font_families():
    fams = QFontDatabase.families()
    return [f for f in fams if not f.startswith("@")]


class _ModelCard(CardWidget):
    def __init__(self, panel, index: int, model: dict, active: bool):
        super().__init__()
        self.setBorderRadius(6)
        h = QHBoxLayout(self)
        h.setContentsMargins(16, 10, 8, 10)
        h.setSpacing(12)
        icon = IconWidget(FIF.ROBOT)
        icon.setFixedSize(20, 20)
        h.addWidget(icon)
        v = QVBoxLayout()
        v.setSpacing(0)
        top = QHBoxLayout()
        top.setSpacing(8)
        top.addWidget(StrongBodyLabel(model.get("name") or model.get("model", "?")))
        if active:
            top.addWidget(InfoBadge.success(t("badge_active")))
        top.addStretch(1)
        v.addLayout(top)
        base = model.get("api_base", "").split("://")[-1].rstrip("/")
        sub = QHBoxLayout()
        sub.setSpacing(14)
        sub.addWidget(muted(CaptionLabel(model.get("model", ""))))
        sub.addWidget(muted(CaptionLabel(base)))
        sub.addStretch(1)
        v.addLayout(sub)
        h.addLayout(v, 1)
        if not active:
            use = PushButton(t("btn_use"))
            use.clicked.connect(lambda: panel.set_active_model(index))
            h.addWidget(use)
        more = TransparentToolButton(FIF.MORE)
        h.addWidget(more)

        def _menu():
            m = RoundMenu(parent=self)
            m.addAction(Action(FIF.EDIT, t("menu_edit"), triggered=lambda: panel._edit_model(index)))
            m.addAction(Action(FIF.COPY, t("menu_duplicate"), triggered=lambda: panel._dup_model(index)))
            rm = Action(FIF.DELETE, t("menu_delete"), triggered=lambda: panel._remove_model(index))
            rm.setEnabled(len(panel._current_settings.get("models", [])) > 1)
            m.addAction(rm)
            m.exec(more.mapToGlobal(more.rect().bottomLeft()))

        more.clicked.connect(_menu)
        self.clicked.connect(lambda: panel._edit_model(index))


class _LocalModelDialog(MessageBoxBase):
    _progress = Signal(int, int)
    _finished = Signal(str, str)

    def __init__(self, parent=None, proxy: str = "system"):
        import local_mt

        super().__init__(parent)
        self.installed_id = None
        self._proxy = proxy
        self._cancel = threading.Event()
        self._running = False
        done = {i["id"] for i in local_mt.installed() if i.get("kind") == "model"}
        title = SubtitleLabel(t("dialog_local_model_title"))
        self._combo = ComboBox()
        for mid, spec in local_mt.MODELS.items():
            size = f"{spec['size'] / 1024 ** 3:.1f} GB"
            mark = t("local_installed") if mid in done else size
            self._combo.addItem(f"{spec['name']}  ({mark})", userData=mid)
        self._status = CaptionLabel(t("local_model_hint").format(variant=local_mt.detect_variant()))
        self._status.setWordWrap(True)
        self._bar = ProgressBar()
        self._bar.setRange(0, 1000)
        self._bar.hide()
        self.viewLayout.addWidget(title)
        self.viewLayout.addWidget(self._combo)
        self.viewLayout.addWidget(self._bar)
        self.viewLayout.addWidget(self._status)
        self.widget.setMinimumWidth(440)
        self.cancelButton.setText(t("btn_cancel"))
        self._progress.connect(self._on_progress)
        self._finished.connect(self._on_finished)
        self._done = done
        self._combo.currentIndexChanged.connect(self._sync_button)
        self._sync_button()

    def _sync_button(self):
        self.yesButton.setText(t("btn_use") if self._combo.currentData() in self._done else t("btn_install"))

    def validate(self):
        if self.installed_id:
            return True
        if not self._running:
            self._start()
        return False

    def _start(self):
        import local_mt

        mid = self._combo.currentData()
        self._running = True
        self._cancel.clear()
        self._combo.setEnabled(False)
        self.yesButton.setEnabled(False)
        self._bar.show()
        self._bar.setValue(0)
        self._status.setText(t("local_downloading"))

        def run():
            try:
                local_mt.install(
                    mid,
                    progress=lambda d, n, _s: self._progress.emit(d, n),
                    cancel=self._cancel,
                    proxy=self._proxy,
                )
                self._finished.emit(mid, "")
            except local_mt.DownloadCancelled:
                self._finished.emit("", "")
            except Exception as e:
                self._finished.emit("", str(e) or type(e).__name__)

        threading.Thread(target=run, daemon=True).start()

    def _on_progress(self, done, total):
        if total > 0:
            self._bar.setValue(int(done * 1000 / total))
            self._status.setText(f"{done / 1024 ** 2:.0f} / {total / 1024 ** 2:.0f} MB")

    def _on_finished(self, mid, error):
        self._running = False
        self._combo.setEnabled(True)
        self.yesButton.setEnabled(True)
        if mid:
            self.installed_id = mid
            self.accept()
            return
        self._bar.hide()
        self._status.setText(t("local_failed").format(error=error) if error else t("local_cancelled"))

    def reject(self):
        if self._running:
            self._cancel.set()
            return
        super().reject()


class _WhisperRuntimeDialog(MessageBoxBase):
    _progress = Signal(int, int)
    _finished = Signal(bool, str)

    def __init__(self, parent=None, proxy: str = "system", hub: str = "ms", info=None):
        import asr_runtime

        super().__init__(parent)
        self._proxy, self._hub = proxy, hub
        self._cancel = threading.Event()
        self._running = False
        self.installed = False
        info = asr_runtime.detect_nvidia() if info is None else info
        self.recommendation = rec = asr_runtime.recommend(info or None)
        self._combo = ComboBox()
        variants = [("cpu", t("whisper_rt_cpu"), ["whisper"])]
        if info and info.get("gpus"):
            variants.insert(0, ("cuda", t("whisper_rt_cuda"), ["whisper", "cuda"]))
        for key, label, packs in variants:
            size = sum(asr_runtime.pack_size(p) for p in packs if not asr_runtime.installed(p))
            self._combo.addItem(f"{label}  ({format_size(size)})", userData=key)
        self._combo.setCurrentIndex(max(0, self._combo.findData(rec["variant"])))
        if rec["variant"] == "cuda":
            gpu = rec["gpu"]
            hint = t("whisper_rt_gpu").format(gpu=gpu["name"], mem=round(gpu["memory"] / 1024 ** 3), model=rec["model"])
        elif rec["reason"] == "no_gpu":
            hint = t("whisper_rt_no_gpu").format(model=rec["model"])
        else:
            hint = t(f"whisper_rt_{rec['reason']}")
        self._status = CaptionLabel(hint)
        self._status.setWordWrap(True)
        self._bar = ProgressBar()
        self._bar.setRange(0, 1000)
        self._bar.hide()
        self.viewLayout.addWidget(SubtitleLabel(t("dialog_whisper_rt_title")))
        self.viewLayout.addWidget(self._combo)
        self.viewLayout.addWidget(self._bar)
        self.viewLayout.addWidget(self._status)
        self.widget.setMinimumWidth(460)
        self.yesButton.setText(t("btn_install"))
        self.cancelButton.setText(t("btn_cancel"))
        self._progress.connect(self._on_progress)
        self._finished.connect(self._on_finished)

    def variant(self) -> str:
        return self._combo.currentData()

    def validate(self):
        if self.installed:
            return True
        if not self._running:
            self._start()
        return False

    def _start(self):
        import asr_runtime

        packs = ["whisper", "cuda"] if self.variant() == "cuda" else ["whisper"]
        self._running = True
        self._cancel.clear()
        self._combo.setEnabled(False)
        self.yesButton.setEnabled(False)
        self._bar.show()
        self._bar.setValue(0)
        self._status.setText(t("local_downloading"))

        def run():
            from local_mt import DownloadCancelled

            try:
                asr_runtime.install(
                    packs,
                    progress=lambda d, n, _s: self._progress.emit(d, n),
                    cancel=self._cancel,
                    proxy=self._proxy,
                    hub=self._hub,
                )
                self._finished.emit(True, "")
            except DownloadCancelled:
                self._finished.emit(False, "")
            except Exception as e:
                log.warning("Whisper runtime install failed", exc_info=True)
                self._finished.emit(False, str(e) or type(e).__name__)

        threading.Thread(target=run, daemon=True).start()

    def _on_progress(self, done, total):
        if total > 0:
            self._bar.setValue(int(done * 1000 / total))
            self._status.setText(f"{done / 1024 ** 2:.0f} / {total / 1024 ** 2:.0f} MB")

    def _on_finished(self, ok, error):
        self._running = False
        self._combo.setEnabled(True)
        self.yesButton.setEnabled(True)
        if ok:
            self.installed = True
            self.accept()
            return
        self._bar.hide()
        self._status.setText(t("local_failed").format(error=error) if error else t("local_cancelled"))

    def reject(self):
        if self._running:
            self._cancel.set()
            return
        super().reject()


class ControlPanel(FluentWindow):
    settings_changed = Signal(dict)
    model_changed = Signal(dict)
    models_list_changed = Signal(list, int)
    subtitle_settings_changed = Signal(dict)
    asr_language_changed = Signal(str)
    target_language_changed = Signal(str)
    reset_positions = Signal()
    quit_requested = Signal(object)
    _bench_result = Signal(str)
    _cache_result = Signal(list)
    _anki_result = Signal(dict)
    _update_result = Signal(object)
    _update_downloaded = Signal(object)

    def __init__(self, config, saved_settings=None):
        super().__init__()
        self._config = config
        self.setWindowTitle(t("window_control_panel"))
        self.setMinimumSize(760, 520)
        self.resize(940, min(700, available_screen_height(self)))
        self.navigationInterface.setExpandWidth(200)

        self._current_settings = self._init_settings(saved_settings)
        self._loading = True

        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(300)
        self._save_timer.timeout.connect(self._do_auto_save)
        self._bench_result.connect(self._on_bench_result)
        self._cache_result.connect(self._on_cache_result)
        self._anki_result.connect(self._on_anki_result)
        self._update_result.connect(self._on_update_result)
        self._update_downloaded.connect(self._on_update_downloaded)

        self._pages = [
            (self._build_general(), FIF.HOME, t("nav_general"), NavigationItemPosition.TOP),
            (self._build_asr(), FIF.MICROPHONE, t("nav_asr"), NavigationItemPosition.TOP),
            (self._build_translation(), FIF.LANGUAGE, t("nav_translation"), NavigationItemPosition.TOP),
            (self._build_appearance(), FIF.PALETTE, t("nav_appearance"), NavigationItemPosition.TOP),
            (self._build_subtitle(), FIF.FONT, t("nav_subtitle"), NavigationItemPosition.TOP),
            (self._build_tools(), FIF.SPEED_HIGH, t("nav_tools"), NavigationItemPosition.TOP),
            (self._build_system(), FIF.SETTING, t("nav_system"), NavigationItemPosition.BOTTOM),
        ]
        for page, icon, text, pos in self._pages:
            self.addSubInterface(page.finish(), icon, text, pos)
        self.stackedWidget.currentChanged.connect(self._on_page_changed)
        self._update_engine_rows()
        self._update_vad_rows()
        self._update_scheme_rows()
        self._loading = False

    def _init_settings(self, saved_settings):
        cfg = self._config["asr"]
        saved = migrate_funasr_settings(saved_settings) or _load_saved_settings()
        s = saved or {
            "vad_mode": "silero",
            "vad_threshold": cfg["vad_threshold"],
            "energy_threshold": 0.02,
            "min_speech_duration": cfg["min_speech_duration"],
            "max_speech_duration": cfg["max_speech_duration"],
            "silence_mode": "auto",
            "silence_duration": 0.8,
            "asr_language": cfg.get("language", "auto"),
            "asr_engine": "sherpa",
            "sherpa_model": cfg.get("sherpa_model", DEFAULT_SHERPA_MODEL),
            "asr_device": "cpu",
            "hub": "ms",
        }
        if "models" not in s:
            s["models"] = []
            s["active_model"] = 0
        s.setdefault("funasr_model", cfg.get("funasr_model", DEFAULT_FUNASR_MODEL))
        s["funasr_model"] = normalize_funasr_model_key(s.get("funasr_model"))
        s.setdefault("sherpa_model", cfg.get("sherpa_model", DEFAULT_SHERPA_MODEL))
        s["sherpa_model"] = normalize_sherpa_model_key(s.get("sherpa_model"))
        s.setdefault("sensevoice_pad_seconds", cfg.get("sensevoice_pad_seconds", 0.5))
        s.setdefault("whisper_pad_seconds", cfg.get("whisper_pad_seconds", 0.5))
        s["style"] = theme.migrate_style(s.get("style") or {})
        return s

    def _build_general(self):
        s = self._current_settings
        p = Page("general", t("nav_general"))
        p.section(t("sec_language"))
        self._asr_lang = combo(_lang_items(True), s.get("asr_language", "auto"))
        self._asr_lang.currentIndexChanged.connect(self._on_asr_lang_changed)
        p.add(Row(t("row_source_lang"), None, self._asr_lang))
        self._target_lang = combo(_lang_items(False), s.get("target_language", "zh"))
        self._target_lang.currentIndexChanged.connect(self._on_target_lang_changed)
        p.add(Row(t("row_target_lang"), None, self._target_lang))

        p.section(t("sec_models"))
        self._models_box = QWidget()
        self._models_lay = QVBoxLayout(self._models_box)
        self._models_lay.setContentsMargins(0, 0, 0, 0)
        self._models_lay.setSpacing(4)
        p.add(self._models_box)
        add = PrimaryPushButton(FIF.ADD, t("btn_add_model"))
        add.clicked.connect(self._add_model)
        local = PushButton(FIF.DOWNLOAD, t("btn_local_model"))
        local.clicked.connect(self._install_local_model)
        bar = QHBoxLayout()
        bar.setContentsMargins(0, 6, 0, 0)
        bar.addWidget(add)
        bar.addWidget(local)
        bar.addStretch(1)
        holder = QWidget()
        holder.setLayout(bar)
        p.add(holder)
        self._refresh_model_list()
        return p

    def _on_asr_lang_changed(self):
        code = self._asr_lang.currentData() or "auto"
        self._current_settings["asr_language"] = code
        self.asr_language_changed.emit(code)
        self._auto_save()

    def _on_target_lang_changed(self):
        code = self._target_lang.currentData() or "zh"
        self._current_settings["target_language"] = code
        self.target_language_changed.emit(code)
        self._auto_save()

    def set_asr_language(self, code: str):
        self._current_settings["asr_language"] = code
        i = self._asr_lang.findData(code)
        if i >= 0:
            self._asr_lang.blockSignals(True)
            self._asr_lang.setCurrentIndex(i)
            self._asr_lang.blockSignals(False)
        _save_settings(self._current_settings)

    def set_target_language(self, code: str):
        self._current_settings["target_language"] = code
        i = self._target_lang.findData(code)
        if i >= 0:
            self._target_lang.blockSignals(True)
            self._target_lang.setCurrentIndex(i)
            self._target_lang.blockSignals(False)
        _save_settings(self._current_settings)

    def _refresh_model_list(self):
        while self._models_lay.count():
            w = self._models_lay.takeAt(0).widget()
            if w:
                w.deleteLater()
        active = self._current_settings.get("active_model", 0)
        for i, m in enumerate(self._current_settings.get("models", [])):
            self._models_lay.addWidget(_ModelCard(self, i, m, i == active))

    def _emit_models_list_changed(self):
        self.models_list_changed.emit(
            self._current_settings.get("models", []), self._current_settings.get("active_model", 0)
        )

    def _models_changed(self):
        self._refresh_model_list()
        _save_settings(self._current_settings)
        self._emit_models_list_changed()

    def set_active_model(self, index: int, emit: bool = True):
        models = self._current_settings.get("models", [])
        if not 0 <= index < len(models):
            return
        self._current_settings["active_model"] = index
        self._models_changed()
        if emit:
            self.model_changed.emit(models[index])

    def _add_model(self):
        dlg = ModelEditDialog(self)
        if dlg.exec():
            data = dlg.get_data()
            if data["name"] and data["model"]:
                models = self._current_settings.setdefault("models", [])
                models.append(data)
                if len(models) == 1:
                    self.set_active_model(0)
                else:
                    self._models_changed()

    def _install_local_model(self):
        import local_mt

        dlg = _LocalModelDialog(self, proxy=self._current_settings.get("download_proxy", "system"))
        if not dlg.exec() or not dlg.installed_id:
            return
        models = self._current_settings.setdefault("models", [])
        for i, m in enumerate(models):
            if m.get("local") == dlg.installed_id:
                self.set_active_model(i)
                return
        models.append(local_mt.model_entry(dlg.installed_id))
        self.set_active_model(len(models) - 1)

    def _edit_model(self, row: int):
        models = self._current_settings.get("models", [])
        if not 0 <= row < len(models):
            return
        dlg = ModelEditDialog(self, models[row])
        if dlg.exec():
            data = dlg.get_data()
            for k in ("local", "system_prompt"):
                if k in models[row]:
                    data.setdefault(k, models[row][k])
            if data["name"] and data["model"]:
                models[row] = data
                self._models_changed()
                if row == self._current_settings.get("active_model", 0):
                    self.model_changed.emit(data)

    def _dup_model(self, row: int):
        models = self._current_settings.get("models", [])
        if not 0 <= row < len(models):
            return
        dup = dict(models[row])
        dup["name"] = dup["name"] + " (copy)"
        models.append(dup)
        self._models_changed()

    def _remove_model(self, row: int):
        models = self._current_settings.get("models", [])
        if not 0 <= row < len(models) or len(models) <= 1:
            return
        models.pop(row)
        active = self._current_settings.get("active_model", 0)
        if active >= len(models) or active > row:
            self._current_settings["active_model"] = max(0, min(active - (active > row), len(models) - 1))
        self._models_changed()

    def _build_asr(self):
        s = self._current_settings
        p = Page("asr", t("nav_asr"))
        self._asr_page = p
        p.section(t("sec_engine"))
        engines = []
        if engine_available("sherpa"):
            engines.append(("sherpa", "Sherpa"))
        engines.append(("whisper", "Whisper"))
        if torch_available():
            engines.extend(
                [
                    ("funasr", "FunASR"),
                    ("anime-whisper", "Anime-Whisper"),
                ]
            )
        engines.append(("remote-whisper", "Remote Whisper"))
        initial = s.get("asr_engine", "sherpa")
        if not engine_available(initial):
            initial = "sherpa"
        self._asr_engine = combo(engines, initial, 240)
        self._asr_engine.currentIndexChanged.connect(self._on_engine_changed)
        self._row_engine = p.add(Row(t("row_engine"), None, self._asr_engine))

        self._sherpa_model_combo = combo(
            [
                (key, t("sherpa_sensevoice") if key == "sensevoice-int8" else t("sherpa_paraformer"))
                for key, _name in sherpa_model_options()
            ],
            normalize_sherpa_model_key(s.get("sherpa_model")),
            240,
        )
        self._sherpa_model_combo.currentIndexChanged.connect(self._on_sherpa_model_changed)
        self._row_sherpa = p.add(Row(t("row_funasr_model"), None, self._sherpa_model_combo))

        self._funasr_model_combo = combo(list(funasr_model_options()), normalize_funasr_model_key(s.get("funasr_model")), 240)
        self._funasr_model_combo.currentIndexChanged.connect(self._on_funasr_model_changed)
        self._row_funasr = p.add(Row(t("row_funasr_model"), None, self._funasr_model_combo))

        self._whisper_size_combo = ComboBox()
        self._whisper_size_combo.setMinimumWidth(200)
        self._populate_whisper_models(s.get("whisper_model_size", self._config["asr"].get("model_size", "medium")))
        self._whisper_size_combo.currentIndexChanged.connect(self._on_whisper_size_changed)
        self._whisper_status = muted(CaptionLabel(""))
        self._whisper_dl_btn = PushButton(FIF.DOWNLOAD, t("btn_download_whisper"))
        self._whisper_dl_btn.clicked.connect(self._download_whisper)
        self._row_whisper = p.add(Row(t("row_whisper_model")))
        self._row_whisper.add(self._whisper_status)
        self._row_whisper.add(self._whisper_size_combo)
        self._row_whisper.add(self._whisper_dl_btn)
        self._whisper_cuda_btn = PushButton(FIF.SPEED_HIGH, t("btn_whisper_cuda"))
        self._whisper_cuda_btn.clicked.connect(lambda: self._install_whisper_runtime())
        self._row_whisper.add(self._whisper_cuda_btn)

        self._whisper_pad_seconds = self._pad_spin(s.get("whisper_pad_seconds", 0.5), "whisper_padding_off")
        self._row_whisper_pad = p.add(Row(t("row_padding"), None, self._whisper_pad_seconds))
        self._sensevoice_pad_seconds = self._pad_spin(s.get("sensevoice_pad_seconds", 0.5), "sensevoice_padding_off")
        self._row_sv_pad = p.add(Row(t("row_padding"), None, self._sensevoice_pad_seconds))

        self._remote_url_edit = LineEdit()
        self._remote_url_edit.setText(s.get("remote_asr_url", "http://127.0.0.1:8765"))
        self._remote_url_edit.setPlaceholderText("http://127.0.0.1:8765")
        self._remote_url_edit.setMinimumWidth(260)
        self._remote_url_edit.editingFinished.connect(self._auto_save)
        self._row_remote = p.add(Row(t("row_remote_url"), None, self._remote_url_edit))

        self._asr_device = ComboBox()
        self._asr_device.setMinimumWidth(240)
        self._fill_asr_devices(s.get("asr_device", self._config["asr"].get("device", "cuda")))
        self._asr_device.currentIndexChanged.connect(self._auto_save)
        self._row_device = p.add(Row(t("row_device"), None, self._asr_device))

        p.section(t("sec_audio"))
        self._devices_loaded = False
        self._audio_device = combo([], None, 260)
        self._mic_device = combo([], None, 260)
        saved_audio = s.get("audio_device")
        saved_mic = s.get("mic_device")
        self._fill_device_combos(
            [], [], saved_audio or "", "__default__" if saved_mic in ("__default__", "default") else (saved_mic or "")
        )
        self._audio_device.currentIndexChanged.connect(self._auto_save)
        p.add(Row(t("row_audio_out"), None, self._audio_device))
        self._mic_device.currentIndexChanged.connect(self._auto_save)
        p.add(Row(t("row_mic"), None, self._mic_device))

        p.section(t("sec_segment"))
        self._vad_mode = combo(
            [("silero", t("vad_silero")), ("energy", t("vad_energy")), ("disabled", t("vad_disabled"))],
            s.get("vad_mode", "silero"),
        )
        self._vad_mode.currentIndexChanged.connect(self._on_vad_mode_changed)
        p.add(Row(t("row_vad_mode"), None, self._vad_mode))

        vad_pct = int(round(s.get("vad_threshold", 0.5) * 100))
        self._vad_threshold_slider, _, box = self._slider(0, 100, vad_pct, lambda v: f"{v}%")
        self._vad_threshold_slider.valueChanged.connect(self._on_threshold_changed)
        self._row_vad_thr = p.add(Row(t("row_threshold"), t("desc_threshold"), box))
        energy_pm = int(round(s.get("energy_threshold", 0.03) * 1000))
        self._energy_slider, _, box = self._slider(1, 100, energy_pm, lambda v: f"{v / 10:.1f}%")
        self._energy_slider.valueChanged.connect(self._on_energy_changed)
        self._row_energy_thr = p.add(Row(t("row_threshold"), t("desc_threshold"), box))

        self._min_speech = self._dspin(0.1, 5.0, 0.1, s.get("min_speech_duration", 2.0))
        p.add(Row(t("row_min_speech"), None, self._min_speech))
        self._max_speech_mode = combo([("auto", t("silence_auto")), ("fixed", t("silence_fixed"))], s.get("max_speech_mode", "auto"), 140)
        self._max_speech = self._dspin(2.0, 30.0, 1.0, s.get("max_speech_duration", 6.0))
        self._max_speech_mode.currentIndexChanged.connect(self._on_max_speech_mode_changed)
        r = p.add(Row(t("row_max_speech"), t("desc_max_speech"), self._max_speech_mode))
        r.add(self._max_speech)
        self._max_speech.setEnabled(s.get("max_speech_mode", "auto") != "auto")
        self._silence_mode = combo([("auto", t("silence_auto")), ("fixed", t("silence_fixed"))], s.get("silence_mode", "auto"), 140)
        self._silence_duration = self._dspin(0.1, 3.0, 0.1, s.get("silence_duration", 0.8))
        self._silence_mode.currentIndexChanged.connect(self._on_silence_mode_changed)
        r = p.add(Row(t("row_silence"), None, self._silence_mode))
        r.add(self._silence_duration)
        self._silence_duration.setEnabled(s.get("silence_mode", "auto") != "auto")

        self._incremental_asr_cb = switch()
        self._incremental_asr_cb.setChecked(bool(s.get("incremental_asr", False)))
        self._incremental_asr_cb.checkedChanged.connect(self._on_incremental_changed)
        p.add(Row(t("row_incremental"), t("desc_incremental"), self._incremental_asr_cb))
        self._interim_interval_spin = self._dspin(1.0, 10.0, 0.5, s.get("interim_interval", 2.0))
        self._row_interim = p.add(Row(t("row_interim"), None, self._interim_interval_spin))
        self._stabilization = combo(
            [("agreement", t("stab_agreement")), ("legacy", t("stab_legacy"))],
            s.get("asr_stabilization", "agreement"),
            160,
        )
        self._stabilization.currentIndexChanged.connect(self._auto_save)
        self._row_stabilization = p.add(Row(t("row_stabilization"), None, self._stabilization))
        incremental_on = bool(s.get("incremental_asr", False))
        self._row_interim.setVisible(incremental_on)
        self._row_stabilization.setVisible(incremental_on)
        return p

    def _pad_spin(self, value, off_key):
        sp = DoubleSpinBox()
        sp.setRange(0.0, 5.0)
        sp.setDecimals(2)
        sp.setSingleStep(0.1)
        try:
            sp.setValue(float(value))
        except (TypeError, ValueError):
            sp.setValue(0.5)
        sp.setSuffix(" s")
        sp.setSpecialValueText(t(off_key))
        sp.valueChanged.connect(self._auto_save)
        return sp

    def _dspin(self, lo, hi, step, value):
        sp = DoubleSpinBox()
        sp.setRange(lo, hi)
        sp.setSingleStep(step)
        sp.setDecimals(2)
        sp.setValue(float(value))
        sp.setSuffix(" s")
        sp.valueChanged.connect(self._auto_save)
        return sp

    def _slider(self, lo, hi, value, fmt):
        box = QWidget()
        h = QHBoxLayout(box)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(10)
        sl = Slider(Qt.Orientation.Horizontal)
        sl.setRange(lo, hi)
        sl.setValue(value)
        sl.setFixedWidth(220)
        lab = BodyLabel(fmt(value))
        lab.setFixedWidth(44)
        lab.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        sl.valueChanged.connect(lambda v: lab.setText(fmt(v)))
        sl.sliderReleased.connect(self._auto_save)
        h.addWidget(sl)
        h.addWidget(lab)
        return sl, lab, box

    def _fill_device_combos(self, outs, ins, audio_sel, mic_sel):
        groups = (
            (self._audio_device, [("__disabled__", t("audio_disabled")), ("", t("system_default"))], outs, audio_sel),
            (self._mic_device, [("", t("mic_disabled")), ("__default__", t("system_default"))], ins, mic_sel),
        )
        for c, base, names, sel in groups:
            items = base + [(n, n) for n in names]
            if sel and all(sel != d for d, _ in items):
                items.append((sel, sel))
            c.blockSignals(True)
            c.clear()
            for data, text in items:
                c.addItem(text, userData=data)
            self._select_data(c, sel)
            c.blockSignals(False)

    def _load_devices(self):
        if self._devices_loaded:
            return
        self._devices_loaded = True
        outs, ins = [], []
        try:
            from audio_capture import list_input_devices, list_output_devices

            outs, ins = list_output_devices(), list_input_devices()
        except Exception:
            pass
        self._fill_device_combos(outs, ins, self._audio_device.currentData() or "", self._mic_device.currentData() or "")

    @staticmethod
    def _select_data(c, data):
        i = c.findData(data)
        c.setCurrentIndex(i if i >= 0 else 0)

    def _engine(self):
        return self._asr_engine.currentData() or "whisper"

    def _on_engine_changed(self):
        if self._engine() == "whisper" and not engine_available("whisper"):
            QTimer.singleShot(0, self._offer_whisper_runtime)
            return
        self._update_engine_rows()
        self._auto_save()

    @staticmethod
    def _asr_device_items() -> list[str]:
        devices = ["cpu"]
        if torch_available():
            try:
                import torch

                n = torch.cuda.device_count()
                if n:
                    devices = [f"cuda:{i} ({torch.cuda.get_device_name(i)})" for i in range(n)] + ["cpu"]
                else:
                    devices = ["cuda", "cpu"]
            except Exception:
                devices = ["cuda", "cpu"]
        else:
            import asr_runtime

            devices = asr_runtime.cuda_devices() + ["cpu"]
        try:
            from asr_sherpa import available_providers

            for name in available_providers():
                if name == "cpu" or any(item == name or item.startswith(name + ":") for item in devices):
                    continue
                devices.insert(0, name)
        except Exception:
            pass
        return devices

    def _fill_asr_devices(self, selected: str):
        devices = self._asr_device_items()
        self._asr_device.blockSignals(True)
        self._asr_device.clear()
        self._asr_device.addItems(devices)
        selected = str(selected or "").split(" (")[0]
        for i, d in enumerate(devices):
            if d.startswith(selected):
                self._asr_device.setCurrentIndex(i)
                break
        self._asr_device.blockSignals(False)

    def _offer_whisper_runtime(self):
        if engine_available("whisper") or self._install_whisper_runtime():
            self._update_engine_rows()
            self._auto_save()
            return
        previous = self._current_settings.get("asr_engine") or "sherpa"
        if previous == "whisper":
            previous = "sherpa"
        self._asr_engine.blockSignals(True)
        self._asr_engine.setCurrentIndex(max(0, self._asr_engine.findData(previous)))
        self._asr_engine.blockSignals(False)
        self._update_engine_rows()

    def _install_whisper_runtime(self) -> bool:
        from model_manager import is_asr_cached

        hub = self._current_settings.get("hub", "ms")
        dlg = _WhisperRuntimeDialog(self, proxy=self._current_settings.get("download_proxy", "system"), hub=hub)
        if not dlg.exec() or not dlg.installed:
            return False
        rec, variant = dlg.recommendation, dlg.variant()
        self._fill_asr_devices(rec["device"] if variant == "cuda" and rec["variant"] == "cuda" else variant)
        model = rec["model"] if variant == rec["variant"] else ("small" if variant == "cpu" else "medium")
        if not is_asr_cached("whisper", self._selected_whisper_model(), hub):
            self._whisper_size_combo.setCurrentIndex(max(0, self._whisper_size_combo.findData(model)))
        self._update_engine_rows()
        self._auto_save()
        return True

    def _sync_torch_engines(self):
        missing = not torch_available()
        self._row_engine.set_desc(t("desc_engine_needs_torch") if missing else "")
        if not engine_available(self._current_settings.get("asr_engine")):
            self._current_settings["asr_engine"] = self._engine()

    def _update_engine_rows(self):
        self._sync_torch_engines()
        e = self._engine()
        self._row_sherpa.setVisible(e == "sherpa")
        self._row_funasr.setVisible(e == "funasr")
        self._row_whisper.setVisible(e == "whisper")
        self._row_whisper_pad.setVisible(e == "whisper")
        self._whisper_cuda_btn.setVisible(e == "whisper" and self._whisper_cuda_missing())
        self._row_sv_pad.setVisible(e == "funasr" and funasr_supports_padding(self._selected_funasr_model()))
        self._row_remote.setVisible(e == "remote-whisper")
        self._row_device.setVisible(e in ("whisper", "funasr", "anime-whisper") or (e == "sherpa" and self._sherpa_has_gpu()))
        self._update_whisper_size_label()

    @staticmethod
    def _sherpa_has_gpu() -> bool:
        try:
            from asr_sherpa import available_providers

            return len(available_providers()) > 1
        except Exception:
            return False

    @staticmethod
    def _whisper_cuda_missing() -> bool:
        import asr_runtime

        if torch_available() or not engine_available("whisper") or asr_runtime.installed("cuda"):
            return False
        return asr_runtime.recommend()["variant"] == "cuda"

    def _selected_sherpa_model(self) -> str:
        v = self._sherpa_model_combo.currentData()
        return normalize_sherpa_model_key(str(v) if v else None)

    def _on_sherpa_model_changed(self):
        self._current_settings["sherpa_model"] = self._selected_sherpa_model()
        self._auto_save()

    def _selected_funasr_model(self) -> str:
        v = self._funasr_model_combo.currentData()
        return normalize_funasr_model_key(str(v) if v else None)

    def _on_funasr_model_changed(self):
        self._current_settings["funasr_model"] = self._selected_funasr_model()
        self._update_engine_rows()
        self._auto_save()

    def _selected_whisper_model(self) -> str:
        v = self._whisper_size_combo.currentData()
        return str(v) if v else self._whisper_size_combo.currentText()

    def _populate_whisper_models(self, saved_value: str):
        c = self._whisper_size_combo
        c.clear()
        for size in _WHISPER_SIZES:
            c.addItem(size, userData=size)
        prefix = t("whisper_local_prefix")
        for item in list_local_faster_whisper_models():
            c.addItem(f"{prefix}: {item['name']}", userData=item["path"])
        selected = resolve_custom_whisper_model(saved_value) or saved_value
        idx = c.findData(selected)
        if idx < 0:
            idx = c.findText(saved_value)
        if idx < 0 and selected:
            c.addItem(f"{t('whisper_missing_local')}: {Path(str(selected)).name}", userData=selected)
            idx = c.count() - 1
        if idx >= 0:
            c.setCurrentIndex(idx)

    def _update_whisper_size_label(self):
        from model_manager import _MODEL_SIZE_BYTES, is_asr_cached

        size = self._selected_whisper_model()
        cached = is_asr_cached("whisper", size, self._current_settings.get("hub", "ms"))
        if size not in _WHISPER_SIZES:
            self._whisper_status.setText(t("whisper_local_ready") if cached else t("whisper_invalid_local"))
            self._whisper_dl_btn.setVisible(False)
            return
        if cached:
            self._whisper_status.setText(t("whisper_already_cached"))
            self._whisper_dl_btn.setVisible(False)
        else:
            self._whisper_status.setText(f"~{format_size(_MODEL_SIZE_BYTES.get(f'whisper-{size}', 0))}")
            self._whisper_dl_btn.setVisible(True)

    def _on_whisper_size_changed(self):
        from model_manager import is_asr_cached

        size = self._selected_whisper_model()
        self._current_settings["whisper_model_size"] = size
        self._update_whisper_size_label()
        if is_asr_cached("whisper", size, self._current_settings.get("hub", "ms")):
            self._auto_save()

    def _download_whisper(self):
        from model_manager import get_missing_models, is_asr_cached

        size = self._selected_whisper_model()
        hub = self._current_settings.get("hub", "ms")
        if size not in _WHISPER_SIZES or is_asr_cached("whisper", size, hub):
            return
        missing = [m for m in get_missing_models("whisper", size, hub) if m["type"] != "silero-vad"]
        if not missing:
            return
        from dialogs import ModelDownloadDialog

        dlg = ModelDownloadDialog(missing, hub=hub, parent=self)
        if dlg.exec() == dlg.DialogCode.Accepted:
            self._update_whisper_size_label()
            self._auto_save()

    def _on_vad_mode_changed(self):
        self._current_settings["vad_mode"] = self._vad_mode.currentData()
        self._update_vad_rows()
        self._auto_save()

    def _update_vad_rows(self):
        m = self._vad_mode.currentData()
        self._row_vad_thr.setVisible(m == "silero")
        self._row_energy_thr.setVisible(m == "energy")

    def _on_threshold_changed(self, value):
        self._current_settings["vad_threshold"] = value / 100.0
        if not self._vad_threshold_slider.isSliderDown():
            self._auto_save()

    def _on_energy_changed(self, value):
        self._current_settings["energy_threshold"] = value / 1000.0
        if not self._energy_slider.isSliderDown():
            self._auto_save()

    def _on_max_speech_mode_changed(self):
        self._max_speech.setEnabled(self._max_speech_mode.currentData() == "fixed")
        self._auto_save()

    def _on_silence_mode_changed(self):
        self._silence_duration.setEnabled(self._silence_mode.currentData() == "fixed")
        self._auto_save()

    def _on_incremental_changed(self, checked):
        self._row_interim.setVisible(checked)
        self._row_stabilization.setVisible(checked)
        self._auto_save()

    def _build_translation(self):
        from translator import DEFAULT_PROMPT, PROMPT_PRESETS

        s = self._current_settings
        p = Page("translation", t("nav_translation"))
        p.section(t("sec_prompt"))
        current = s.get("system_prompt", DEFAULT_PROMPT)
        key = "custom"
        for k in PROMPT_KEYS:
            if current.strip() == PROMPT_PRESETS[k].strip():
                key = k
                break
        if current.strip() == DEFAULT_PROMPT.strip():
            key = "daily"
        if key == "custom":
            s.setdefault("custom_prompt", current)
        self._prompt_preset = combo([(k, t(f"prompt_{k}")) for k in PROMPT_KEYS + ["custom"]], key)
        self._prompt_key = key
        self._prompt_preset.currentIndexChanged.connect(self._on_prompt_preset_changed)
        p.add(Row(t("row_prompt_preset"), t("desc_prompt_vars"), self._prompt_preset))
        self._prompt_edit = PlainTextEdit()
        self._prompt_edit.setPlainText(current)
        self._prompt_edit.setMinimumHeight(150)
        self._prompt_debounce = QTimer(self)
        self._prompt_debounce.setSingleShot(True)
        self._prompt_debounce.setInterval(600)
        self._prompt_debounce.timeout.connect(self._apply_prompt)
        self._prompt_edit.textChanged.connect(self._prompt_debounce.start)
        p.add(self._prompt_edit)

        p.section(t("sec_request"))
        self._timeout_spin = SpinBox()
        self._timeout_spin.setRange(1, 60)
        self._timeout_spin.setValue(int(s.get("timeout", 5)))
        self._timeout_spin.setSuffix(" s")
        self._timeout_spin.valueChanged.connect(self._auto_save)
        p.add(Row(t("row_timeout"), None, self._timeout_spin))

        p.section(t("sec_display"))
        self._stability = combo([("realtime", t("stability_realtime")), ("stable", t("stability_stable"))],
                                s.get("subtitle_stability", "realtime"), 160)
        self._stability.currentIndexChanged.connect(self._auto_save)
        p.add(Row(t("row_stability"), t("desc_stability"), self._stability))
        return p

    def _on_prompt_preset_changed(self):
        from translator import DEFAULT_PROMPT, PROMPT_PRESETS

        if self._prompt_key == "custom":
            self._current_settings["custom_prompt"] = self._prompt_edit.toPlainText().strip()
        key = self._prompt_preset.currentData()
        self._prompt_key = key
        if key == "custom":
            text = self._current_settings.get("custom_prompt") or self._current_settings.get("system_prompt", DEFAULT_PROMPT)
        else:
            text = PROMPT_PRESETS.get(key, DEFAULT_PROMPT)
        self._prompt_edit.blockSignals(True)
        self._prompt_edit.setPlainText(text)
        self._prompt_edit.blockSignals(False)
        self._apply_prompt()

    def _apply_prompt(self):
        from translator import PROMPT_PRESETS

        text = self._prompt_edit.toPlainText().strip()
        if not text:
            return
        self._current_settings["system_prompt"] = text
        matched = next((k for k in PROMPT_KEYS if text == PROMPT_PRESETS[k].strip()), "custom")
        if matched == "custom":
            self._current_settings["custom_prompt"] = text
        if matched != self._prompt_key:
            self._prompt_key = matched
            self._prompt_preset.blockSignals(True)
            self._select_data(self._prompt_preset, matched)
            self._prompt_preset.blockSignals(False)
        active = self.get_active_model()
        if active:
            self.model_changed.emit(active)
        _save_settings(self._current_settings)
        log.info("System prompt updated")

    def _build_appearance(self):
        from subtitle_overlay import DEFAULT_STYLE

        s = self._current_settings
        st = {**DEFAULT_STYLE, **s["style"]}
        p = Page("appearance", t("nav_appearance"))
        p.section(t("sec_app"))
        mode_items = [("system", t("theme_system")), ("light", t("theme_light")), ("dark", t("theme_dark"))]
        self._theme_mode = combo(mode_items, s.get("theme_mode", "system"))
        self._theme_mode.currentIndexChanged.connect(self._on_app_theme_changed)
        p.add(Row(t("row_theme"), None, self._theme_mode))
        self._accent = SwatchRow(theme.ACCENTS, s.get("accent_color", theme.DEFAULT_ACCENT))
        self._accent.picked.connect(self._on_accent_changed)
        p.add(Row(t("row_accent"), None, self._accent))
        self._ui_font = ComboBox()
        self._ui_font.setMaxVisibleItems(14)
        self._ui_font.setMinimumWidth(220)
        self._fill_ui_fonts(s.get("ui_font", ""))
        self._ui_font.currentIndexChanged.connect(self._on_ui_font_changed)
        p.add(Row(t("row_ui_font"), None, self._ui_font))

        p.section(t("sec_overlay"))
        names = [(k, t("scheme_default") if k == "default" else t(f"preset_{k}")) for k in theme.SCHEME_ORDER]
        self._scheme = combo(names, st.get("scheme", "default"))
        self._scheme.currentIndexChanged.connect(self._on_scheme_changed)
        p.add(Row(t("row_scheme"), None, self._scheme))
        self._overlay_mode = combo(mode_items, st.get("overlay_mode", "dark"))
        self._overlay_mode.currentIndexChanged.connect(self._on_style_value_changed)
        self._row_overlay_mode = p.add(Row(t("row_overlay_mode"), None, self._overlay_mode))
        self._bg_opacity, _, box = self._slider(0, 100, round(st["bg_opacity"] / 255 * 100), lambda v: f"{v}%")
        self._bg_opacity.valueChanged.connect(self._on_style_value_changed)
        p.add(Row(t("row_bg_opacity"), None, box))
        self._header_opacity, _, box = self._slider(0, 100, round(st["header_opacity"] / 255 * 100), lambda v: f"{v}%")
        self._header_opacity.valueChanged.connect(self._on_style_value_changed)
        p.add(Row(t("row_header_opacity"), None, box))
        self._window_opacity, _, box = self._slider(30, 100, int(st["window_opacity"]), lambda v: f"{v}%")
        self._window_opacity.valueChanged.connect(self._on_style_value_changed)
        p.add(Row(t("row_window_opacity"), None, box))
        self._border_radius = SpinBox()
        self._border_radius.setRange(0, 30)
        self._border_radius.setSuffix(" px")
        self._border_radius.setValue(int(st["border_radius"]))
        self._border_radius.valueChanged.connect(self._on_style_value_changed)
        p.add(Row(t("row_radius"), None, self._border_radius))

        p.section(t("sec_text"))
        fams = _font_families()
        self._trans_font_combo, self._trans_font_size = self._font_pair(fams, st["translation_font_family"], st["translation_font_size"])
        r = p.add(Row(t("row_trans_font"), None, self._trans_font_combo))
        r.add(self._trans_font_size)
        self._orig_font_combo, self._orig_font_size = self._font_pair(fams, st["original_font_family"], st["original_font_size"])
        r = p.add(Row(t("row_orig_font"), None, self._orig_font_combo))
        r.add(self._orig_font_size)

        self._custom_title = p.section(t("sec_custom_colors"))
        self._color_btns = {}
        self._custom_rows = []
        for key, label in (
            ("bg_color", "row_bg_color"),
            ("header_color", "row_header_color"),
            ("translation_color", "row_trans_color"),
            ("original_color", "row_orig_color"),
            ("timestamp_color", "row_meta_color"),
        ):
            btn = ColorPickerButton(QColor(st.get(key, DEFAULT_STYLE[key])), t(label))
            btn.setFixedSize(64, 28)
            btn.colorChanged.connect(self._on_style_value_changed)
            self._color_btns[key] = btn
            self._custom_rows.append(p.add(Row(t(label), None, btn)))

        bar = QHBoxLayout()
        bar.setContentsMargins(0, 14, 0, 0)
        reset = PushButton(FIF.CANCEL, t("btn_reset_style"))
        reset.clicked.connect(self._reset_style)
        pos = PushButton(FIF.FIT_PAGE, t("btn_reset_positions"))
        pos.clicked.connect(self.reset_positions.emit)
        bar.addWidget(reset)
        bar.addWidget(pos)
        bar.addStretch(1)
        holder = QWidget()
        holder.setLayout(bar)
        p.add(holder)
        return p

    def _fill_ui_fonts(self, current):
        self._ui_font.blockSignals(True)
        self._ui_font.clear()
        self._ui_font.addItem(t("ui_font_default"), userData="")
        for fam in _font_families():
            self._ui_font.addItem(fam, userData=fam)
        i = self._ui_font.findData(current)
        self._ui_font.setCurrentIndex(i if i >= 0 else 0)
        self._ui_font.blockSignals(False)

    def _on_ui_font_changed(self):
        fam = self._ui_font.currentData() or ""
        self._current_settings["ui_font"] = fam
        theme.apply_app_font(fam, refresh=True)
        self._auto_save()

    def _font_pair(self, fams, family, size):
        c = ComboBox()
        c.addItems(fams)
        c.setMaxVisibleItems(14)
        c.setMinimumWidth(220)
        i = c.findText(family)
        if i < 0:
            c.addItem(family)
            i = c.count() - 1
        c.setCurrentIndex(i)
        c.currentIndexChanged.connect(self._on_style_value_changed)
        sp = SpinBox()
        sp.setRange(6, 48)
        sp.setSuffix(" pt")
        sp.setValue(int(size))
        sp.valueChanged.connect(self._on_style_value_changed)
        return c, sp

    def _on_app_theme_changed(self):
        self._current_settings["theme_mode"] = self._theme_mode.currentData()
        theme.apply_app_theme(self._current_settings)
        self._auto_save()

    def _on_accent_changed(self, key):
        self._current_settings["accent_color"] = key
        theme.apply_app_theme(self._current_settings)
        self._auto_save()

    def _on_scheme_changed(self):
        self._update_scheme_rows()
        self._on_style_value_changed()

    def _update_scheme_rows(self):
        custom = self._scheme.currentData() == "custom"
        self._custom_title.setVisible(custom)
        for r in self._custom_rows:
            r.setVisible(custom)
        self._row_overlay_mode.setVisible(not custom)

    def _on_style_value_changed(self, *_):
        if self._loading:
            return
        self._current_settings["style"] = self._collect_style()
        self._auto_save()

    def _collect_style(self) -> dict:
        st = {
            "preset": self._scheme.currentData(),
            "scheme": self._scheme.currentData(),
            "overlay_mode": self._overlay_mode.currentData(),
            "bg_opacity": round(self._bg_opacity.value() / 100 * 255),
            "header_opacity": round(self._header_opacity.value() / 100 * 255),
            "border_radius": self._border_radius.value(),
            "original_font_family": self._orig_font_combo.currentText(),
            "translation_font_family": self._trans_font_combo.currentText(),
            "original_font_size": self._orig_font_size.value(),
            "translation_font_size": self._trans_font_size.value(),
            "window_opacity": self._window_opacity.value(),
        }
        for key, btn in self._color_btns.items():
            st[key] = btn.color.name()
        return st

    def _reset_style(self):
        from subtitle_overlay import DEFAULT_STYLE

        d = theme.migrate_style(dict(DEFAULT_STYLE))
        self._loading = True
        self._select_data(self._scheme, d["scheme"])
        self._select_data(self._overlay_mode, d["overlay_mode"])
        self._bg_opacity.setValue(round(d["bg_opacity"] / 255 * 100))
        self._header_opacity.setValue(round(d["header_opacity"] / 255 * 100))
        self._window_opacity.setValue(d["window_opacity"])
        self._border_radius.setValue(d["border_radius"])
        for c, fam in ((self._trans_font_combo, d["translation_font_family"]), (self._orig_font_combo, d["original_font_family"])):
            i = c.findText(fam)
            if i >= 0:
                c.setCurrentIndex(i)
        self._trans_font_size.setValue(d["translation_font_size"])
        self._orig_font_size.setValue(d["original_font_size"])
        for key, btn in self._color_btns.items():
            btn.setColor(QColor(d[key]))
        self._loading = False
        self._update_scheme_rows()
        self._on_style_value_changed()

    def _build_subtitle(self):
        p = Page("subtitle", t("nav_subtitle"))
        self._subtitle_widget = SubtitleSettingsWidget(self._current_settings.get("subtitle_mode") or {})
        self._subtitle_widget.settings_changed.connect(self._on_subtitle_settings_changed)
        p.add(self._subtitle_widget)
        return p

    def _on_subtitle_settings_changed(self, s):
        self._current_settings["subtitle_mode"] = s
        self._auto_save()
        self.subtitle_settings_changed.emit(s)

    def update_subtitle_settings(self, s):
        self._current_settings["subtitle_mode"] = s
        self._subtitle_widget.update_settings(s)

    def update_subtitle_position(self, x: int, y: int):
        widget = getattr(self, "_subtitle_widget", None)
        if widget is not None:
            widget.set_position(x, y)

    def set_obs_status(self, status, url="", port=0):
        widget = getattr(self, "_subtitle_widget", None)
        if widget is not None:
            widget.set_obs_status(status, url, port)

    def _build_tools(self):
        p = Page("tools", t("nav_tools"))
        p.section(t("sec_benchmark"))
        self._bench_lang = combo(["ja", "en", "zh", "ko", "fr", "de"], "ja", 90)
        self._bench_target = combo(["zh", "en", "ja", "ko", "fr", "de", "es", "ru"], "zh", 90)
        self._bench_btn = PrimaryPushButton(FIF.PLAY, t("btn_test_all"))
        self._bench_btn.clicked.connect(self._run_benchmark)
        r = p.add(Row(t("row_bench_langs"), t("desc_benchmark"), self._bench_lang))
        arrow = IconWidget(FIF.RIGHT_ARROW)
        arrow.setFixedSize(14, 14)
        r.add(arrow)
        r.add(self._bench_target)
        r.add(self._bench_btn)
        self._bench_output = TextEdit()
        self._bench_output.setReadOnly(True)
        self._bench_output.setFont(QFont("Consolas", 9))
        self._bench_output.setMinimumHeight(320)
        self._bench_output.hide()
        p.add(self._bench_output)

        s = self._current_settings
        p.section("Anki")
        self._anki_url = LineEdit()
        self._anki_url.setText(s.get("anki_url", "http://127.0.0.1:8765"))
        self._anki_url.setMinimumWidth(220)
        self._anki_url.editingFinished.connect(self._auto_save)
        self._anki_test = PushButton(FIF.SYNC, t("anki_connect"))
        self._anki_test.clicked.connect(self._anki_refresh)
        self._anki_row = p.add(Row(t("row_anki_url"), t("desc_anki"), self._anki_url))
        self._anki_row.add(self._anki_test)
        self._anki_deck = EditableComboBox()
        self._anki_deck.setText(s.get("anki_deck", "Default"))
        self._anki_deck.setMinimumWidth(220)
        self._anki_deck.currentTextChanged.connect(self._auto_save)
        p.add(Row(t("row_anki_deck"), None, self._anki_deck))
        self._anki_model = EditableComboBox()
        self._anki_model.setText(s.get("anki_model", "Basic"))
        self._anki_model.setMinimumWidth(220)
        self._anki_model.currentTextChanged.connect(self._auto_save)
        p.add(Row(t("row_anki_model"), None, self._anki_model))
        self._anki_front = LineEdit()
        self._anki_front.setText(s.get("anki_front", "{word}"))
        self._anki_front.setMinimumWidth(320)
        self._anki_front.editingFinished.connect(self._auto_save)
        p.add(Row(t("row_anki_front"), "{word} {sentence} {translation} {time}", self._anki_front))
        self._anki_back = LineEdit()
        self._anki_back.setText(s.get("anki_back", "{sentence}<br>{translation}"))
        self._anki_back.setMinimumWidth(320)
        self._anki_back.editingFinished.connect(self._auto_save)
        p.add(Row(t("row_anki_back"), None, self._anki_back))
        return p

    def _anki_refresh(self):
        url = self._anki_url.text().strip()
        self._anki_test.setEnabled(False)
        self._anki_row.set_desc(t("scanning"))

        def _work():
            import anki
            try:
                with anki.AnkiClient(url) as c:
                    self._anki_result.emit({"version": c.version(), "decks": c.deck_names(), "models": c.model_names()})
            except anki.AnkiError as e:
                self._anki_result.emit({"error": str(e)})

        threading.Thread(target=_work, daemon=True).start()

    def _on_anki_result(self, r):
        self._anki_test.setEnabled(True)
        if "error" in r:
            self._anki_row.set_desc(r["error"])
            return
        self._anki_row.set_desc(t("anki_connected").format(version=r["version"]))
        for box, items in ((self._anki_deck, r["decks"]), (self._anki_model, r["models"])):
            cur = box.text()
            box.blockSignals(True)
            box.clear()
            box.addItems(items)
            box.setText(cur)
            box.blockSignals(False)

    def _run_benchmark(self):
        models = [m for m in self._current_settings.get("models", []) if not m.get("local")]
        if not models:
            return
        from translator import DEFAULT_PROMPT

        source_lang = self._bench_lang.currentData()
        target_lang = self._bench_target.currentData()
        self._bench_btn.setEnabled(False)
        self._bench_btn.setText(t("testing"))
        self._bench_output.clear()
        self._bench_output.show()
        prompt = self._current_settings.get("system_prompt") or DEFAULT_PROMPT
        run_benchmark(models, source_lang, target_lang, self._current_settings.get("timeout", 5), prompt, self._bench_result.emit)

    def _on_bench_result(self, text: str):
        if text == "__DONE__":
            self._bench_btn.setEnabled(True)
            self._bench_btn.setText(t("btn_test_all"))
        else:
            self._bench_output.append(text)

    def _build_system(self):
        s = self._current_settings
        p = Page("system", t("nav_system"))
        p.section(t("sec_interface"))
        self._ui_lang_combo = combo([("en", "English"), ("zh", "中文")], s.get("ui_lang", get_lang()), 160)
        self._ui_lang_combo.currentIndexChanged.connect(self._on_ui_lang_changed)
        self._row_ui_lang = p.add(Row(t("row_ui_lang"), None, self._ui_lang_combo))

        p.section(t("sec_download"))
        self._hub_combo = combo([("ms", t("hub_modelscope")), ("hf", t("hub_huggingface"))], s.get("hub", "ms"), 220)
        self._hub_combo.currentIndexChanged.connect(self._on_hub_changed)
        p.add(Row(t("row_hub"), None, self._hub_combo))

        p.section(t("sec_records"))
        topts = transcript_writer.options(s)
        self._auto_save_transcript_cb = switch()
        self._auto_save_transcript_cb.setChecked(topts["enabled"])
        self._auto_save_transcript_cb.checkedChanged.connect(self._auto_save)
        r = p.add(Row(t("row_transcript"), None, self._auto_save_transcript_cb))
        mb = PushButton(FIF.HISTORY, t("btn_manage"))
        mb.clicked.connect(self._open_transcripts)
        r.add(mb)
        self._transcript_formats = {}
        r = p.add(Row(t("row_transcript_formats")))
        for fmt in transcript_writer.FORMATS:
            cb = CheckBox(fmt.upper())
            cb.setChecked(fmt in topts["formats"])
            cb.stateChanged.connect(self._auto_save)
            self._transcript_formats[fmt] = cb
            r.add(cb)
        self._transcript_split = combo(
            [("daily", t("split_daily")), ("session", t("split_session"))], topts["split"], 160)
        self._transcript_split.currentIndexChanged.connect(self._auto_save)
        p.add(Row(t("row_transcript_split"), None, self._transcript_split))
        self._transcript_content = combo(
            [(c, t(f"content_{c}")) for c in transcript_writer.CONTENTS], topts["content"], 160)
        self._transcript_content.currentIndexChanged.connect(self._auto_save)
        p.add(Row(t("row_transcript_content"), None, self._transcript_content))
        keep = topts["keep_days"] if topts["keep_days"] in transcript_writer.KEEP_DAYS else 0
        self._transcript_keep = combo(
            [(d, t("keep_forever") if d == 0 else t("keep_days").format(n=d)) for d in transcript_writer.KEEP_DAYS],
            keep, 160)
        self._transcript_keep.currentIndexChanged.connect(self._auto_save)
        p.add(Row(t("row_transcript_keep"), None, self._transcript_keep))
        self._transcript_dir = topts["folder"]
        self._transcript_dir_row = p.add(Row(t("row_transcript_dir"), self._transcript_dir_text()))
        cb_ = PushButton(t("btn_change"))
        cb_.clicked.connect(self._choose_transcript_dir)
        self._transcript_dir_reset = PushButton(t("btn_default"))
        self._transcript_dir_reset.clicked.connect(lambda: self._set_transcript_dir(""))
        self._transcript_dir_reset.setVisible(bool(self._transcript_dir))
        ob = PushButton(FIF.FOLDER, t("btn_open"))
        ob.clicked.connect(self._open_transcripts_folder)
        for b in (cb_, self._transcript_dir_reset, ob):
            self._transcript_dir_row.add(b)

        p.section(t("sec_storage"))
        self._storage_row = p.add(Row(str(MODELS_DIR.resolve()), t("scanning")))
        ob = PushButton(FIF.FOLDER, t("btn_open"))
        ob.clicked.connect(lambda: (MODELS_DIR.mkdir(parents=True, exist_ok=True), os.startfile(str(MODELS_DIR))))
        self._storage_row.add(ob)
        self._cache_box = QWidget()
        self._cache_lay = QVBoxLayout(self._cache_box)
        self._cache_lay.setContentsMargins(0, 0, 0, 0)
        self._cache_lay.setSpacing(4)
        p.add(self._cache_box)
        self._dedupe_btn = PushButton(FIF.BROOM, t("btn_remove_duplicates"))
        self._dedupe_btn.clicked.connect(self._remove_duplicates)
        self._dedupe_btn.hide()
        del_all = PushButton(FIF.DELETE, t("btn_delete_all_exit"))
        del_all.clicked.connect(self._delete_all_and_exit)
        bar = QHBoxLayout()
        bar.setContentsMargins(0, 6, 0, 0)
        bar.addWidget(self._dedupe_btn)
        bar.addWidget(del_all)
        bar.addStretch(1)
        holder = QWidget()
        holder.setLayout(bar)
        p.add(holder)
        self._cache_entries = []

        p.section(t("sec_about"))
        cl = PushButton(FIF.HISTORY, t("btn_changelog"))
        cl.clicked.connect(self._show_changelog)
        self._update_btn = PushButton(FIF.SYNC, t("btn_check_update"))
        self._update_btn.clicked.connect(self._check_update)
        version = app_version()
        self._about_desc = t("changelog_current").format(version=version) if version else None
        self._about_row = Row("LiveTranslate", self._about_desc, self._update_btn)
        self._about_row.add(cl)
        p.add(self._about_row)
        if uninstaller():
            un = PushButton(FIF.DELETE, t("btn_uninstall"))
            un.clicked.connect(self._uninstall)
            self._about_row.add(un)
        self._system_page = p
        return p

    def _on_hub_changed(self):
        self._current_settings["hub"] = self._hub_combo.currentData()
        self._update_whisper_size_label()
        self._auto_save()

    def _on_ui_lang_changed(self):
        lang = self._ui_lang_combo.currentData()
        self._current_settings["ui_lang"] = lang
        _save_settings(self._current_settings)
        from i18n import set_lang

        set_lang(lang)
        self._row_ui_lang.set_desc(t("hint_restart"))

    def _transcript_dir_text(self):
        return str(Path(self._transcript_dir) if self._transcript_dir else transcripts_dir())

    def _open_transcripts_folder(self):
        path = Path(self._transcript_dir_text())
        path.mkdir(parents=True, exist_ok=True)
        os.startfile(str(path))

    def _choose_transcript_dir(self):
        from PySide6.QtWidgets import QFileDialog
        path = QFileDialog.getExistingDirectory(self, t("row_transcript_dir"), self._transcript_dir_text())
        if path:
            self._set_transcript_dir(path)

    def _set_transcript_dir(self, path):
        self._transcript_dir = path
        self._transcript_dir_row.set_desc(self._transcript_dir_text())
        self._transcript_dir_reset.setVisible(bool(path))
        self._auto_save()

    def _open_transcripts(self):
        from transcript_view import TranscriptDialog
        TranscriptDialog.open(transcripts_dir() / transcript_writer.DB_NAME, self)

    def _check_update(self):
        self._update_btn.setEnabled(False)
        self._about_row.set_desc(t("update_checking"))

        def run():
            import updater

            try:
                self._update_result.emit(updater.check_for_update())
            except Exception as e:
                self._update_result.emit(e)

        threading.Thread(target=run, daemon=True).start()

    def _on_update_result(self, r):
        import updater
        from paths import is_frozen

        self._update_btn.setEnabled(True)
        if isinstance(r, Exception):
            self._about_row.set_desc(t("update_failed").format(error=r))
            return
        if r is None:
            self._about_row.set_desc(t("update_latest") if is_frozen() else t("update_dev"))
            return
        self._about_row.set_desc(t("update_found").format(version=r.version))
        import changelog
        from dialogs import ChangelogDialog

        notes = changelog.parse(changelog.notes_for_lang(r.notes_markdown, get_lang()))
        sub = t("changelog_current").format(version=app_version()) if app_version() else ""
        box = ChangelogDialog(
            t("update_found").format(version=r.version), notes, self, sub, 0,
            t("btn_update_now"), t("btn_update_later"),
        )
        if not box.exec():
            self._about_row.set_desc(self._about_desc)
            return
        self._update_btn.setEnabled(False)
        self._about_row.set_desc(t("update_downloading"))

        def run():
            try:
                if updater.download_update(r):
                    self._update_downloaded.emit(r)
                else:
                    self._update_result.emit(None)
            except Exception as e:
                self._update_result.emit(e)

        threading.Thread(target=run, daemon=True).start()

    def _on_update_downloaded(self, info):
        def apply():
            import updater

            try:
                updater.apply_update(info)
            except Exception as e:
                log.error(f"Update handover failed: {e}")
                message(None, "LiveTranslate", t("update_failed").format(error=e))

        self.quit_requested.emit(apply)

    def _show_changelog(self):
        from dialogs import show_changelog

        show_changelog(self, app_version())

    def _uninstall(self):
        import subprocess

        text = t("dialog_uninstall_msg").format(path=transcripts_dir())
        if self._transcript_dir and not Path(self._transcript_dir).resolve().is_relative_to(
                (install_root() or transcripts_dir().parent).resolve()):
            text += "\n\n" + t("dialog_uninstall_keep").format(path=self._transcript_dir)
        box = MessageBox(t("dialog_uninstall_title"), text, self)
        box.yesButton.setText(t("btn_uninstall"))
        if not box.exec():
            return
        exe = uninstaller()

        def run():
            try:
                flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
                subprocess.Popen([str(exe), "uninstall"], cwd=str(exe.parent.parent), creationflags=flags, close_fds=True)
            except Exception as e:
                log.error(f"Uninstall failed to start: {e}")
                message(None, "LiveTranslate", t("uninstall_failed").format(error=e))
                return
            log.info("Uninstaller started")

        self.quit_requested.emit(run)

    def install_local_model(self):
        self.show()
        self.raise_()
        self.activateWindow()
        self.switchTo(self._pages[0][0])
        QTimer.singleShot(200, self._install_local_model)

    def _on_page_changed(self, *_):
        page = self.stackedWidget.currentWidget()
        if page is self._system_page:
            self._refresh_cache()
        elif page is self._asr_page:
            self._load_devices()

    def _refresh_cache(self):
        self._storage_row.set_desc(t("scanning"))

        settings = dict(self._current_settings)
        settings["asr_engine"] = self._engine()
        settings["funasr_model"] = self._selected_funasr_model()
        settings["whisper_model_size"] = self._selected_whisper_model()
        settings["hub"] = self._hub_combo.currentData()

        def _scan():
            entries = scan_storage(settings)
            for e in entries:
                e["size"] = dir_size(e["path"])
            self._cache_result.emit(entries)

        threading.Thread(target=_scan, daemon=True).start()

    def _on_cache_result(self, results):
        while self._cache_lay.count():
            w = self._cache_lay.takeAt(0).widget()
            if w:
                w.deleteLater()
        self._cache_entries = results
        total = sum(e["size"] for e in results)
        hubs = {
            "ms": "ModelScope",
            "hf": "HuggingFace",
            "github": "GitHub",
            "onnx": "ONNX",
            "local": t("storage_local"),
            "torch": "Torch Hub",
        }
        for e in results:
            desc = hubs.get(e["hub"], e["hub"])
            if e["duplicate"]:
                desc = f"{desc}  {t('storage_duplicate')}"
            row = Row(e["name"], desc, muted(CaptionLabel(format_size(e["size"]))))
            if e["in_use"]:
                row.add(InfoBadge.success(t("badge_active")))
            else:
                b = TransparentToolButton(FIF.DELETE)
                b.setToolTip(t("menu_delete"))
                b.clicked.connect(lambda _=False, entry=e: self._delete_entries([entry]))
                row.add(b)
            self._cache_lay.addWidget(row)
        self._dedupe_btn.setVisible(any(e["duplicate"] for e in results))
        self._storage_row.set_desc(
            t("cache_total").format(size=format_size(total), count=len(results)) if results else t("no_cached_models")
        )

    def _confirm_delete(self, entries) -> bool:
        size = format_size(sum(e["size"] for e in entries))
        names = "\n".join(f"{e['name']} ({e['hub']})" for e in entries)
        box = MessageBox(t("dialog_delete_model_title"), f"{names}\n\n{size}", self)
        return bool(box.exec())

    def _delete_entries(self, entries):
        if not entries or not self._confirm_delete(entries):
            return
        for e in entries:
            try:
                delete_storage_entry(e)
            except Exception as ex:
                log.error(f"Failed to delete {e['path']}: {ex}")
        self._refresh_cache()

    def _remove_duplicates(self):
        self._delete_entries([e for e in self._cache_entries if e["duplicate"] and not e["in_use"]])

    def _delete_all_and_exit(self):
        if not self._cache_entries:
            return
        total = sum(e["size"] for e in self._cache_entries)
        box = MessageBox(
            t("dialog_delete_title"),
            t("dialog_delete_msg").format(count=len(self._cache_entries), size=format_size(total)),
            self,
        )
        if not box.exec():
            return
        entries = list(self._cache_entries)

        def run():
            for e in entries:
                try:
                    delete_storage_entry(e)
                except Exception as ex:
                    log.error(f"Failed to delete {e['path']}: {ex}")

        self.quit_requested.emit(run)

    def flush_pending(self):
        """Save debounced edits now (on quit) without re-applying them to the app."""
        self._subtitle_widget.flush_pending()
        prompt = self._prompt_debounce.isActive()
        save = self._save_timer.isActive()
        if not (prompt or save):
            return
        self._prompt_debounce.stop()
        self._save_timer.stop()
        blocked = self.blockSignals(True)
        try:
            if prompt:
                self._apply_prompt()
            if save:
                self._do_auto_save()
        finally:
            self.blockSignals(blocked)

    def _auto_save(self, *_):
        if not self._loading:
            self._save_timer.start()

    def _do_auto_save(self):
        self._apply_settings()
        _save_settings(self._current_settings)

    def _apply_settings(self):
        s = self._current_settings
        s["asr_language"] = self._asr_lang.currentData() or "auto"
        s["target_language"] = self._target_lang.currentData() or s.get("target_language", "zh")
        s["asr_engine"] = self._engine()
        s["funasr_model"] = self._selected_funasr_model()
        s["sherpa_model"] = self._selected_sherpa_model()
        url = self._remote_url_edit.text().strip()
        if url:
            s["remote_asr_url"] = url
        s["whisper_model_size"] = self._selected_whisper_model()
        s["asr_device"] = self._asr_device.currentText().split(" (")[0]
        audio = self._audio_device.currentData()
        s["audio_device"] = audio if audio else None
        mic = self._mic_device.currentData()
        s["mic_device"] = mic if mic else None
        s["hub"] = self._hub_combo.currentData()
        s["vad_mode"] = self._vad_mode.currentData()
        s["sensevoice_pad_seconds"] = round(self._sensevoice_pad_seconds.value(), 2)
        s["whisper_pad_seconds"] = round(self._whisper_pad_seconds.value(), 2)
        prompt = self._prompt_edit.toPlainText().strip()
        if prompt:
            s["system_prompt"] = prompt
        s["timeout"] = self._timeout_spin.value()
        s["subtitle_stability"] = self._stability.currentData() or "realtime"
        s["anki_url"] = self._anki_url.text().strip()
        s["anki_deck"] = self._anki_deck.text().strip()
        s["anki_model"] = self._anki_model.text().strip()
        s["anki_front"] = self._anki_front.text()
        s["anki_back"] = self._anki_back.text()
        s["min_speech_duration"] = round(self._min_speech.value(), 2)
        s["max_speech_duration"] = round(self._max_speech.value(), 2)
        s["max_speech_mode"] = self._max_speech_mode.currentData() or "auto"
        s["silence_mode"] = self._silence_mode.currentData() or "auto"
        s["silence_duration"] = round(self._silence_duration.value(), 2)
        s["incremental_asr"] = self._incremental_asr_cb.isChecked()
        s["interim_interval"] = round(self._interim_interval_spin.value(), 2)
        s["asr_stabilization"] = self._stabilization.currentData() or "agreement"
        s.pop("auto_save_transcript", None)
        s["transcript_save"] = self._auto_save_transcript_cb.isChecked()
        s["transcript_formats"] = [f for f, cb in self._transcript_formats.items() if cb.isChecked()]
        s["transcript_split"] = self._transcript_split.currentData()
        s["transcript_content"] = self._transcript_content.currentData()
        s["transcript_keep_days"] = self._transcript_keep.currentData()
        s["transcript_dir"] = self._transcript_dir
        s["theme_mode"] = self._theme_mode.currentData()
        s["style"] = self._collect_style()
        safe = {k: v for k, v in s.items() if k not in ("models", "system_prompt", "custom_prompt")}
        log.info(f"Settings applied: {safe}")
        self.settings_changed.emit(dict(s))

    def get_settings(self):
        return dict(self._current_settings)

    def update_settings(self, values: dict):
        self._current_settings.update(values)
        _save_settings(self._current_settings)

    def set_asr_engine(self, engine: str, funasr_model: str | None = None):
        values = {"asr_engine": engine}
        if funasr_model:
            values["funasr_model"] = funasr_model
        for c, v in ((self._asr_engine, engine), (self._funasr_model_combo, funasr_model)):
            i = c.findData(v) if v else -1
            if i >= 0:
                c.blockSignals(True)
                c.setCurrentIndex(i)
                c.blockSignals(False)
        self._update_engine_rows()
        self.update_settings(values)

    def get_active_model(self) -> dict | None:
        models = self._current_settings.get("models", [])
        idx = self._current_settings.get("active_model", 0)
        return models[idx] if 0 <= idx < len(models) else None

