import logging
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QAbstractItemView, QFileDialog, QHBoxLayout, QHeaderView, QListWidgetItem, QSplitter, QTableWidgetItem,
)
from qfluentwidgets import (
    FluentIcon as FIF, InfoBar, ListWidget, MessageBox, PrimaryPushButton, PushButton, SearchLineEdit,
    TableWidget, TransparentToolButton,
)

import transcript_writer as tw
from i18n import t
from ui_kit import FluentDialog, Row, combo

log = logging.getLogger("LiveTranslate.Transcript")

_MAX_ROWS = 5000


def _day(ts):
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d")


def _stamp(ts):
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d_%H%M%S")


class _ExportDialog(FluentDialog):
    def __init__(self, parent):
        super().__init__(parent, t("export_title"))
        self.fmt = combo([(f, f.upper()) for f in tw.FORMATS], "txt", 180)
        self.content = combo([(c, t(f"content_{c}")) for c in tw.CONTENTS], "both", 180)
        self.body.addWidget(Row(t("row_format"), None, self.fmt))
        self.body.addWidget(Row(t("row_transcript_content"), None, self.content))
        ok, cancel = PrimaryPushButton(t("btn_export")), PushButton(t("btn_cancel"))
        ok.clicked.connect(self.accept)
        cancel.clicked.connect(self.reject)
        self.add_buttons(ok, cancel)
        self.resize(420, self.sizeHint().height())


class TranscriptDialog(FluentDialog):
    _instance = None

    @classmethod
    def open(cls, db_path, parent=None):
        dlg = cls._instance
        if dlg is None:
            dlg = cls(db_path, parent)
            cls._instance = dlg
        dlg.reload()
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()
        return dlg

    def __init__(self, db_path, parent=None):
        super().__init__(parent, t("transcripts_title"))
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.destroyed.connect(lambda: setattr(TranscriptDialog, "_instance", None))
        self._store = tw.TranscriptStore(Path(db_path))
        self._sessions = []

        bar = QHBoxLayout()
        self._search = SearchLineEdit()
        self._search.setPlaceholderText(t("transcripts_search"))
        self._search.setMinimumWidth(260)
        self._search_timer = QTimer(self, singleShot=True, interval=250, timeout=self.reload)
        self._search.textChanged.connect(lambda _: self._search_timer.start())
        bar.addWidget(self._search)
        refresh = TransparentToolButton(FIF.SYNC)
        refresh.setToolTip(t("btn_refresh"))
        refresh.clicked.connect(self.reload)
        bar.addWidget(refresh)
        bar.addStretch(1)
        self._export_btn = PushButton(FIF.SAVE, t("btn_export"))
        self._export_btn.clicked.connect(self._export)
        self._delete_btn = PushButton(FIF.DELETE, t("btn_delete"))
        self._delete_btn.clicked.connect(self._delete)
        bar.addWidget(self._export_btn)
        bar.addWidget(self._delete_btn)
        self.body.addLayout(bar)

        split = QSplitter(Qt.Orientation.Horizontal)
        self._list = ListWidget()
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._list.itemSelectionChanged.connect(self._load_entries)
        self._table = TableWidget()
        self._table.setColumnCount(3)
        self._table.setHorizontalHeaderLabels([t("col_time"), t("col_original"), t("col_translation")])
        self._table.verticalHeader().hide()
        self._table.setWordWrap(True)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.setBorderVisible(True)
        header = self._table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        split.addWidget(self._list)
        split.addWidget(self._table)
        split.setStretchFactor(1, 1)
        split.setSizes([260, 700])
        self.body.addWidget(split, 1)
        self.resize(1000, 640)

    def _query(self):
        return self._search.text().strip()

    def reload(self):
        selected = set(self._selected_ids())
        self._sessions = self._store.sessions(self._query())
        self._list.blockSignals(True)
        self._list.clear()
        for s in self._sessions:
            item = QListWidgetItem(t("transcripts_session").format(
                date=_day(s["started"]), time=datetime.fromtimestamp(s["started"]).strftime("%H:%M"), count=s["count"]))
            item.setData(Qt.ItemDataRole.UserRole, s["id"])
            self._list.addItem(item)
            item.setSelected(s["id"] in selected)
        if self._sessions and not self._list.selectedItems():
            self._list.setCurrentRow(0)
        self._list.blockSignals(False)
        self._load_entries()

    def _selected_ids(self):
        return [i.data(Qt.ItemDataRole.UserRole) for i in self._list.selectedItems()]

    def _load_entries(self):
        ids = self._selected_ids()
        rows = self._store.entries(ids, self._query())[:_MAX_ROWS]
        self._export_btn.setEnabled(bool(ids))
        self._delete_btn.setEnabled(bool(ids))
        self._table.setRowCount(len(rows))
        multi_day = len({_day(e["ts"]) for e in rows}) > 1
        for r, e in enumerate(rows):
            when = datetime.fromtimestamp(e["ts"]).strftime("%m-%d %H:%M:%S" if multi_day else "%H:%M:%S")
            for c, text in enumerate((when, e["original"], e["translation"] or "")):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
                self._table.setItem(r, c, item)
        self._table.resizeRowsToContents()
        if not rows:
            self._table.setRowCount(0)

    def _export(self):
        ids = self._selected_ids()
        if not ids:
            return
        dlg = _ExportDialog(self)
        if not dlg.exec():
            return
        fmt, content = dlg.fmt.currentData(), dlg.content.currentData()
        sessions = [s for s in self._sessions if s["id"] in ids]
        try:
            if fmt == "srt" and len(sessions) > 1:
                folder = QFileDialog.getExistingDirectory(self, t("export_title"))
                if not folder:
                    return
                for s in sessions:
                    entries = self._store.entries([s["id"]])
                    Path(folder, f"livetrans_{_stamp(s['started'])}.srt").write_text(
                        tw.render(entries, "srt", content, s["started"]), encoding="utf-8")
                target = folder
            else:
                first = min(s["started"] for s in sessions)
                name = f"livetrans_{_stamp(first) if fmt == 'srt' else _day(first)}.{fmt}"
                path, _ = QFileDialog.getSaveFileName(self, t("export_title"), name, f"{fmt.upper()} (*.{fmt})")
                if not path:
                    return
                origin = sessions[0]["started"] if fmt == "srt" else None
                Path(path).write_text(tw.render(self._store.entries(ids), fmt, content, origin), encoding="utf-8")
                target = path
        except OSError as e:
            InfoBar.error(t("export_title"), str(e), parent=self)
            return
        InfoBar.success(t("export_title"), t("transcripts_exported").format(path=target), parent=self, duration=4000)

    def _delete(self):
        ids = self._selected_ids()
        if not ids:
            return
        box = MessageBox(t("dialog_delete_transcripts_title"),
                         t("dialog_delete_transcripts_msg").format(n=len(ids)), self)
        if not box.exec():
            return
        self._store.delete_sessions(ids)
        self.reload()

    def closeEvent(self, e):
        self._store.close()
        super().closeEvent(e)
