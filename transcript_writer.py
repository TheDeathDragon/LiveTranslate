"""Transcript history: every finished message goes to a SQLite store and,
optionally, to live TXT/SRT/CSV files (daily or per session)."""

import csv
import io
import logging
import re
import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path

log = logging.getLogger("LiveTranslate.Transcript")

FORMATS = ("txt", "srt", "csv")
SPLITS = ("daily", "session")
CONTENTS = ("both", "translation", "original")
KEEP_DAYS = (0, 90, 30, 7)
DB_NAME = "transcripts.db"
_STALE_S = 30.0
_OWN_FILE_RE = re.compile(
    r"^livetrans_(\d{4}-\d{2}-\d{2}(_\d{6})?\.(txt|srt|csv)|\d{8}_\d{6}_(original|translation|all)\.txt)$"
)


def options(settings: dict) -> dict:
    s = settings or {}
    formats = [f for f in s.get("transcript_formats", ["txt"]) if f in FORMATS]
    return {
        "enabled": bool(s.get("transcript_save", s.get("auto_save_transcript", True))),
        "formats": formats,
        "split": s.get("transcript_split") if s.get("transcript_split") in SPLITS else "daily",
        "content": s.get("transcript_content") if s.get("transcript_content") in CONTENTS else "both",
        "keep_days": int(s.get("transcript_keep_days", 0) or 0),
        "folder": s.get("transcript_dir", "") or "",
    }


def _clock(ts):
    return datetime.fromtimestamp(ts).strftime("%H:%M:%S")


def _lines(e, content):
    orig, tr = e["original"], e.get("translation") or ""
    if content == "original":
        return [orig]
    if content == "translation":
        return [tr or orig]
    return [orig, tr] if tr else [orig]


def txt_block(e, content):
    lines = _lines(e, content)
    head = f"[{_clock(e['ts'])}] {lines[0]}\n"
    if len(lines) == 2:
        return f"{head}  -> {lines[1]}\n\n"
    return head + ("\n" if content == "both" else "")


def csv_row(e, content):
    return [
        datetime.fromtimestamp(e["ts"]).strftime("%Y-%m-%d %H:%M:%S"),
        e.get("lang") or "",
        e["original"] if content != "translation" else "",
        (e.get("translation") or "") if content != "original" else "",
    ]


CSV_HEADER = ["time", "language", "original", "translation"]


def _srt_time(sec):
    ms = max(0, round(sec * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def srt_end(e, next_ts=None):
    text = " ".join(_lines(e, "both"))
    end = e["ts"] + min(8.0, max(e.get("dur") or 0.0, 1.0 + 0.06 * len(text)))
    if next_ts is not None:
        end = min(end, next_ts - 0.05)
    return max(end, e["ts"] + 0.5)


def srt_block(index, e, origin, end, content):
    lines = _lines(e, content)
    if len(lines) == 2:
        lines = [lines[1], lines[0]]
    return f"{index}\n{_srt_time(e['ts'] - origin)} --> {_srt_time(end - origin)}\n" + "\n".join(lines) + "\n\n"


def render(entries, fmt, content, origin=None):
    """Whole-file text for an export; entries sorted by time."""
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(CSV_HEADER)
        for e in entries:
            w.writerow(csv_row(e, content))
        return "﻿" + buf.getvalue()
    if fmt == "srt":
        origin = entries[0]["ts"] if origin is None and entries else origin
        out = []
        for i, e in enumerate(entries):
            nxt = entries[i + 1]["ts"] if i + 1 < len(entries) else None
            out.append(srt_block(i + 1, e, origin, srt_end(e, nxt), content))
        return "".join(out)
    out, day = [], None
    for e in entries:
        d = datetime.fromtimestamp(e["ts"]).strftime("%Y-%m-%d")
        if d != day:
            out.append(("\n" if out else "") + f"--- {d} ---\n\n")
            day = d
        out.append(txt_block(e, content))
    return "".join(out)


class TranscriptStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None, timeout=5)
        self._db.row_factory = sqlite3.Row
        with self._lock:
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.executescript(
                "CREATE TABLE IF NOT EXISTS sessions (id INTEGER PRIMARY KEY, started REAL NOT NULL, ended REAL);"
                "CREATE TABLE IF NOT EXISTS entries (id INTEGER PRIMARY KEY, session INTEGER NOT NULL,"
                " ts REAL NOT NULL, dur REAL, lang TEXT, original TEXT NOT NULL, translation TEXT);"
                "CREATE INDEX IF NOT EXISTS entries_session ON entries(session, ts);"
                "CREATE INDEX IF NOT EXISTS entries_ts ON entries(ts);"
            )

    def _exec(self, sql, args=()):
        with self._lock:
            return self._db.execute(sql, args).fetchall()

    def new_session(self, started: float) -> int:
        with self._lock:
            return self._db.execute("INSERT INTO sessions(started) VALUES (?)", (started,)).lastrowid

    def end_session(self, session: int, ended: float):
        self._exec("UPDATE sessions SET ended=? WHERE id=?", (ended, session))

    def add(self, session: int, started: float, e: dict):
        with self._lock:
            # The session row may have been deleted from the history window while still recording.
            self._db.execute("INSERT OR IGNORE INTO sessions(id, started) VALUES (?, ?)", (session, started))
            self._db.execute(
                "INSERT INTO entries(session, ts, dur, lang, original, translation) VALUES (?, ?, ?, ?, ?, ?)",
                (session, e["ts"], e.get("dur"), e.get("lang"), e["original"], e.get("translation") or None),
            )

    def sessions(self, query: str = ""):
        where, args = "", ()
        if query:
            where, args = "WHERE e.original LIKE ? OR e.translation LIKE ?", (f"%{query}%",) * 2
        rows = self._exec(
            "SELECT s.id, s.started, s.ended, COUNT(e.id) AS count, MIN(e.ts) AS first, MAX(e.ts) AS last"
            f" FROM sessions s JOIN entries e ON e.session = s.id {where}"
            " GROUP BY s.id ORDER BY s.started DESC",
            args,
        )
        return [dict(r) for r in rows]

    def entries(self, session_ids, query: str = ""):
        if not session_ids:
            return []
        marks = ",".join("?" * len(session_ids))
        sql = f"SELECT * FROM entries WHERE session IN ({marks})"
        args = list(session_ids)
        if query:
            sql += " AND (original LIKE ? OR translation LIKE ?)"
            args += [f"%{query}%"] * 2
        return [dict(r) for r in self._exec(sql + " ORDER BY ts", args)]

    def delete_sessions(self, session_ids):
        if not session_ids:
            return
        marks = ",".join("?" * len(session_ids))
        with self._lock:
            self._db.execute(f"DELETE FROM entries WHERE session IN ({marks})", list(session_ids))
            self._db.execute(f"DELETE FROM sessions WHERE id IN ({marks})", list(session_ids))

    def purge(self, before: float, keep_session=None):
        with self._lock:
            self._db.execute("DELETE FROM entries WHERE ts < ?", (before,))
            self._db.execute(
                "DELETE FROM sessions WHERE id IS NOT ? AND id NOT IN (SELECT DISTINCT session FROM entries)",
                (keep_session,),
            )

    def close(self):
        with self._lock:
            self._db.close()


class TranscriptWriter:
    def __init__(self, base_dir: Path):
        self._base_dir = Path(base_dir)
        self._lock = threading.RLock()
        self._opts = options({"transcript_save": False})
        self._store = None
        self._session = None
        self._started = time.time()
        self._order = []
        self._entries = {}
        self._files = {}
        self._srt_index = 0
        self._srt_hold = None

    @property
    def db_path(self) -> Path:
        return self._base_dir / DB_NAME

    def folder(self) -> Path:
        return Path(self._opts["folder"]) if self._opts["folder"] else self._base_dir

    def configure(self, settings: dict):
        opts = options(settings)
        with self._lock:
            if opts == self._opts:
                return
            files_changed = any(opts[k] != self._opts[k] for k in ("formats", "split", "content", "folder"))
            self._opts = opts
            if files_changed or not opts["enabled"]:
                self._close_files_locked()
            if opts["enabled"]:
                self._open_store_locked()
                self._purge_locked()

    def set_enabled(self, enabled: bool):
        self.configure({**self._settings_view(), "transcript_save": bool(enabled)})

    def _settings_view(self):
        o = self._opts
        return {"transcript_formats": o["formats"], "transcript_split": o["split"], "transcript_content": o["content"],
                "transcript_keep_days": o["keep_days"], "transcript_dir": o["folder"]}

    def _open_store_locked(self):
        if self._store is not None:
            return
        try:
            self._store = TranscriptStore(self.db_path)
        except (OSError, sqlite3.Error) as e:
            log.error(f"Failed to open transcript store {self.db_path}: {e}")

    def _purge_locked(self):
        days = self._opts["keep_days"]
        if days <= 0:
            return
        cutoff = time.time() - days * 86400
        if self._store is not None:
            try:
                self._store.purge(cutoff, self._session)
            except sqlite3.Error as e:
                log.warning(f"Transcript purge failed: {e}")
        open_paths = {p for p, _ in self._files.values()}
        for folder in {self._base_dir, self.folder()}:
            try:
                for p in folder.iterdir():
                    if _OWN_FILE_RE.match(p.name) and p not in open_paths and p.stat().st_mtime < cutoff:
                        p.unlink()
            except OSError as e:
                log.warning(f"Transcript file cleanup failed in {folder}: {e}")

    def write_original(self, msg_id: int, timestamp: str, original: str, lang: str = "", duration: float = 0.0):
        if not original:
            return
        with self._lock:
            if not self._opts["enabled"]:
                return
            now = time.time()
            self._entries[msg_id] = {"ts": now - max(0.0, duration), "dur": duration, "lang": lang,
                                     "original": original, "translation": "", "done": False, "seen": now}
            self._order.append(msg_id)

    def write_translation(self, msg_id: int, translation: str):
        self._finish(msg_id, translation)

    def finalize_no_translation(self, msg_id: int):
        self._finish(msg_id, "")

    def _finish(self, msg_id, translation):
        with self._lock:
            e = self._entries.get(msg_id)
            if e is None or e["done"]:
                return
            e["translation"] = translation or ""
            e["done"] = True
            self._release_locked()

    def _release_locked(self, force=False):
        now = time.time()
        while self._order:
            e = self._entries[self._order[0]]
            if not (e["done"] or force or now - e["seen"] > _STALE_S):
                break
            self._entries.pop(self._order.pop(0))
            self._emit_locked(e)

    def _emit_locked(self, e):
        if self._store is not None:
            try:
                if self._session is None:
                    self._session = self._store.new_session(self._started)
                self._store.add(self._session, self._started, e)
            except sqlite3.Error as ex:
                log.warning(f"Transcript store write failed: {ex}")
        for fmt in self._opts["formats"]:
            try:
                self._write_file_locked(fmt, e)
            except OSError as ex:
                log.warning(f"Transcript write failed ({fmt}): {ex}")

    def _path_for(self, fmt, ts):
        if fmt == "srt" or self._opts["split"] == "session":
            stamp = datetime.fromtimestamp(self._started).strftime("%Y-%m-%d_%H%M%S")
        else:
            stamp = datetime.fromtimestamp(ts).strftime("%Y-%m-%d")
        return self.folder() / f"livetrans_{stamp}.{fmt}"

    def _file_locked(self, fmt, ts):
        path = self._path_for(fmt, ts)
        cur = self._files.get(fmt)
        if cur and cur[0] == path:
            return cur[1], False
        if cur:
            cur[1].close()
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists() or path.stat().st_size == 0
        if fmt == "srt" and new:
            self._srt_index = 0
        fp = open(path, "a", encoding="utf-8", newline="", buffering=1)
        self._files[fmt] = (path, fp)
        if fmt == "csv" and new:
            fp.write("﻿")
            csv.writer(fp, lineterminator="\n").writerow(CSV_HEADER)
        return fp, True

    def _write_file_locked(self, fmt, e):
        content = self._opts["content"]
        if fmt == "srt":
            if self._srt_hold is not None:
                self._flush_srt_locked(e["ts"])
            self._srt_hold = e
            return
        fp, opened = self._file_locked(fmt, e["ts"])
        if fmt == "csv":
            csv.writer(fp, lineterminator="\n").writerow(csv_row(e, content))
            return
        if opened:
            sep = "\n" if fp.tell() > 0 else ""
            fp.write(f"{sep}--- {datetime.fromtimestamp(e['ts']).strftime('%Y-%m-%d %H:%M:%S')} ---\n\n")
        fp.write(txt_block(e, content))

    def _flush_srt_locked(self, next_ts=None):
        e, self._srt_hold = self._srt_hold, None
        if e is None:
            return
        fp, _ = self._file_locked("srt", e["ts"])
        self._srt_index += 1
        fp.write(srt_block(self._srt_index, e, self._started, srt_end(e, next_ts), self._opts["content"]))

    def _close_files_locked(self):
        try:
            self._flush_srt_locked()
        except OSError as e:
            log.warning(f"Transcript write failed (srt): {e}")
        for _, fp in self._files.values():
            try:
                fp.close()
            except OSError:
                pass
        self._files.clear()

    def close(self):
        with self._lock:
            self._release_locked(force=True)
            self._close_files_locked()
            if self._store is not None:
                try:
                    if self._session is not None:
                        self._store.end_session(self._session, time.time())
                    self._store.close()
                except sqlite3.Error:
                    pass
                self._store = None
            self._session = None
