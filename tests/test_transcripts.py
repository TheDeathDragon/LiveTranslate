import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

import transcript_writer as tw


def _writer(tmp_path, **settings):
    w = tw.TranscriptWriter(tmp_path)
    w.configure({"transcript_save": True, **settings})
    return w


def _files(tmp_path):
    return sorted(p.name for p in tmp_path.iterdir() if p.name.startswith("livetrans_"))


def test_options_migrate_old_switch():
    assert tw.options({})["enabled"] is True
    assert tw.options({"auto_save_transcript": False})["enabled"] is False
    assert tw.options({})["formats"] == ["txt"]
    assert tw.options({"transcript_split": "x", "transcript_content": "y"})["split"] == "daily"


def test_no_files_until_first_line(tmp_path):
    w = _writer(tmp_path)
    w.close()
    assert _files(tmp_path) == []


def test_daily_txt_keeps_message_order(tmp_path):
    w = _writer(tmp_path)
    w.write_original(1, "t", "hello", "en", 1.0)
    w.write_original(2, "t", "same", "zh")
    w.finalize_no_translation(2)
    assert _files(tmp_path) == []
    w.write_translation(1, "你好")
    w.close()
    [name] = _files(tmp_path)
    assert name == f"livetrans_{time.strftime('%Y-%m-%d')}.txt"
    text = (tmp_path / name).read_text(encoding="utf-8")
    assert text.startswith("--- ")
    assert text.index("hello") < text.index("-> 你好") < text.index("same")
    store = tw.TranscriptStore(tmp_path / tw.DB_NAME)
    [s] = store.sessions()
    assert s["count"] == 2
    assert [e["translation"] for e in store.entries([s["id"]])] == ["你好", None]
    store.close()


def test_late_error_keeps_a_waiting_translation(tmp_path):
    w = _writer(tmp_path)
    w.write_original(1, "t", "first", "en")
    w.write_original(2, "t", "second", "en")
    w.write_translation(2, "第二")
    w.finalize_no_translation(2)
    w.write_translation(1, "第一")
    w.close()
    store = tw.TranscriptStore(tmp_path / tw.DB_NAME)
    [s] = store.sessions()
    assert [e["translation"] for e in store.entries([s["id"]])] == ["第一", "第二"]
    store.close()


def test_second_launch_appends_to_the_same_day(tmp_path):
    for i in range(2):
        w = _writer(tmp_path)
        w.write_original(1, "t", f"line{i}", "en")
        w.write_translation(1, f"tr{i}")
        w.close()
    [name] = _files(tmp_path)
    text = (tmp_path / name).read_text(encoding="utf-8")
    assert text.count("--- ") == 2 and "line0" in text and "line1" in text


def test_srt_csv_and_content(tmp_path):
    w = _writer(tmp_path, transcript_formats=["srt", "csv"], transcript_content="translation")
    for i in range(3):
        w.write_original(i, "t", f"orig {i}", "ja", 2.0)
        w.write_translation(i, f"trans {i}")
    w.close()
    names = _files(tmp_path)
    assert len(names) == 2 and not any(n.endswith(".txt") for n in names)
    srt = (tmp_path / next(n for n in names if n.endswith(".srt"))).read_text(encoding="utf-8")
    blocks = srt.strip().split("\n\n")
    assert [b.splitlines()[0] for b in blocks] == ["1", "2", "3"]
    assert "orig" not in srt and "trans 2" in srt
    assert " --> " in blocks[0].splitlines()[1]
    raw = (tmp_path / next(n for n in names if n.endswith(".csv"))).read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf") and raw.count(b"\xef\xbb\xbf") == 1
    rows = raw.decode("utf-8-sig").splitlines()
    assert rows[0] == "time,language,original,translation" and rows[1].endswith(",ja,,trans 0")


def test_disabled_writes_nothing(tmp_path):
    w = tw.TranscriptWriter(tmp_path)
    w.configure({"transcript_save": False})
    w.write_original(1, "t", "x")
    w.write_translation(1, "y")
    w.close()
    assert list(tmp_path.iterdir()) == []


def test_unfinished_message_is_saved_on_close(tmp_path):
    w = _writer(tmp_path)
    w.write_original(1, "t", "pending one")
    w.close()
    assert "pending one" in (tmp_path / _files(tmp_path)[0]).read_text(encoding="utf-8")


def test_retention_only_removes_own_old_files(tmp_path):
    old = time.time() - 40 * 86400
    for name in ("livetrans_2020-01-01.txt", "livetrans_20200101_000000_all.txt", "notes.txt"):
        p = tmp_path / name
        p.write_text("x")
        os.utime(p, (old, old))
    store = tw.TranscriptStore(tmp_path / tw.DB_NAME)
    sid = store.new_session(old)
    store.add(sid, old, {"ts": old, "original": "ancient"})
    store.close()
    w = _writer(tmp_path, transcript_keep_days=30)
    w.close()
    assert _files(tmp_path) == [] and (tmp_path / "notes.txt").exists()
    store = tw.TranscriptStore(tmp_path / tw.DB_NAME)
    assert store.sessions() == []
    store.close()


def test_render_txt_and_srt():
    t0 = 1_700_000_000.0
    entries = [{"ts": t0, "dur": 1.0, "original": "a", "translation": "A"},
               {"ts": t0 + 1.5, "dur": 4.0, "original": "b", "translation": ""}]
    txt = tw.render(entries, "txt", "both")
    assert "  -> A" in txt and txt.count("--- ") == 1
    srt = tw.render(entries, "srt", "both")
    assert srt.startswith("1\n00:00:00,000 --> 00:00:01,180\nA\na\n\n2\n00:00:01,500")


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_history_dialog_search_and_delete(tmp_path, qapp, monkeypatch):
    import transcript_view
    store = tw.TranscriptStore(tmp_path / tw.DB_NAME)
    for n in range(2):
        sid = store.new_session(1_700_000_000.0 + n * 3600)
        for i in range(3):
            store.add(sid, 0, {"ts": 1_700_000_000.0 + n * 3600 + i, "original": f"s{n} line {i}", "translation": f"译{n}{i}"})
    store.close()
    dlg = transcript_view.TranscriptDialog(tmp_path / tw.DB_NAME)
    dlg.reload()
    assert dlg._list.count() == 2 and dlg._table.rowCount() == 3
    dlg._search.setText("s0 line 1")
    dlg.reload()
    assert dlg._list.count() == 1 and dlg._table.rowCount() == 1
    dlg._search.setText("")
    dlg.reload()
    dlg._list.selectAll()
    assert dlg._table.rowCount() == 6
    monkeypatch.setattr(transcript_view.MessageBox, "exec", lambda self: True)
    dlg._delete()
    assert dlg._list.count() == 0 and dlg._table.rowCount() == 0
    dlg.close()
