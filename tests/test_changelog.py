import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import changelog

SAMPLE = """# Changelog

## 2026-12-08
- New thing (#54): details with `code` and **bold**
- Plain item without a lead

## 2026-08-17
- Older item
"""


def test_parse_sections_and_items():
    secs = changelog.parse(SAMPLE)
    assert [s[0] for s in secs] == ["2026-12-08", "2026-08-17"]
    assert secs[0][1][1] == "Plain item without a lead"


def test_html_bolds_lead_links_issues_and_limits_versions():
    secs = changelog.parse(SAMPLE)
    out = changelog.to_html(secs[:1], "#2f6fed", "#999", 1, "Show 1 earlier versions")
    assert "<b>New thing (<a href=\"https://github.com/TheDeathDragon/LiveTranslate/issues/54\">#54</a>)</b>" in out
    assert "<code>code</code>" in out and "<b>bold</b>" in out
    assert changelog.MORE_HREF in out
    assert "Older item" not in out


def test_html_escapes_markup():
    out = changelog.to_html([("v", ["a <script> b"])], "#000", "#999")
    assert "<script>" not in out and "&lt;script&gt;" in out


def test_release_notes_pick_the_ui_language(tmp_path):
    (tmp_path / "i18n").mkdir()
    (tmp_path / "i18n" / "CHANGELOG_zh.md").write_text("## 1.0\n- 中文\n\n## 0.9\n- 旧\n", encoding="utf-8")
    (tmp_path / "i18n" / "CHANGELOG_en.md").write_text("## 1.0\n- English\n", encoding="utf-8")
    notes = changelog.release_notes(tmp_path)
    assert "旧" not in notes
    assert changelog.parse(changelog.notes_for_lang(notes, "zh"))[0][1] == ["中文"]
    assert changelog.parse(changelog.notes_for_lang(notes, "en"))[0][1] == ["English"]
    assert changelog.parse(changelog.notes_for_lang(notes, "ja"))[0][1] == ["English"]
    assert changelog.notes_for_lang("## 1.0\n- raw", "zh") == "## 1.0\n- raw"


def test_bundled_changelogs_parse():
    for lang in ("zh", "en"):
        secs = changelog.load(lang)
        assert secs and all(items for _, items in secs)


def test_changelog_dialog_expands_to_all_versions():
    from PySide6.QtCore import QUrl
    from PySide6.QtWidgets import QApplication

    QApplication.instance() or QApplication([])
    from dialogs import ChangelogDialog

    secs = changelog.load("en")
    dlg = ChangelogDialog("Changelog", secs, None, "Current version 1.0", 2)
    first = dlg._view.toPlainText()
    assert secs[0][0] in first and secs[-1][0] not in first
    dlg._on_link(QUrl(changelog.MORE_HREF))
    assert secs[-1][0] in dlg._view.toPlainText()
    dlg.close()
