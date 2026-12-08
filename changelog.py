import html
import re
from pathlib import Path

from paths import bundle_dir

ISSUES_URL = "https://github.com/TheDeathDragon/LiveTranslate/issues/"
MORE_HREF = "lt:all"
_MARK = "<!-- lang:{} -->"
_MARK_RE = re.compile(r"<!-- lang:([a-z]+) -->")


def changelog_path(lang: str, root: Path | None = None) -> Path:
    base = (root or bundle_dir()) / "i18n"
    path = base / f"CHANGELOG_{lang}.md"
    return path if path.exists() else base / "CHANGELOG_en.md"


def parse(text: str) -> list[tuple[str, list[str]]]:
    sections: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("## "):
            sections.append((s[3:].strip(), []))
        elif sections and s and not s.startswith("#"):
            sections[-1][1].append(s[2:].strip() if s.startswith("- ") else s)
    return sections


def load(lang: str, root: Path | None = None) -> list[tuple[str, list[str]]]:
    path = changelog_path(lang, root)
    return parse(path.read_text("utf-8")) if path.exists() else []


def to_markdown(sections) -> str:
    return "\n\n".join(f"## {title}\n" + "\n".join(f"- {i}" for i in items) for title, items in sections)


def release_notes(root: Path | None = None) -> str:
    parts = []
    for lang in ("zh", "en"):
        latest = load(lang, root)[:1]
        if latest:
            parts.append(f"{_MARK.format(lang)}\n{to_markdown(latest)}")
    return "\n\n".join(parts)


def notes_for_lang(notes: str, lang: str) -> str:
    found = {}
    marks = list(_MARK_RE.finditer(notes))
    for m, nxt in zip(marks, marks[1:] + [None]):
        found[m.group(1)] = notes[m.end(): nxt.start() if nxt else len(notes)].strip()
    if not found:
        return notes.strip()
    return found.get(lang) or found.get("en") or next(iter(found.values()))


def _inline(item: str) -> str:
    lead = ""
    m = re.match(r"^(.{2,48}?)(:\s|：)", item)
    if m and "**" not in item[: m.end()] and "`" not in item[: m.end()]:
        lead, item = m.group(1), item[m.end():]
    text = html.escape(item)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`(.+?)`", r"<code>\1</code>", text)
    text = re.sub(r"#(\d+)\b", rf'<a href="{ISSUES_URL}\1">#\1</a>', text)
    if lead:
        lead = re.sub(r"#(\d+)\b", rf'<a href="{ISSUES_URL}\1">#\1</a>', html.escape(lead))
        return f"<b>{lead}</b><br>{text}"
    return text


def to_html(sections, accent: str, dim: str, more: int = 0, more_text: str = "") -> str:
    out = [f"<style>a {{ color: {accent}; text-decoration: none; }} code {{ font-family: Consolas; }}</style>"]
    for i, (title, items) in enumerate(sections):
        top = 4 if i == 0 else 22
        out.append(
            f'<p style="margin-top:{top}px; margin-bottom:6px; font-size:15px; font-weight:600; color:{accent};">'
            f"{html.escape(title)}</p>"
        )
        for item in items:
            out.append(f'<p style="margin-top:0; margin-bottom:10px; line-height:150%;">{_inline(item)}</p>')
    if more:
        out.append(f'<p style="margin-top:16px; color:{dim};"><a href="{MORE_HREF}">{html.escape(more_text)}</a></p>')
    return "\n".join(out)
