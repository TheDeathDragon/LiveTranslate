import hashlib

import pytest

import fonts
import local_mt


@pytest.fixture
def fake(tmp_path, monkeypatch):
    monkeypatch.setattr(fonts, "MODELS_DIR", tmp_path)
    blobs = {}
    spec = {"name": "T", "family": "T", "files": []}
    for name in ("a.ttf", "b.ttf"):
        data = name.encode() * 100
        blobs[name] = data
        spec["files"].append({
            "filename": name, "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), "urls": (f"mem://{name}",),
        })
    monkeypatch.setitem(fonts.FONTS, "t", spec)

    def download(urls, dest, *, sha256, size, progress, **_):
        data = blobs[urls[0].split("//")[1]]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        progress(size, size, urls[0])
        return dest

    monkeypatch.setattr(local_mt, "download", download)
    monkeypatch.setattr(fonts, "register", lambda fid: [])
    return tmp_path


def test_install_reports_cumulative_progress_and_uninstalls(fake):
    seen = []
    assert not fonts.is_installed("t")
    fonts.install("t", progress=lambda d, n: seen.append((d, n)))
    total = fonts.total_size("t")
    assert seen[-1] == (total, total)
    assert seen[0][0] < total
    assert fonts.is_installed("t") and "t" in fonts.installed()
    fonts.uninstall("t")
    assert not fonts.is_installed("t")


def test_catalog_entries_are_pinned():
    for spec in fonts.FONTS.values():
        for f in spec["files"]:
            assert len(f["sha256"]) == 64 and f["size"] > 0 and f["urls"]
