"""Optional open-source CJK fonts, downloaded on demand into <MODELS_DIR>/fonts."""

import logging
import shutil
import threading
from pathlib import Path

from model_manager import MODELS_DIR

log = logging.getLogger("LiveTranslate.Fonts")

_GH = ("", "https://gh-proxy.com/", "https://ghproxy.net/")
_LXGW = "https://github.com/lxgw/LxgwWenKai/releases/download/v1.530/"
_NOTO = "notofonts/noto-cjk@Sans2.004/Sans/Variable/TTF/Subset/NotoSansSC-VF.ttf"

FONTS = {
    "noto-sans-sc": {
        "name": "Noto Sans SC",
        "family": "Noto Sans SC",
        "files": [{
            "filename": "NotoSansSC-VF.ttf",
            "size": 17773132,
            "sha256": "d68bafcb48a2707749396aa12bbbd833cb70401f3a9a689fd2902c7e0d295964",
            "urls": (
                f"https://cdn.jsdelivr.net/gh/{_NOTO}",
                "https://github.com/notofonts/noto-cjk/raw/Sans2.004/Sans/Variable/TTF/Subset/NotoSansSC-VF.ttf",
                "https://gh-proxy.com/https://github.com/notofonts/noto-cjk/raw/Sans2.004/Sans/Variable/TTF/Subset/NotoSansSC-VF.ttf",
            ),
        }],
    },
    "lxgw-wenkai": {
        "name": "LXGW WenKai",
        "family": "LXGW WenKai",
        "files": [
            {
                "filename": "LXGWWenKai-Regular.ttf",
                "size": 25928940,
                "sha256": "2d73eea94ad808999d90c0000c239a84a33b09d4bc6ab6c5b8bbf1eda8a7fc8b",
                "urls": tuple(f"{p}{_LXGW}LXGWWenKai-Regular.ttf" for p in _GH),
            },
            {
                "filename": "LXGWWenKai-Medium.ttf",
                "size": 25800076,
                "sha256": "f4b8a34d1f838fe411540cb7c97b1c384ac9738a876c4104500bc42508b2312a",
                "urls": tuple(f"{p}{_LXGW}LXGWWenKai-Medium.ttf" for p in _GH),
            },
        ],
    },
}

_registered: set[str] = set()


def fonts_dir() -> Path:
    return Path(MODELS_DIR) / "fonts"


def font_dir(font_id: str) -> Path:
    return fonts_dir() / font_id


def total_size(font_id: str) -> int:
    return sum(f["size"] for f in FONTS[font_id]["files"])


def is_installed(font_id: str) -> bool:
    d = font_dir(font_id)
    return all((d / f["filename"]).is_file() for f in FONTS[font_id]["files"])


def installed() -> list[str]:
    return [k for k in FONTS if is_installed(k)]


def install(font_id: str, progress=None, cancel: threading.Event | None = None, proxy: str = "system") -> None:
    from local_mt import download

    spec = FONTS[font_id]
    total = total_size(font_id)
    base = 0
    for f in spec["files"]:
        def on_progress(done, _n, _src, base=base):
            if progress:
                progress(base + done, total)

        download(
            f["urls"], font_dir(font_id) / f["filename"],
            sha256=f["sha256"], size=f["size"], progress=on_progress,
            cancel=cancel, proxy=proxy, first_connect_timeout=8.0,
        )
        base += f["size"]
    register(font_id)


def uninstall(font_id: str) -> None:
    shutil.rmtree(font_dir(font_id), ignore_errors=True)


def register(font_id: str) -> list[str]:
    """Add the font files to Qt's database; returns the families they provide."""
    from PySide6.QtGui import QFontDatabase

    fams: list[str] = []
    for f in FONTS[font_id]["files"]:
        path = font_dir(font_id) / f["filename"]
        key = str(path)
        if key in _registered or not path.is_file():
            continue
        fid = QFontDatabase.addApplicationFont(key)
        if fid < 0:
            log.warning(f"Failed to load font {path}")
            continue
        _registered.add(key)
        fams += QFontDatabase.applicationFontFamilies(fid)
    return fams


def register_installed() -> None:
    for k in installed():
        register(k)
