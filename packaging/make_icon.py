"""Render app.ico and splash.png for the installer: python make_icon.py <out_dir>."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtGui import QGuiApplication

from app_icon import write_ico, write_splash

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
app = QGuiApplication(sys.argv[:1])
write_ico(out / "app.ico")
write_splash(out / "splash.png")
print(out / "app.ico")
