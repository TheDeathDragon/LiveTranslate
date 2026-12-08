import struct
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap

ICON_SIZES = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)


def icon_pixmap(size: int) -> QPixmap:
    pix = QPixmap(size, size)
    pix.fill(QColor(0, 0, 0, 0))
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    k = size / 64
    p.setBrush(QColor(60, 130, 240))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawRoundedRect(QRectF(4 * k, 4 * k, 56 * k, 56 * k), 12 * k, 12 * k)
    p.setPen(QColor(255, 255, 255))
    font = QFont("Consolas")
    font.setPixelSize(max(7, round(size * 0.58)))
    font.setBold(True)
    p.setFont(font)
    p.drawText(pix.rect(), Qt.AlignmentFlag.AlignCenter, "LT")
    p.end()
    return pix


def create_app_icon() -> QIcon:
    icon = QIcon()
    for size in ICON_SIZES:
        icon.addPixmap(icon_pixmap(size))
    return icon


def _png_bytes(pix: QPixmap) -> bytes:
    data = QByteArray()
    buf = QBuffer(data)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    pix.save(buf, "PNG")
    buf.close()
    return bytes(data)


def write_ico(path: Path, sizes=(16, 20, 24, 32, 40, 48, 64, 128, 256)) -> None:
    blobs = [_png_bytes(icon_pixmap(s)) for s in sizes]
    head = struct.pack("<HHH", 0, 1, len(sizes))
    offset = 6 + 16 * len(sizes)
    entries = b""
    for size, blob in zip(sizes, blobs):
        dim = 0 if size >= 256 else size
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(blob), offset)
        offset += len(blob)
    Path(path).write_bytes(head + entries + b"".join(blobs))


def write_splash(path: Path, title: str = "LiveTranslate") -> None:
    w, h = 420, 220
    pix = QPixmap(w, h)
    pix.fill(QColor(0, 0, 0, 0))
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
    p.setBrush(QColor(28, 31, 40))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawRoundedRect(QRectF(0, 0, w, h), 16, 16)
    p.drawPixmap(int((w - 96) / 2), 34, icon_pixmap(96))
    p.setPen(QColor(236, 239, 244))
    font = QFont("Segoe UI")
    font.setPixelSize(26)
    font.setWeight(QFont.Weight.DemiBold)
    p.setFont(font)
    p.drawText(QRectF(0, 144, w, 40), Qt.AlignmentFlag.AlignCenter, title)
    p.end()
    pix.save(str(path), "PNG")
