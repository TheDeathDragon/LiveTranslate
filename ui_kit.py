from PySide6.QtCore import Qt, Signal, QRectF
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QAbstractButton, QHBoxLayout, QVBoxLayout, QWidget
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    ComboBox,
    SimpleCardWidget,
    SmoothScrollArea,
    StrongBodyLabel,
    SwitchButton,
    TitleLabel,
    isDarkTheme,
)


def _muted(label):
    label.setTextColor(QColor(96, 96, 96), QColor(160, 160, 160))
    return label


class Page(SmoothScrollArea):
    def __init__(self, name: str, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName(name)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setStyleSheet("QScrollArea{background:transparent;border:none}")
        self.body = QWidget()
        self.body.setObjectName("pageBody")
        self.body.setStyleSheet("#pageBody{background:transparent}")
        self.lay = QVBoxLayout(self.body)
        self.lay.setContentsMargins(32, 20, 32, 28)
        self.lay.setSpacing(4)
        self.lay.addWidget(TitleLabel(title))
        self.lay.addSpacing(8)
        self.setWidget(self.body)
        self._finished = False

    def section(self, text: str):
        lbl = StrongBodyLabel(text)
        self.lay.addSpacing(14)
        self.lay.addWidget(lbl)
        self.lay.addSpacing(2)
        return lbl

    def add(self, w):
        self.lay.addWidget(w)
        return w

    def finish(self):
        if not self._finished:
            self.lay.addStretch(1)
            self._finished = True
        return self


class Row(SimpleCardWidget):
    def __init__(self, title: str, desc: str | None = None, control: QWidget | None = None, parent=None):
        super().__init__(parent)
        self.setBorderRadius(6)
        self._h = QHBoxLayout(self)
        self._h.setContentsMargins(16, 10, 14, 10)
        self._h.setSpacing(12)
        self._text = QVBoxLayout()
        self._text.setSpacing(0)
        self.title = BodyLabel(title)
        self._text.addWidget(self.title)
        self._desc = None
        self._h.addLayout(self._text, 1)
        self.set_desc(desc)
        if control is not None:
            self.add(control)

    @property
    def desc(self):
        if self._desc is None:
            self._desc = _muted(CaptionLabel(""))
            self._desc.setVisible(False)
            self._text.addWidget(self._desc)
        return self._desc

    def add(self, w, stretch=0):
        self._h.addWidget(w, stretch, Qt.AlignmentFlag.AlignVCenter)
        return w

    def set_desc(self, text: str):
        if not text and self._desc is None:
            return
        self.desc.setText(text or "")
        self.desc.setVisible(bool(text))


def switch(checked=False):
    s = SwitchButton()
    s.setOnText("")
    s.setOffText("")
    s.setChecked(bool(checked))
    return s


def combo(items, current=None, min_width=200):
    c = ComboBox()
    for item in items:
        if isinstance(item, tuple):
            c.addItem(item[1], userData=item[0])
        else:
            c.addItem(item, userData=item)
    c.setMinimumWidth(min_width)
    if current is not None:
        i = c.findData(current)
        if i >= 0:
            c.setCurrentIndex(i)
    return c


def muted(label):
    return _muted(label)


class Swatch(QAbstractButton):
    picked = Signal(str)

    def __init__(self, key: str, color: str, parent=None):
        super().__init__(parent)
        self.key = key
        self.color = QColor(color)
        self.setCheckable(True)
        self.setFixedSize(28, 28)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(key)
        self.clicked.connect(lambda: self.picked.emit(self.key))

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(4, 4, -4, -4)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self.color)
        p.drawEllipse(r)
        if self.isChecked() or self.underMouse():
            ring = QColor(255, 255, 255) if isDarkTheme() else QColor(0, 0, 0)
            ring.setAlpha(220 if self.isChecked() else 90)
            p.setPen(QPen(ring, 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QRectF(self.rect()).adjusted(1, 1, -1, -1))

    def enterEvent(self, e):
        self.update()

    def leaveEvent(self, e):
        self.update()


class SwatchRow(QWidget):
    picked = Signal(str)

    def __init__(self, colors: dict, current: str, parent=None):
        super().__init__(parent)
        h = QHBoxLayout(self)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(2)
        self._sw = {}
        for k, c in colors.items():
            s = Swatch(k, c)
            s.picked.connect(self._on)
            h.addWidget(s)
            self._sw[k] = s
        self.set_current(current)

    def _on(self, key):
        self.set_current(key)
        self.picked.emit(key)

    def set_current(self, key):
        for k, s in self._sw.items():
            s.setChecked(k == key)
            s.update()
