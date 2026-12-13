from PySide6.QtCore import Qt, Signal, QRectF
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QAbstractButton, QHBoxLayout, QVBoxLayout, QWidget
from qframelesswindow import FramelessDialog, TitleBarButton
from qframelesswindow.titlebar.title_bar_buttons import TitleBarButtonState
from shiboken6 import isValid
from qfluentwidgets import (
    Action,
    BodyLabel,
    CaptionLabel,
    CheckableMenu,
    CheckableSystemTrayMenu,
    ComboBox,
    FluentIcon,
    FluentStyleSheet,
    FluentTitleBar,
    MenuIndicatorType,
    RoundMenu,
    SimpleCardWidget,
    SmoothScrollArea,
    StrongBodyLabel,
    SwitchButton,
    SystemTrayMenu,
    TitleLabel,
    isDarkTheme,
    qconfig,
)


def _title_button_release(self, e):
    QAbstractButton.mouseReleaseEvent(self, e)
    # The library only clears PRESSED on leave, so minimize/close left the title bar undraggable
    if isValid(self):
        self.setState(TitleBarButtonState.HOVER if self.underMouse() else TitleBarButtonState.NORMAL)


TitleBarButton.mouseReleaseEvent = _title_button_release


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


def menu(parent=None, radio=None, tray=False):
    if radio is None:
        return (SystemTrayMenu if tray else RoundMenu)(parent=parent)
    kind = MenuIndicatorType.RADIO if radio else MenuIndicatorType.CHECK
    return (CheckableSystemTrayMenu if tray else CheckableMenu)(parent=parent, indicatorType=kind)


def menu_action(menu, text, slot=None, icon=None, checked=None):
    a = Action(getattr(FluentIcon, icon), text, menu) if icon else Action(text, menu)
    if checked is not None:
        a.setCheckable(True)
        a.setChecked(checked)
    if slot is not None:
        a.triggered.connect(slot)
    menu.addAction(a)
    return a


def submenu(parent_menu, title, icon=None, radio=None):
    sub = menu(parent_menu, radio)
    sub.setTitle(title)
    if icon:
        # The enum (not a QIcon) keeps the icon following theme changes in long-lived menus.
        sub.setIcon(getattr(FluentIcon, icon))
    parent_menu.addMenu(sub)
    return sub


def fit_submenus(menu):
    # CheckableMenu widens action rows for the indicator but not submenu rows, so long titles hit the arrow.
    if not isinstance(menu, CheckableMenu):
        return
    rows = (menu.view.item(i) for i in range(menu.view.count()))
    need = max((r.sizeHint().width() + 48 for r in rows if isinstance(r.data(Qt.ItemDataRole.UserRole), RoundMenu)),
               default=0)
    if need > menu.view.minimumWidth():
        menu.view.setMinimumWidth(need)
        menu.view.adjustSize()
        menu.adjustSize()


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


_BODY = (QColor(249, 249, 249), QColor(39, 39, 39))
_CHROME = (QColor(243, 243, 243), QColor(32, 32, 32))
_LINE = (QColor(229, 229, 229), QColor(29, 29, 29))


def _tone(pair):
    return pair[1] if isDarkTheme() else pair[0]


class _DialogTitleBar(FluentTitleBar):
    def __init__(self, parent):
        super().__init__(parent)
        self.minBtn.hide()
        self.maxBtn.hide()
        self.setDoubleClickEnabled(False)
        self.hBoxLayout.setContentsMargins(14, 0, 0, 0)
        self.setFixedHeight(self.buttonLayout.sizeHint().height())
        for button in self.findChildren(TitleBarButton):
            FluentStyleSheet.FLUENT_WINDOW.apply(button)


class _Footer(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.lay = QHBoxLayout(self)
        self.lay.setContentsMargins(24, 18, 24, 18)
        self.lay.setSpacing(10)
        self.lay.addStretch(1)

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), _tone(_CHROME))
        p.fillRect(0, 0, self.width(), 1, _tone(_LINE))


class FluentDialog(FramelessDialog):
    """QDialog with the control panel's title bar, a themed body and an optional button footer."""

    def __init__(self, parent=None, title: str = ""):
        super().__init__(parent)
        self.setTitleBar(_DialogTitleBar(self))
        self.titleBar.setIcon(self.windowIcon())
        self.setWindowTitle(title)
        self.titleBar.setTitle(title)
        # FramelessDialog resizes to 500x500, which would stop show() from fitting the content.
        self.setAttribute(Qt.WidgetAttribute.WA_Resized, False)
        self.setContentsMargins(0, self.titleBar.height(), 0, 0)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.body = QVBoxLayout()
        self.body.setContentsMargins(24, 12, 24, 20)
        self.body.setSpacing(10)
        outer.addLayout(self.body, 1)
        self._outer = outer
        self.footer = None
        qconfig.themeChanged.connect(self.update)

    def add_buttons(self, *buttons):
        if self.footer is None:
            self.footer = _Footer(self)
            self._outer.addWidget(self.footer)
        for button in buttons:
            button.setMinimumWidth(96)
            self.footer.lay.addWidget(button)
        return self.footer

    def paintEvent(self, e):
        p = QPainter(self)
        p.fillRect(self.rect(), _tone(_BODY))
        p.fillRect(0, 0, self.width(), self.titleBar.height(), _tone(_CHROME))


def message(parent, title: str, text: str, ok_text: str = "OK") -> None:
    """Modal notice in the app's dialog style (replaces QMessageBox)."""
    from qfluentwidgets import BodyLabel, PrimaryPushButton

    dlg = FluentDialog(parent, title)
    label = BodyLabel(text)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    label.setMinimumWidth(360)
    label.setMaximumWidth(560)
    dlg.body.addWidget(label)
    ok = PrimaryPushButton(ok_text)
    ok.clicked.connect(dlg.accept)
    dlg.add_buttons(ok)
    dlg.exec()
