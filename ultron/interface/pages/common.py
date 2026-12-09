from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget


def label(text: str = "", name: str = "", wrap: bool = False) -> QLabel:
    w = QLabel(text)
    w.setObjectName(name)
    w.setWordWrap(wrap)
    return w


def card() -> tuple[QFrame, QVBoxLayout]:
    f = QFrame()
    f.setObjectName("card")
    box = QVBoxLayout(f)
    box.setContentsMargins(16, 14, 16, 14)
    return f, box


class Page(QWidget):
    """A screen with a title. refresh() runs when it is shown, then every EVERY ms while it stays open."""
    TITLE, EVERY = "", 0

    def __init__(self):
        super().__init__()
        self.setObjectName("page")
        self.box = QVBoxLayout(self)
        self.box.setContentsMargins(28, 22, 28, 22)
        self.box.setSpacing(14)
        if self.TITLE:
            self.box.addWidget(label(self.TITLE, "title"))
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.refresh)

    def refresh(self):
        pass

    def showEvent(self, e):
        super().showEvent(e)
        self.refresh()
        if self.EVERY:
            self._timer.start(self.EVERY)

    def hideEvent(self, e):
        self._timer.stop()
        super().hideEvent(e)
