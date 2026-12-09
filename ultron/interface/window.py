"""ULTRON's window."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QMainWindow, QMessageBox, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from ..paths import AUDIT, CHAT_MODEL, CHECKPOINTS, MEMORY
from .brain import Brain
from .pages.activity import ActivityPage
from .pages.chat import ChatPage
from .pages.common import label
from .pages.memory import MemoryPage
from .pages.status import StatusPage
from .pages.training import TrainingPage


class Window(QMainWindow):
    _load, _ask, _reset = Signal(), Signal(str), Signal()

    def __init__(self, checkpoint: Path = CHAT_MODEL, memory: Path = MEMORY, runs: Path = CHECKPOINTS, brain=None,
                 log: Path = AUDIT):
        super().__init__()
        self.setWindowTitle("ULTRON")
        self.resize(1080, 740)
        self.setMinimumSize(760, 560)
        self.chat, self.memory, self.training, self.status = ChatPage(), MemoryPage(memory), TrainingPage(runs), StatusPage()
        self.activity = ActivityPage(log)

        side = QWidget()
        side.setObjectName("side")
        side.setFixedWidth(190)
        bar = QVBoxLayout(side)
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(0)
        bar.addWidget(label("ULTRON", "brand"))
        self.state = label("Starting…", "state", True)
        bar.addWidget(self.state)
        self.stack, self.nav = QStackedWidget(), QButtonGroup(self)
        for i, (name, page) in enumerate([("Chat", self.chat), ("Memory", self.memory), ("Activity", self.activity), ("Training", self.training),
                                          ("Status", self.status)]):
            self.stack.addWidget(page)
            b = QPushButton(name)
            b.setObjectName("nav")
            b.setCheckable(True)
            b.setChecked(i == 0)
            self.nav.addButton(b, i)
            bar.addWidget(b)
        bar.addStretch()
        self.nav.idClicked.connect(self.stack.setCurrentIndex)
        body = QWidget()
        row = QHBoxLayout(body)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(side)
        row.addWidget(self.stack, 1)
        self.setCentralWidget(body)

        self.brain, self.worker = brain or Brain(checkpoint, memory), QThread(self)
        self.brain.moveToThread(self.worker)
        self._load.connect(self.brain.load)
        self._ask.connect(self.brain.ask)
        self._reset.connect(self.brain.reset)
        self.chat.asked.connect(self._send)
        self.chat.cleared.connect(self._reset)
        self.chat.stopped.connect(self._stop)
        self.brain.ready.connect(self._ready)
        self.brain.piece.connect(self.chat.on_piece)
        self.brain.tool.connect(self.chat.on_tool)
        self.brain.finished.connect(self.chat.on_finished)
        self.brain.asking.connect(self._asked)
        self.brain.failed.connect(self._failed)
        self.worker.start()
        self._load.emit()

    def _send(self, text: str):
        self.brain.begin()
        self._ask.emit(text)

    def _stop(self):
        self.brain.stop()                                # its thread is busy replying, so a signal would wait

    def _asked(self, question: int, summary: str):
        self.brain.answer(question, self.allow(summary))

    def allow(self, summary: str) -> bool:
        box = QMessageBox(self)
        box.setWindowTitle("ULTRON is asking")
        box.setTextFormat(Qt.PlainText)                  # a file's name must not be able to dress up the question
        box.setText(f"May ULTRON do this?\n\n{summary}")
        yes = box.addButton("Allow once", QMessageBox.AcceptRole)
        no = box.addButton("Don't allow", QMessageBox.RejectRole)
        box.setDefaultButton(no)
        box.setEscapeButton(no)
        box.exec()
        return box.clickedButton() is yes

    def _ready(self, info: dict):
        self.state.setText("Ready")
        self.status.set_brain(info)
        self.chat.on_ready()

    def _failed(self, why: str):
        if not self.chat.ready:
            self.state.setText("Could not start")
            self.status.brain.setText("Could not start")
        self.chat.on_failed(why)

    def closeEvent(self, e):
        self.brain.stop()
        self.worker.quit()
        self.worker.wait(5000)
        self.memory.store.close()
        super().closeEvent(e)
