"""ULTRON's window."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QMainWindow, QMessageBox, QPushButton, QStackedWidget, QVBoxLayout, QWidget

from ..paths import AUDIT, CHAT_MODEL, CHECKPOINTS, MEMORY, PERMISSIONS, SETTINGS, WAKE_WORD, WORKSPACE
from .brain import Brain
from .pages.activity import ActivityPage
from .pages.chat import ChatPage
from .pages.common import label
from .pages.memory import MemoryPage
from .pages.permissions import PermissionsPage
from .pages.settings import SettingsPage
from .pages.status import StatusPage
from .pages.training import TrainingPage
from .pages.vision import VisionPage
from .settings import Settings


class VoiceBridge(QObject):
    """Carries what the voice thread heard into the window's thread."""
    heard, state = Signal(str), Signal(str)


def default_voice(heard, state, speaker):
    """The real thing: microphone, Whisper and the wake word, all loaded on first use."""
    from ..paths import TODO
    from ..voice.names import names_here
    from ..voice.session import VoiceSession
    from ..voice.speech_to_text import Transcriber
    from ..voice.wake_word import WakeWord

    return VoiceSession(heard, state, speaker=speaker, transcriber=Transcriber,
                        wake=(lambda: WakeWord.from_file(WAKE_WORD)) if WAKE_WORD.exists() else None,
                        names=lambda: names_here(WORKSPACE, TODO))


def default_speaker():
    from ..voice.text_to_speech import Speaker
    return Speaker()


class Window(QMainWindow):
    _load, _ask, _reset = Signal(), Signal(str), Signal()

    def __init__(self, checkpoint: Path = CHAT_MODEL, memory: Path = MEMORY, runs: Path = CHECKPOINTS, brain=None,
                 log: Path = AUDIT, voice=default_voice, speaker=default_speaker, wake_ready: bool | None = None,
                 vision=None, workspace: Path = WORKSPACE, settings: Path = SETTINGS, rules: Path = PERMISSIONS):
        super().__init__()
        self.setWindowTitle("ULTRON")
        self.resize(1080, 740)
        self.setMinimumSize(760, 560)
        wake_ready = WAKE_WORD.exists() if wake_ready is None else wake_ready
        s = Settings(settings).read()
        self.chat = ChatPage(wake_ready)
        self.chat.CHECK = s["check_seconds"]
        self.memory, self.training, self.status = MemoryPage(memory), TrainingPage(runs), StatusPage()
        self.activity = ActivityPage(log)
        self.vision = vision or VisionPage(log, workspace, first=s["reader"])
        self.permissions, self.settings = PermissionsPage(rules, log), SettingsPage(settings, wake_ready)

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
        for i, (name, page) in enumerate([("Chat", self.chat), ("Vision", self.vision), ("Memory", self.memory), ("Activity", self.activity),
                                          ("Training", self.training), ("Status", self.status), ("Permissions", self.permissions),
                                          ("Settings", self.settings)]):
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

        self.brain, self.worker = brain or Brain(checkpoint, memory, s["threads"], rules), QThread(self)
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

        # voice: nothing is loaded and the microphone stays off until the user asks
        self._make_voice, self._make_speaker = voice, speaker
        self.voice = self.speaker = None
        self.bridge = VoiceBridge()
        self.bridge.heard.connect(self.chat.heard)
        self.bridge.state.connect(self.chat.voice_state)
        self.chat.talk.connect(lambda: self._voice().talk())
        self.chat.wake.connect(lambda on: self._voice().set_wake(on))
        self.chat.hush.connect(self._hush)
        self.chat.speak_box.toggled.connect(lambda on: on and self._speaker().warm())
        self.brain.finished.connect(self._speak)
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self._escape)
        self.chat.speak_box.setChecked(s["speak_replies"])
        self.settings.seconds.valueChanged.connect(lambda n: setattr(self.chat, "CHECK", n))
        if s["listen_at_start"] and wake_ready:          # the user chose this on the Settings page
            self.chat.wake_box.setChecked(True)

    def _speaker(self):
        if self.speaker is None:
            self.speaker = self._make_speaker()
        return self.speaker

    def _voice(self):
        if self.voice is None:
            self.voice = self._make_voice(self.bridge.heard.emit, self.bridge.state.emit, self._speaker())
        return self.voice

    def _speak(self, stopped: bool):
        text = self.chat.reply_text()
        if self.chat.speak_box.isChecked() and not stopped and text:
            self._speaker().say(text)

    def _hush(self):
        if self.speaker is not None:
            self.speaker.stop()

    def _escape(self):
        self.chat.drop()
        self._hush()

    def _send(self, text: str):
        self.brain.begin(self.chat.spoken)
        self._ask.emit(text)

    def _stop(self):
        self.brain.stop()                                # its thread is busy replying, so a signal would wait
        self._hush()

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
        if self.voice is not None:
            self.voice.close()
        if self.speaker is not None:
            self.speaker.close()
        self.vision.close_all()
        self.brain.stop()
        self.worker.quit()
        self.worker.wait(5000)
        self.memory.store.close()
        super().closeEvent(e)
