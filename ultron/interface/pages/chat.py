from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QScrollArea, QVBoxLayout, QWidget

from .common import Page, label


class Entry(QPlainTextEdit):
    """Enter sends, Shift+Enter starts a new line."""
    sent = Signal()
    touched = Signal()              # any other key, or a click

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter) and not e.modifiers() & Qt.ShiftModifier:
            self.sent.emit()
        else:
            self.touched.emit()
            super().keyPressEvent(e)

    def mousePressEvent(self, e):
        self.touched.emit()
        super().mousePressEvent(e)


class ChatPage(Page):
    CHECK = 5                       # seconds that what was heard stays in the box before it is sent

    asked = Signal(str)
    stopped = Signal()
    cleared = Signal()
    talk = Signal()                 # listen for one request
    wake = Signal(bool)             # listen for "Hey ULTRON"
    hush = Signal()                 # stop speaking

    def __init__(self, wake_ready: bool = False):
        super().__init__()
        top = QHBoxLayout()
        top.addWidget(label("Chat", "title"))
        top.addStretch()
        self.new = QPushButton("New conversation")
        self.new.clicked.connect(self.clear)
        top.addWidget(self.new)
        self.box.addLayout(top)

        feed = QWidget()
        feed.setObjectName("feed")
        self.list = QVBoxLayout(feed)
        self.list.setSpacing(8)
        self.list.addStretch()
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setWidget(feed)
        self.box.addWidget(self.scroll, 1)

        voice = QHBoxLayout()
        self.mic = QPushButton("Talk")
        self.mic.setToolTip("Listen for one request. The microphone turns off again afterwards.")
        self.mic.clicked.connect(self.talk)
        self.wake_box = QCheckBox("Listen for \u201cHey ULTRON\u201d")
        self.wake_box.setEnabled(wake_ready)
        self.wake_box.setToolTip("Keeps the microphone on and waits for \u201cHey ULTRON\u201d." if wake_ready
                                 else "The wake word model is not there yet (scripts/train_wake_word.py).")
        self.wake_box.toggled.connect(self.wake)
        self.speak_box = QCheckBox("Speak replies")
        self.quiet = QPushButton("Stop speaking")
        self.quiet.clicked.connect(self.hush)
        self.dot = label("\u25cf Microphone on", "warning")
        self.dot.setVisible(False)
        self.hearing = label("", "muted")
        for w in (self.mic, self.wake_box, self.speak_box, self.quiet):
            voice.addWidget(w)
        voice.addStretch()
        voice.addWidget(self.hearing)
        voice.addWidget(self.dot)
        self.box.addLayout(voice)

        self.check = label("", "muted")
        self.check.setVisible(False)
        self.box.addWidget(self.check)
        self.last_heard = ""                               # what was heard, while it is still as it was heard
        self.spoken = False                              # whether the last message sent is exactly what was heard
        self.left = 0
        self.countdown = QTimer(self)
        self.countdown.setInterval(1000)
        self.countdown.timeout.connect(self._tick)

        row = QHBoxLayout()
        self.entry = Entry()
        self.entry.setPlaceholderText("Message ULTRON")
        self.entry.setFixedHeight(64)
        self.entry.setTabChangesFocus(True)
        self.entry.sent.connect(self.send)
        self.entry.touched.connect(self._hold)
        self.button = QPushButton("Send")
        self.button.setObjectName("main")
        self.button.setFixedSize(96, 64)
        self.button.clicked.connect(self._pressed)
        row.addWidget(self.entry, 1)
        row.addWidget(self.button)
        self.box.addLayout(row)

        self.bubble: QLabel | None = None                # the reply being written
        self.call = ("", "")                             # the tool being used
        self.ready = self.busy = False
        self._buttons()

    # ---------------------------------------------------------------- what is on screen
    def _add(self, text: str, name: str) -> QLabel:
        w = label(text, name, wrap=True)
        w.setTextFormat(Qt.PlainText)                    # what is said is never treated as formatting or links
        w.setTextInteractionFlags(Qt.TextSelectableByMouse)
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        if name == "me":
            row.addStretch(1)
            row.addWidget(w)
        else:
            row.addWidget(w)
            row.addStretch(1)
        self.list.addWidget(holder)
        self._fit(w)
        self._to_end()
        return w

    def _fit(self, w: QLabel):
        """As wide as its longest line, up to most of the window."""
        w.ensurePolished()
        line = max((w.fontMetrics().horizontalAdvance(x) for x in w.text().splitlines()), default=0)
        w.setFixedWidth(min(line + 40, int(self.scroll.viewport().width() * 0.8)))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        for w in self.findChildren(QLabel):
            if w.objectName() in ("me", "ultron", "note"):
                self._fit(w)

    def note(self, text: str):
        self._add(text, "note")

    def _to_end(self):
        bar = self.scroll.verticalScrollBar()
        QTimer.singleShot(0, lambda: bar.setValue(bar.maximum()))

    def _buttons(self):
        self.button.setText("Stop" if self.busy else "Send")
        self.button.setEnabled(self.ready)
        self.new.setEnabled(self.ready and not self.busy)

    def _done(self):
        self.busy = False
        self._buttons()
        self.entry.setFocus()

    # ---------------------------------------------------------------- the user
    def _pressed(self):
        if self.busy:
            self.stopped.emit()
        else:
            self.send()

    def send(self):
        text = self.entry.toPlainText().strip()
        if not text or self.busy or not self.ready:
            return
        self._hold()
        self.entry.clear()
        self.spoken = bool(self.last_heard) and text == self.last_heard.strip()
        self.last_heard = ""
        self._submit(text)

    def heard(self, text: str):
        """What the microphone heard. It waits in the message box for a moment, so a misheard word can be put right,
        then goes off like a typed message, or not at all: it never answers a question."""
        text = text.strip()
        if not text:
            return
        if self.busy or not self.ready:
            self.note(f"Heard \u201c{text}\u201d while ULTRON was busy, so it was not sent.")
            return
        self._hold()
        typed = self.entry.toPlainText().strip()
        if typed and typed != self.last_heard:             # the user's own words are never replaced or sent for them
            self.entry.setPlainText(f"{typed} {text}")
            self.last_heard = ""
        else:                                            # nothing there, or the same thing said again
            self.entry.setPlainText(text)
            self.last_heard, self.left = text, self.CHECK
            self._show_check()
            self.countdown.start()
        self.entry.moveCursor(QTextCursor.End)
        if self.isVisible():
            self.entry.setFocus()

    def _show_check(self):
        self.check.setText(f"This is what ULTRON heard. Sending in {self.left} s. Click or type to change it, Esc to drop it.")
        self.check.setVisible(True)

    def _tick(self):
        self.left -= 1
        if self.left > 0:
            self._show_check()
        else:
            self.send()

    def _hold(self):
        """Stop the countdown. What was heard stays in the box until the user sends it."""
        self.countdown.stop()
        self.check.setVisible(False)

    def drop(self):
        """Throw away what was heard, if it is still waiting to be sent."""
        if self.countdown.isActive():
            self._hold()
            self.entry.clear()

    def voice_state(self, state: str):
        if state == "listening":                         # being said again: don't send the first try meanwhile
            self._hold()
        on = state in ("waiting", "listening")
        self.dot.setVisible(on)
        self.mic.setText("Listening\u2026" if state == "listening" else "Talk")
        self.hearing.setText({"waiting": "Say \u201cHey ULTRON\u201d", "listening": "Listening", "thinking": "Writing down what you said"}
                             .get(state, ""))
        if state.startswith("error"):
            self.note("Voice: " + state.removeprefix("error:").strip())
            self.wake_box.blockSignals(True)
            self.wake_box.setChecked(False)
            self.wake_box.blockSignals(False)

    def reply_text(self) -> str:
        return self.bubble.text() if self.bubble is not None else ""

    def _submit(self, text: str):
        self._add(text, "me")
        self.busy, self.bubble = True, None
        self._buttons()
        self.asked.emit(text)

    def clear(self):
        while self.list.count() > 1:
            self.list.takeAt(1).widget().deleteLater()
        self.bubble = None
        self.drop()
        self.cleared.emit()
        self.entry.setFocus()

    # ---------------------------------------------------------------- ULTRON
    def on_ready(self):
        self.ready = True
        self._done()

    def on_piece(self, text: str):
        if self.bubble is None:
            text = text.lstrip()
            if not text:
                return
            self.bubble = self._add("", "ultron")
        self.bubble.setText(self.bubble.text() + text)
        self._fit(self.bubble)
        self._to_end()

    def on_tool(self, m: dict):
        """Every tool ULTRON uses is shown."""
        if m["role"] == "tool_call":
            name, _, rest = m["content"].partition(":")
            self.call = name.strip(), rest.strip()
            return
        (name, rest), result = self.call, m["content"]
        title = name.replace("_", " ").capitalize()
        if result.startswith("error"):
            self.note(f"{title} did not work for “{rest}” ({result.removeprefix('error').strip(': ')}).")
        elif name == "remember":
            self.note(f"Saved to memory: {rest}")
        else:
            self.note(f"{title}: {rest} {'=' if name == 'calculator' else '→'} {result}")

    def on_finished(self, stopped: bool):
        if stopped:
            self.note("Stopped. ULTRON will not remember this message.")
        elif self.bubble is None:
            self.note("ULTRON had no answer.")
        self._done()

    def on_failed(self, why: str):
        self.note(why)
        self._done()
