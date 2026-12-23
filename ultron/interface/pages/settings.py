"""Settings that last from one start to the next."""
from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtWidgets import QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QPushButton, QSpinBox

from ...paths import AUDIT, CHAT_MODEL, DATA, TEXT_READER, WAKE_WORD
from ..settings import Settings
from .common import Page, card, label


class SettingsPage(Page):
    TITLE = "Settings"

    def __init__(self, path: Path, wake_ready: bool = False):
        super().__init__()
        self.settings = Settings(path)
        s = self.settings.read()
        f, b = card()
        b.addWidget(label("Voice", "value"))
        self.speak = QCheckBox("Speak replies from the start")
        self.listen = QCheckBox("Listen for \u201cHey ULTRON\u201d from the start (the microphone stays on, with its red dot)")
        self.listen.setEnabled(wake_ready)
        row = QHBoxLayout()
        row.addWidget(label("Seconds that what ULTRON heard waits in the box before it is sent:", ""))
        self.seconds = QSpinBox()
        self.seconds.setRange(3, 15)
        row.addWidget(self.seconds)
        row.addStretch()
        for w in (self.speak, self.listen):
            b.addWidget(w)
        b.addLayout(row)
        self.box.addWidget(f)

        f, b = card()
        b.addWidget(label("Reading and thinking", "value"))
        grid = QGridLayout()
        self.reader, self.threads = QComboBox(), QComboBox()
        self.reader.addItem("ULTRON's own reader", "own")
        self.reader.addItem("Windows' reader", "windows")
        for n in (4, 8, 12):
            self.threads.addItem(f"{n}" + {4: " (leaves the most for other programs)", 12: " (fastest replies)"}.get(n, ""), n)
        grid.addWidget(label("Reader chosen first on the Vision page:", ""), 0, 0)
        grid.addWidget(self.reader, 0, 1)
        grid.addWidget(label("Processor threads for ULTRON's brain:", ""), 1, 0)
        grid.addWidget(self.threads, 1, 1)
        grid.setColumnStretch(2, 1)
        b.addLayout(grid)
        self.later = label("Voice, reader and thread settings count from the next start.", "muted", True)
        b.addWidget(self.later)
        self.box.addWidget(f)

        f, b = card()
        b.addWidget(label("ULTRON on this computer", "value"))
        for name, where in (("Chat model", CHAT_MODEL), ("Text reader", TEXT_READER), ("\u201cHey ULTRON\u201d model", WAKE_WORD),
                            ("Action log", AUDIT), ("Everything else", DATA)):
            b.addWidget(label(f"{name}: {where}" + ("" if Path(where).exists() else "  (not there)"), "muted", True))
        row = QHBoxLayout()
        self.open_button = QPushButton("Open the data folder")
        self.open_button.clicked.connect(lambda: os.startfile(DATA))
        row.addWidget(self.open_button)
        row.addStretch()
        b.addLayout(row)
        self.box.addWidget(f)
        self.box.addStretch()

        self.speak.setChecked(s["speak_replies"])
        self.listen.setChecked(s["listen_at_start"] and wake_ready)
        self.seconds.setValue(s["check_seconds"])
        self.reader.setCurrentIndex(self.reader.findData(s["reader"]))
        self.threads.setCurrentIndex(self.threads.findData(s["threads"]))
        self.speak.toggled.connect(lambda on: self.settings.set("speak_replies", on))
        self.listen.toggled.connect(lambda on: self.settings.set("listen_at_start", on))
        self.seconds.valueChanged.connect(lambda n: self.settings.set("check_seconds", n))
        self.reader.currentIndexChanged.connect(lambda _: self.settings.set("reader", self.reader.currentData()))
        self.threads.currentIndexChanged.connect(lambda _: self.settings.set("threads", self.threads.currentData()))
