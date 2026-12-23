"""What ULTRON may do without asking. The rules themselves, and their limits, are in security/rules.py."""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QGridLayout, QHBoxLayout, QMessageBox, QPushButton, QScrollArea, QWidget

from ...security.audit import AuditLog
from ...security.rules import ALLOW, ASK, DEFAULT, KINDS, OFF, Rules, choices
from .common import Page, card, label

GROUPS = [("free", "Runs without asking", "Harmless, or only inside ULTRON's own folder. You can make any of these ask first, or turn it off."),
          ("loosen", "Asks first, and you may let it run without asking",
           "Even then it asks when you spoke the request, and after it has read a file, a window or a command's output in the "
           "same request: those words could be someone else's."),
          ("always", "Always asks",
           "Your brief requires a yes for deleting, installing, sending over the internet, system settings and other programs. "
           "You can still turn these off.")]
SAID = {"free": {DEFAULT: "Runs without asking", ASK: "Asks first", OFF: "Off"},
        "loosen": {DEFAULT: "Asks first", ALLOW: "Runs without asking", OFF: "Off"},
        "always": {DEFAULT: "Asks first", OFF: "Off"}}


class PermissionsPage(Page):
    TITLE, EVERY = "Permissions", 3000

    def __init__(self, rules: Path, log: Path):
        super().__init__()
        self.rules, self.log = Rules(rules), AuditLog(log)
        self.box.addWidget(label("What ULTRON may do by itself. Only this page can change it, never ULTRON. When Windows asks for "
                                 "administrator rights, its own prompt always appears.", "muted", True))
        self.warning = label("", "warning", True)
        self.warning.hide()
        self.box.addWidget(self.warning)
        inside, self.boxes = QWidget(), {}
        rows = QGridLayout(inside)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setVerticalSpacing(12)
        n = 0
        for group, title, about in GROUPS:
            f, b = card()
            b.addWidget(label(title, "value"))
            b.addWidget(label(about, "muted", True))
            grid = QGridLayout()
            grid.setColumnStretch(0, 1)
            for i, k in enumerate(x for x in KINDS if x.group == group):
                grid.addWidget(label(k.what + (f"\n{k.why}" if k.why else ""), "", True), i, 0)
                combo = QComboBox()
                combo.setObjectName(f"rule_{k.tool}")
                for value in choices(k.tool):
                    combo.addItem(SAID[group][value], value)
                combo.currentIndexChanged.connect(lambda _, tool=k.tool: self.change(tool))
                grid.addWidget(combo, i, 1, Qt.AlignRight | Qt.AlignTop)
                self.boxes[k.tool] = combo
            b.addLayout(grid)
            rows.addWidget(f, n, 0)
            n += 1
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(inside)
        self.box.addWidget(scroll, 1)
        row = QHBoxLayout()
        row.addStretch()
        self.reset_button = QPushButton("Back to the defaults")
        self.reset_button.clicked.connect(self.reset)
        row.addWidget(self.reset_button)
        self.box.addLayout(row)
        self._quiet = False
        self.refresh()

    def refresh(self):
        now = self.rules.read()
        self._quiet = True
        for tool, combo in self.boxes.items():
            combo.setCurrentIndex(max(0, combo.findData(now.get(tool, DEFAULT))))
        self._quiet = False
        self.warning.setText("The permissions file was damaged, so the safe defaults apply." if self.rules.damaged else "")
        self.warning.setVisible(self.rules.damaged)

    def change(self, tool: str):
        if self._quiet:
            return
        combo = self.boxes[tool]
        value, was = combo.currentData(), self.rules.read().get(tool, DEFAULT)
        if value == was:
            return
        k = next(x for x in KINDS if x.tool == tool)
        if value == ALLOW and QMessageBox.question(
                self, "Let ULTRON do this without asking?",
                f"{k.what}.\n\n{k.why}\n\nULTRON will do this without asking you when you typed the request. It still asks when you "
                f"spoke it, and after it has read a file, a window or a command's output in the same request. Every time is "
                f"logged on the Activity page.") != QMessageBox.Yes:
            self.refresh()
            return
        try:
            self.log.add("done", "permissions", "", f"Permission changed: {k.what}: {SAID[k.group][was]} → {SAID[k.group][value]}")
            self.rules.set(tool, value)
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Not changed", f"The permission was not changed: {e}")
        self.refresh()

    def reset(self):
        now = self.rules.read()
        if not now or QMessageBox.question(self, "Back to the defaults?", "Every kind of action goes back to how ULTRON came: "
                                           "harmless things run, everything else asks first.") != QMessageBox.Yes:
            return
        try:
            self.log.add("done", "permissions", "", "Permissions set back to the defaults")
            for tool in now:
                self.rules.set(tool, DEFAULT)
        except OSError as e:
            QMessageBox.warning(self, "Not changed", f"The permissions were not changed: {e}")
        self.refresh()
