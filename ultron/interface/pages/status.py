from PySide6.QtWidgets import QGridLayout, QProgressBar

from ..data import system_status
from .common import Page, card, label


class StatusPage(Page):
    TITLE, EVERY = "Status", 2000

    def __init__(self):
        super().__init__()
        f, box = card()
        box.addWidget(label("ULTRON's brain", "muted"))
        self.brain, self.about = label("Starting…", "value", True), label("", "muted", True)
        box.addWidget(self.brain)
        box.addWidget(self.about)
        self.box.addWidget(f)
        self.box.addWidget(label("This computer", "muted"))
        self.grid = QGridLayout()
        self.grid.setSpacing(14)
        self.box.addLayout(self.grid)
        self.box.addStretch()
        self.tiles = {}

    def set_brain(self, info: dict):
        self.brain.setText(info["name"])
        self.about.setText(f"{info['params'] / 1e6:.1f} million parameters, trained from scratch on this computer. "
                           f"Saved {info['saved_at']}. Tools: {', '.join(info['tools'])}.")

    def refresh(self):
        for i, (name, value, full) in enumerate(system_status()):
            if name not in self.tiles:
                f, box = card()
                v, bar = label("", "value"), QProgressBar()
                bar.setRange(0, 100)
                bar.setTextVisible(False)
                for w in (label(name, "muted"), v, bar):
                    box.addWidget(w)
                self.grid.addWidget(f, i // 2, i % 2)
                self.tiles[name] = v, bar
            v, bar = self.tiles[name]
            v.setText(value)
            bar.setValue(round(100 * full))
