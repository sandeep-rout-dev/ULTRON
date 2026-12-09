from PySide6.QtWidgets import QHBoxLayout, QListWidget, QListWidgetItem, QPushButton

from ...agents.tools.jobs import JOBS
from ...security.audit import AuditLog
from .common import Page, label

SAID = {"done": "Done", "failed": "Did not work", "refused": "You said no"}


class ActivityPage(Page):
    TITLE, EVERY = "Activity", 2000

    def __init__(self, path):
        super().__init__()
        self.log = AuditLog(path)
        self.box.addWidget(label("Everything ULTRON has done on this computer. Entries can't be removed here.", "muted", True))
        row = QHBoxLayout()
        self.running = label("", "muted", True)
        self.stop = QPushButton("Stop everything ULTRON started")
        self.stop.clicked.connect(self._stop_all)
        row.addWidget(self.running, 1)
        row.addWidget(self.stop)
        self.box.addLayout(row)
        self.warning = label("", "warning", True)
        self.warning.hide()
        self.box.addWidget(self.warning)
        self.empty = label("Nothing yet.", "muted")
        self.box.addWidget(self.empty)
        self.list = QListWidget()
        self.list.setWordWrap(True)
        self.box.addWidget(self.list, 1)
        self._seen = None

    def _stop_all(self):
        n = JOBS.stop_all()
        self.running.setText(f"Stopped {n}." if n else "Nothing was running.")

    def refresh(self):
        now = JOBS.running()
        self.stop.setEnabled(bool(now))
        if now:
            self.running.setText("Running now: " + ", ".join(now))
        stamp = self.log.path.stat().st_mtime_ns if self.log.path.exists() else 0
        if stamp == self._seen:
            return
        self._seen = stamp
        rows, wrong = self.log.read(), self.log.check()
        self.warning.setText(f"Entry {wrong} of this log was changed by something other than ULTRON." if wrong else "")
        self.warning.setVisible(wrong is not None)
        self.list.clear()
        for r in reversed([r for r in rows if r["event"] != "started"][-500:]):
            item = QListWidgetItem(f"{r.get('time', '')}   {SAID.get(r['event'], 'Damaged entry')}: {r['summary']}")
            item.setToolTip(r.get("result", ""))
            self.list.addItem(item)
        self.empty.setVisible(not self.list.count())
