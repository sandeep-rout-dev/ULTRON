import time

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QInputDialog, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPushButton

from ...memory import MemoryRefused, MemoryStore
from .common import Page, label


class MemoryPage(Page):
    TITLE, EVERY = "Memory", 3000

    def __init__(self, path):
        super().__init__()
        self.store = MemoryStore(path)
        self.box.addWidget(label("Everything ULTRON remembers about you. It is kept in a file on this computer.", "muted", True))
        row = QHBoxLayout()
        self.entry = QLineEdit()
        self.entry.setPlaceholderText("Add something, for example: Your favorite color is red.")
        self.entry.returnPressed.connect(self.add)
        add = QPushButton("Add")
        add.clicked.connect(self.add)
        row.addWidget(self.entry, 1)
        row.addWidget(add)
        self.box.addLayout(row)
        self.empty = label("Nothing yet.", "muted")
        self.box.addWidget(self.empty)
        self.list = QListWidget()
        self.list.setWordWrap(True)
        self.list.currentItemChanged.connect(self._buttons)
        self.box.addWidget(self.list, 1)
        row = QHBoxLayout()
        row.addStretch()
        self.edit_button, self.delete_button = QPushButton("Edit"), QPushButton("Delete")
        self.edit_button.clicked.connect(self.edit)
        self.delete_button.clicked.connect(self.delete)
        row.addWidget(self.edit_button)
        row.addWidget(self.delete_button)
        self.box.addLayout(row)
        self._shown = None
        self._buttons()

    def selected(self):
        item = self.list.currentItem()
        return self.store.get(item.data(Qt.UserRole)) if item else None

    def _buttons(self, *_):
        for b in (self.edit_button, self.delete_button):
            b.setEnabled(self.list.currentItem() is not None)

    def refresh(self):
        memories = self.store.all()
        now = [(m.id, m.text) for m in memories]
        if now == self._shown:
            return                                       # keep the selection
        item = self.list.currentItem()
        keep = item.data(Qt.UserRole) if item else None
        self._shown = now
        self.list.clear()
        for m in memories:
            item = QListWidgetItem(m.text)
            item.setData(Qt.UserRole, m.id)
            item.setToolTip(time.strftime("Saved %d %B %Y, %H:%M", time.localtime(m.created)))
            self.list.addItem(item)
            if m.id == keep:
                self.list.setCurrentItem(item)
        self.empty.setVisible(not memories)
        self._buttons()

    def _save(self, fn) -> bool:
        try:
            fn()
        except (MemoryRefused, KeyError) as e:
            QMessageBox.information(self, "Not saved", f"That was not saved: {e.args[0]}.")
            return False
        self.refresh()
        return True

    def add(self):
        text = self.entry.text().strip()
        if text and self._save(lambda: self.store.add(text)):
            self.entry.clear()

    def edit(self):
        m = self.selected()
        if m:
            text, ok = QInputDialog.getText(self, "Edit memory", "Memory:", text=m.text)
            if ok and text.strip():
                self._save(lambda: self.store.update(m.id, text))

    def delete(self):
        m = self.selected()
        if m and QMessageBox.question(self, "Delete memory", f"Delete this for good?\n\n{m.text}") == QMessageBox.Yes:
            self.store.delete(m.id)
            self.refresh()
