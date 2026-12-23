"""The Vision page: look at a window, a picture file or a camera photo, and read the text in it.

It looks only when a button is pressed. Pictures stay in memory. The text goes into a box on this page and nowhere else:
this page has no way to reach the chat, the tools, the memory or a permission question."""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QPixmap
from PySide6.QtWidgets import (QComboBox, QFileDialog, QHBoxLayout, QInputDialog, QLabel, QMessageBox, QPlainTextEdit, QPushButton,
                               QSizePolicy)

from ...agents.tools.base import ToolError
from ...agents.tools.files import Files
from ...security.audit import AuditLog
from ...security.policy import Level
from ...vision import image_processing as ip
from ...vision.camera import Camera, camera_ready
from ...vision.screen_analysis import WindowsReader, page_text
from .common import Page, label

SCREEN = "The whole screen"


class LazyOwnReader:
    """ULTRON's own reader, loaded at its first picture so the window opens as fast as before."""
    name = "ULTRON's own reader"

    def __init__(self, path: Path):
        self.path, self._reader, self._lock = path, None, threading.Lock()

    def read(self, picture: np.ndarray):
        with self._lock:                                 # one picture at a time
            if self._reader is None:
                from ...vision.text_reader import OwnReader
                self._reader = OwnReader.from_file(self.path)
            return self._reader.read(picture)


def ready_readers() -> list:
    """Ours first when its model is there: it took over from Windows' reader on 2026-12-18 (Phase 11 plan)."""
    from ...paths import TEXT_READER
    return ([LazyOwnReader(TEXT_READER)] if TEXT_READER.exists() else []) + [WindowsReader()]


class Preview(QLabel):
    """The picture, as big as fits."""

    def __init__(self):
        super().__init__()
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumHeight(120)
        self._all: QPixmap | None = None

    def show_picture(self, picture: np.ndarray | None):
        self._all = None if picture is None else QPixmap.fromImage(ip.to_qimage(picture))
        self._fit()

    def _fit(self):
        if self._all is None:
            self.clear()
        else:
            self.setPixmap(self._all.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()


class VisionPage(Page):
    TITLE = "Vision"
    _read_done = Signal(int, object)                     # which picture, what was read (or the problem)
    _frame, _camera_state, _camera_failed = Signal(object), Signal(bool), Signal(str)

    def __init__(self, log: Path, workspace: Path, reader=None, camera=None, has_camera: bool | None = None, first: str = "own"):
        super().__init__()
        self.log, self.workspace = AuditLog(log), workspace
        self.readers = list(reader) if isinstance(reader, (list, tuple)) else [reader] if reader else ready_readers()
        if first == "windows":                           # the Settings page's choice
            self.readers.sort(key=lambda r: not isinstance(r, WindowsReader))
        self.by = ""                                     # the reader of the picture on show
        self.camera = (camera or Camera)(self._frame.emit, self._camera_state.emit, self._camera_failed.emit)
        self.picture: np.ndarray | None = None
        self.number = 0                                  # goes up with every picture, so a late answer is dropped

        self.box.addWidget(label("ULTRON looks only when you press a button. Pictures are never saved.", "muted", True))
        row = QHBoxLayout()
        self.window_button, self.file_button = QPushButton("Read a window"), QPushButton("Read a picture")
        self.photo_button, self.cancel_button = QPushButton("Take a photo"), QPushButton("Turn camera off")
        self.window_button.clicked.connect(self.read_window)
        self.file_button.clicked.connect(self.read_file)
        self.photo_button.clicked.connect(self.photo)
        self.cancel_button.clicked.connect(self.camera_off)
        self.cancel_button.hide()
        ready = camera_ready() if has_camera is None else has_camera
        self.photo_button.setEnabled(ready)
        if not ready:
            self.photo_button.setToolTip("The camera package is not installed yet.")
        self.dot = label("● Camera on", "warning")
        self.dot.hide()
        for b in (self.window_button, self.file_button, self.photo_button, self.cancel_button):
            row.addWidget(b)
        row.addStretch()
        row.addWidget(self.dot)
        row.addWidget(label("Reader:", "muted"))
        self.choice = QComboBox()
        self.choice.addItems([r.name for r in self.readers])
        row.addWidget(self.choice)
        self.box.addLayout(row)
        self.preview = Preview()
        self.box.addWidget(self.preview, 3)
        self.state = label("", "muted", True)
        self.box.addWidget(self.state)
        self.text = QPlainTextEdit()
        self.text.setPlaceholderText("The text ULTRON reads appears here. You can correct it before you copy or save it.")
        self.text.textChanged.connect(self._buttons)
        self.box.addWidget(self.text, 2)
        row = QHBoxLayout()
        row.addStretch()
        self.copy_button, self.save_button, self.clear_button = QPushButton("Copy"), QPushButton("Save as a text file"), QPushButton("Clear")
        self.copy_button.clicked.connect(lambda: QGuiApplication.clipboard().setText(self.text.toPlainText()))
        self.save_button.clicked.connect(self.save)
        self.clear_button.clicked.connect(self.clear)
        for b in (self.copy_button, self.save_button, self.clear_button):
            row.addWidget(b)
        self.box.addLayout(row)
        self._read_done.connect(self._show)
        self._frame.connect(self._live)
        self._camera_state.connect(self._camera)
        self._camera_failed.connect(lambda why: self.state.setText(f"The camera did not work: {why}."))
        self._buttons()

    @property
    def reader(self):
        return self.readers[max(0, self.choice.currentIndex())]

    def _buttons(self):
        some = bool(self.text.toPlainText().strip())
        self.copy_button.setEnabled(some)
        self.save_button.setEnabled(some)
        self.clear_button.setEnabled(some or self.picture is not None)

    def _allowed(self, what: str) -> bool:
        """Every look is written down first. If that fails, ULTRON doesn't look."""
        try:
            self.log.add("done", "look", Level.NORMAL.value, f"Looked at {what}")
            return True
        except OSError:
            self.state.setText("ULTRON did not look, because its log could not be written.")
            return False

    # ---------------------------------------------------------------- looking
    def read_window(self):
        found = ip.windows()
        names = [SCREEN]
        for _, title in found:
            name, n = title, 2
            while name in names:
                name, n = f"{title} ({n})", n + 1
            names.append(name)
        name, ok = QInputDialog.getItem(self, "Read a window", "Which window?", names, min(1, len(names) - 1), False)
        if not ok:
            return
        if name == SCREEN:
            if self._allowed("the whole screen"):
                self.window().setWindowOpacity(0)        # ULTRON's own window would be in the way
                QTimer.singleShot(300, self._screen)
        elif self._allowed("a window"):
            self._look(lambda: ip.look_at_window(found[names.index(name) - 1][0]))

    def _screen(self):
        try:
            self._look(ip.look_at_screen)
        finally:
            self.window().setWindowOpacity(1)

    def read_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Read a picture", str(Path.home() / "Pictures"), "Pictures (*.png *.jpg *.jpeg *.bmp)")
        if path and self._allowed("a picture file"):
            self._look(lambda: ip.open_picture(path))

    def _look(self, get):
        self.camera_off()
        try:
            self.read(get())
        except ip.VisionError as e:
            self.state.setText(str(e))

    def read(self, picture: np.ndarray):
        self.clear()
        self.picture = picture
        self.preview.show_picture(picture)
        self.state.setText("Reading…")
        self._buttons()
        reader = self.reader
        self.by = reader.name

        def work(number=self.number):
            try:
                said = reader.read(picture)
            except Exception as e:
                said = e if isinstance(e, ip.VisionError) else ip.VisionError(f"It could not be read ({type(e).__name__}).")
            self._read_done.emit(number, said)
        threading.Thread(target=work, daemon=True).start()

    def _show(self, number: int, said):
        if number != self.number:
            return                                       # another picture has been taken, or this one was cleared
        if isinstance(said, Exception):
            self.state.setText(str(said))
        elif not said:
            self.state.setText(f"{self.by} found no text.")
        else:
            self.text.setPlainText(page_text(said))
            self.state.setText(f"Read by {self.by}. It can make mistakes, so check names and numbers.")

    # ---------------------------------------------------------------- the camera
    def photo(self):
        """First press: camera on, live picture. Second press: the photo, camera off."""
        if not self.camera.on:
            if self._allowed("the camera"):
                self.clear()
                self.state.setText("Hold the page still and fill the picture, then press Take it now.")
                self.camera.start()
            return
        picture = self.camera.photo()
        if picture is None:
            self.state.setText("The camera had no picture yet. Try again.")
        else:
            self.read(picture)

    def _live(self, picture: np.ndarray):
        if self.camera.on:
            self.preview.show_picture(picture)

    def _camera(self, on: bool):
        on = on and self.camera.on
        self.dot.setVisible(on)
        self.cancel_button.setVisible(on)
        self.photo_button.setText("Take it now" if on else "Take a photo")
        if not on and self.picture is None:
            self.preview.show_picture(None)

    def camera_off(self):
        if self.camera.on:
            self.camera.stop()
            self.state.setText("")

    def hideEvent(self, e):
        self.camera_off()
        super().hideEvent(e)

    # ---------------------------------------------------------------- the text
    def clear(self):
        self.number += 1
        self.picture = None
        self.preview.show_picture(None)
        self.text.clear()
        self.state.setText("")
        self._buttons()

    def save(self):
        name, ok = QInputDialog.getText(self, "Save as a text file", "File name, in ULTRON's folder:", text="reading.txt")
        name = name.strip()
        if not ok or not name:
            return
        if "." not in name:
            name += ".txt"
        try:
            files = Files(self.workspace)
            files.path(name)                             # a name with a | in it must not become a name and some text
            action = files.write(f"{name} | {self.text.toPlainText()}")
            if action.level is not Level.NORMAL and QMessageBox.question(
                    self, "Replace the file", f"{name} already exists. Replace what is in it?") != QMessageBox.Yes:
                return
            self.log.add("done", "write_file", action.level.value, action.summary)
            action.do()
        except (ToolError, OSError) as e:
            self.state.setText(f"That was not saved: {e}.")
            return
        self.state.setText(f"Saved as {name}. In the chat you can say: read {name}")

    def close_all(self):
        self.camera.stop()
        self.clear()
        for r in self.readers:
            close = getattr(r, "close", None)
            if close:
                close()
