"""Pictures: from a window, the whole screen or a file. Everything stays in memory; nothing here writes to disk.

A picture is a numpy array, (height, width, 3) bytes, red-green-blue."""
from __future__ import annotations

import ctypes
import os
from ctypes import wintypes
from pathlib import Path

import numpy as np
from PySide6.QtCore import QBuffer, QByteArray, QIODevice, Qt
from PySide6.QtGui import QGuiApplication, QImage, QImageReader

KINDS = (".png", ".jpg", ".jpeg", ".bmp")
MOST_PIXELS = 50_000_000            # bigger pictures are refused instead of filling the memory


class VisionError(Exception):
    """Something could not be looked at or read. The message is shown to the user."""


def from_qimage(image: QImage) -> np.ndarray:
    image = image.convertToFormat(QImage.Format_RGB888)
    rows = np.frombuffer(image.constBits(), np.uint8, image.sizeInBytes()).reshape(image.height(), image.bytesPerLine())
    return rows[:, :image.width() * 3].reshape(image.height(), image.width(), 3).copy()


def to_qimage(picture: np.ndarray) -> QImage:
    picture = np.ascontiguousarray(picture)
    h, w, _ = picture.shape
    return QImage(picture.data, w, h, w * 3, QImage.Format_RGB888).copy()


def png(picture: np.ndarray) -> bytes:
    """The picture as PNG bytes, in memory."""
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.WriteOnly)
    to_qimage(picture).save(buffer, "PNG")
    return bytes(data.data())


def open_picture(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() not in KINDS:
        raise VisionError("I can open PNG, JPG and BMP pictures.")
    reader = QImageReader(str(path))
    reader.setDecideFormatFromContent(True)
    reader.setAutoTransform(True)                        # phones store photos sideways and say so
    size = reader.size()
    if size.isValid() and size.width() * size.height() > MOST_PIXELS:
        raise VisionError("That picture is too big.")
    image = reader.read()
    if image.isNull():
        raise VisionError("That picture could not be opened.")
    return from_qimage(image)


# ---------------------------------------------------------------------------- windows
def windows() -> list[tuple[int, str]]:
    """(handle, title) of every window that can be looked at, front one first. Never ULTRON's own."""
    import pywintypes  # noqa: F401  (first: once PyTorch is loaded, Anaconda's older copy would be found instead)
    import win32con
    import win32gui
    import win32process
    found = []

    def add(handle, _):
        if not win32gui.IsWindowVisible(handle) or win32gui.IsIconic(handle) or win32gui.GetWindow(handle, win32con.GW_OWNER):
            return
        title = win32gui.GetWindowText(handle).strip()
        if not title or title == "Program Manager" or win32process.GetWindowThreadProcessId(handle)[1] == os.getpid():
            return
        cloaked = wintypes.DWORD()                       # Windows keeps some closed store apps around, invisible
        ctypes.windll.dwmapi.DwmGetWindowAttribute(handle, 14, ctypes.byref(cloaked), 4)
        left, top, right, bottom = win32gui.GetWindowRect(handle)
        if not cloaked.value and right - left > 60 and bottom - top > 40:
            found.append((handle, title))
    win32gui.EnumWindows(add, None)
    return found


def look_at_window(handle: int) -> np.ndarray:
    """What one window shows, also when another window is in front of it, as big as it is on the screen."""
    user32 = ctypes.windll.user32
    user32.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
    before = user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))     # real screen sizes, whoever asks
    try:
        return _look_at_window(handle)
    finally:
        if before:
            user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(before))


def _look_at_window(handle: int) -> np.ndarray:
    import pywintypes  # noqa: F401  (first: once PyTorch is loaded, Anaconda's older copy would be found instead)
    import win32gui
    import win32ui
    if not win32gui.IsWindow(handle):
        raise VisionError("That window is closed.")
    if win32gui.IsIconic(handle):
        raise VisionError("That window is minimised. Open it first.")
    left, top, right, bottom = win32gui.GetWindowRect(handle)
    w, h = right - left, bottom - top
    window = win32gui.GetWindowDC(handle)
    screen = memory = bitmap = None
    try:
        screen = win32ui.CreateDCFromHandle(window)
        memory, bitmap = screen.CreateCompatibleDC(), win32ui.CreateBitmap()
        bitmap.CreateCompatibleBitmap(screen, w, h)
        memory.SelectObject(bitmap)
        ok = ctypes.windll.user32.PrintWindow(wintypes.HWND(handle), wintypes.HDC(memory.GetSafeHdc()), 2)   # 2: modern apps too
        bits = np.frombuffer(bitmap.GetBitmapBits(True), np.uint8).reshape(h, w, 4)[:, :, 2::-1].copy()
    except win32ui.error:
        raise VisionError("That window could not be looked at.") from None
    finally:
        if memory is not None:
            memory.DeleteDC()
        if screen is not None:
            screen.DeleteDC()
        win32gui.ReleaseDC(handle, window)
        if bitmap is not None:
            win32gui.DeleteObject(bitmap.GetHandle())
    if not ok or not bits.any():
        raise VisionError("That window doesn't let itself be looked at.")
    shrink = _unscaled(handle)                           # a window that ignores display scaling draws itself smaller
    edge = wintypes.RECT()                               # leave out the invisible border Windows adds for resizing
    if ctypes.windll.dwmapi.DwmGetWindowAttribute(handle, 9, ctypes.byref(edge), ctypes.sizeof(edge)) == 0:
        cut = [round(n * shrink) for n in (max(edge.top - top, 0), edge.bottom - top, max(edge.left - left, 0), edge.right - left)]
        seen = bits[cut[0]:cut[1], cut[2]:cut[3]]
        bits = seen if seen.size else bits
    elif shrink < 1:
        bits = bits[:round(h * shrink), :round(w * shrink)]
    if shrink < 1:                                       # as big as it is on the screen
        image = to_qimage(np.ascontiguousarray(bits))
        bits = from_qimage(image.scaled(round(image.width() / shrink), round(image.height() / shrink), mode=Qt.SmoothTransformation))
    return bits


def _unscaled(handle: int) -> float:
    """How much smaller than on the screen the window draws itself when asked for a picture (1: the same)."""
    try:
        own = ctypes.windll.user32.GetDpiForWindow(wintypes.HWND(handle))
        x, y = ctypes.c_uint(), ctypes.c_uint()
        screen = ctypes.windll.user32.MonitorFromWindow(wintypes.HWND(handle), 2)
        if not own or ctypes.windll.shcore.GetDpiForMonitor(wintypes.HMONITOR(screen), 0, ctypes.byref(x), ctypes.byref(y)) != 0 or not x.value:
            return 1.0
        return min(1.0, own / x.value)
    except (AttributeError, OSError):
        return 1.0


def look_at_screen() -> np.ndarray:
    image = QGuiApplication.primaryScreen().grabWindow(0).toImage()
    if image.isNull():
        raise VisionError("The screen could not be looked at.")
    return from_qimage(image)
