"""Phase 11: vision. Pictures, Windows' reader, the camera's rules, and the Vision page's rules (looks only when
asked, never saves a picture, text in a picture is never an order)."""
from __future__ import annotations

import os

import numpy as np
import pytest
import torch  # noqa: F401  (before Qt, see scripts/app.py)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtGui import QColor, QFont, QFontDatabase, QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from ultron.vision import image_processing as ip  # noqa: E402
from ultron.vision.screen_analysis import Line, WindowsReader, page_text  # noqa: E402


@pytest.fixture(scope="session", autouse=True)
def app():
    app = QApplication.instance() or QApplication([])
    QFontDatabase.addApplicationFont("C:/Windows/Fonts/segoeui.ttf")      # without a real screen Qt knows no fonts
    yield app


@pytest.fixture
def reader():
    r = WindowsReader()
    yield r
    r.close()


def draw(*lines, size=24, dark=False) -> np.ndarray:
    image = QImage(900, 60 + 50 * len(lines), QImage.Format_RGB888)
    image.fill(QColor("#101014" if dark else "white"))
    p = QPainter(image)
    p.setPen(QColor("white" if dark else "black"))
    f = QFont("Segoe UI")
    f.setPixelSize(size)
    p.setFont(f)
    for i, text in enumerate(lines):
        p.drawText(30, 50 + 50 * i, text)
    p.end()
    return ip.from_qimage(image)


# ---------------------------------------------------------------------------- pictures
def test_pictures_go_to_qt_and_back_unchanged():
    a = np.random.default_rng(0).integers(0, 256, (7, 11, 3), dtype=np.uint8)      # an odd width: rows are padded
    assert np.array_equal(ip.from_qimage(ip.to_qimage(a)), a)


def test_open_picture(tmp_path):
    a = draw("hello")
    for end in ("png", "bmp"):
        ip.to_qimage(a).save(str(tmp_path / f"a.{end}"))
        assert np.array_equal(ip.open_picture(tmp_path / f"a.{end}"), a)
    (tmp_path / "bad.png").write_text("not a picture")
    for name in ("bad.png", "missing.png", "notes.txt"):
        with pytest.raises(ip.VisionError):
            ip.open_picture(tmp_path / name)


def test_a_huge_picture_is_refused(tmp_path, monkeypatch):
    ip.to_qimage(draw("hello")).save(str(tmp_path / "a.png"))
    monkeypatch.setattr(ip, "MOST_PIXELS", 1000)
    with pytest.raises(ip.VisionError, match="too big"):
        ip.open_picture(tmp_path / "a.png")


def test_windows_never_lists_itself_and_a_closed_window_is_reported():
    found = ip.windows()
    import win32process
    for handle, title in found:
        assert title and win32process.GetWindowThreadProcessId(handle)[1] != os.getpid()
    with pytest.raises(ip.VisionError, match="closed"):
        ip.look_at_window(1)


# ---------------------------------------------------------------------------- reading
def test_windows_reader_reads_light_and_dark(reader):
    for dark in (False, True):
        lines = reader.read(draw("Meet Priya at 5 pm", "Total: 240 rupees", dark=dark))
        assert [a.text for a in lines] == ["Meet Priya at 5 pm", "Total: 240 rupees"]
        assert 20 < lines[0].x < 40 and lines[0].y < 50 < lines[1].y and lines[0].h < 40


def test_the_reader_starts_again_after_its_helper_died(reader):
    assert [a.text for a in reader.read(draw("Good morning"))] == ["Good morning"]
    reader._helper.kill()
    reader._helper.wait()
    assert [a.text for a in reader.read(draw("Good evening"))] == ["Good evening"]
    reader.close()
    assert reader._helper is None


def test_a_reader_that_hangs_is_stopped():
    r = WindowsReader(longest=0.0)
    with pytest.raises(ip.VisionError, match="did not answer"):
        r.read(draw("Good morning"))
    assert r._helper is None


def test_an_empty_picture_has_no_text(reader):
    assert reader.read(np.full((200, 300, 3), 255, np.uint8)) == []


def test_reading_leaves_no_file_behind(tmp_path, monkeypatch, reader):
    for name in ("TEMP", "TMP"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.chdir(tmp_path)
    reader.read(draw("hello there"))
    left = [f for f in tmp_path.rglob("*") if f.is_file() and not f.name.startswith("__PSScriptPolicyTest")]
    assert left == []


def test_page_text_keeps_rows_together():
    page = [Line("40.00", 300, 12, 50, 18), Line("Milk", 10, 10, 40, 20), Line("Bread", 10, 50, 50, 20), Line("30.00", 300, 49, 50, 20)]
    assert page_text(page) == "Milk   40.00\nBread   30.00"
    assert page_text([]) == ""
