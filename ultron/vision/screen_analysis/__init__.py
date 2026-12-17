"""Reading the text in a picture.

A reader takes a picture and gives back lines of text with the place each one stands. Windows' own reader is one
(part of Windows, offline); ULTRON's own, trained from random weights, is the other (Phase 11 plan)."""
from __future__ import annotations

import base64
import json
import math
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..image_processing import VisionError, png

HERE = Path(__file__).parent
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
BIGGEST = 10_000                    # Windows' reader takes pictures up to this many pixels a side


@dataclass
class Line:
    """Text and its box in the picture. On a tilted page (`angle`, degrees, clockwise) the box is upright, round the same middle."""
    text: str
    x: float
    y: float
    w: float
    h: float
    angle: float = 0.0


def turned(x: float, y: float, degrees: float, about: tuple[float, float] = (0.0, 0.0)) -> tuple[float, float]:
    a, dx, dy = math.radians(degrees), x - about[0], y - about[1]
    return about[0] + dx * math.cos(a) - dy * math.sin(a), about[1] + dx * math.sin(a) + dy * math.cos(a)


class WindowsReader:
    """Windows' own text reader (Windows.Media.Ocr). The picture goes to it through memory, never through a file.
    Its helper program starts with the first picture and stays until close(), so later ones are quick."""
    name = "Windows' reader"

    def __init__(self, longest: float = 30.0):
        self.longest = longest
        self._helper: subprocess.Popen | None = None
        self._one = threading.Lock()

    def warm(self) -> None:
        with self._one:
            self._start()

    def _start(self) -> subprocess.Popen:
        if self._helper is None or self._helper.poll() is not None:
            self._helper = subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File",
                                             str(HERE / "windows_reader.ps1")], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
        return self._helper

    def read(self, picture: np.ndarray) -> list[Line]:
        if max(picture.shape[:2]) > BIGGEST:
            raise VisionError("That picture is too big to read.")
        data = base64.b64encode(png(picture)) + b"\n"
        with self._one:
            answer = b""
            try:
                helper = self._start()
                too_long = threading.Timer(self.longest, helper.kill)
                too_long.start()
                try:
                    helper.stdin.write(data)
                    helper.stdin.flush()
                    answer = helper.stdout.readline()
                finally:
                    too_long.cancel()
            except OSError:
                pass
            if not answer.strip():
                self._end()
                raise VisionError("Windows' text reader did not answer.")
        said = json.loads(base64.b64decode(answer))
        if "error" in said:
            raise VisionError("Windows' text reader did not work: " + said["error"])
        out, angle = [], said["angle"]                    # Windows gives places as if the page had been straightened
        for a in said["lines"]:
            x, y = turned(a["x"] + a["w"] / 2, a["y"] + a["h"] / 2, angle, (said["width"] / 2, said["height"] / 2))
            out.append(Line(a["text"], x - a["w"] / 2, y - a["h"] / 2, a["w"], a["h"], angle))
        return out

    def _end(self) -> None:
        helper, self._helper = self._helper, None
        if helper is not None:
            helper.kill()
            helper.wait()
            helper.stdin = None                           # it may still hold part of a picture; don't send it
            helper.stdout.close()

    def close(self) -> None:
        with self._one:
            self._end()


def page_text(lines: list[Line]) -> str:
    """The lines as one text, top to bottom. Pieces standing side by side (a label and its price) share a line."""
    straight = []
    for a in lines:
        x, y = turned(a.x + a.w / 2, a.y + a.h / 2, -a.angle)
        straight.append(Line(a.text, x - a.w / 2, y - a.h / 2, a.w, a.h))
    lines, rows = straight, []
    for line in sorted(lines, key=lambda a: a.y + a.h / 2):
        middle = line.y + line.h / 2
        row = rows[-1] if rows else None
        if row and row[0].y < middle < row[0].y + row[0].h and abs(middle - row[0].y - row[0].h / 2) < 0.5 * min(line.h, row[0].h):
            row.append(line)
        else:
            rows.append([line])
    return "\n".join("   ".join(p.text for p in sorted(row, key=lambda a: a.x)) for row in rows)
