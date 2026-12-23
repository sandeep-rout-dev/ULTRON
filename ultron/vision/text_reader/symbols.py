"""Things on a screen that are not text: icons, window buttons, tick boxes, bullets standing alone.

The reader has to learn to say nothing about them, so practice shows them too: alone, and in front of or behind a line of
text. Signs that look like a real letter, digit or sign are left out, because those it must go on reading."""
from __future__ import annotations

import random

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QRawFont
from PySide6.QtWidgets import QApplication, QStyle

LETTERLIKE = {                               # by eye, from pictures of all signs of each font
    "Segoe MDL2 Assets": """E86C E872 E915 EA81 EBFD EC3C F0B6 F83F E710 E712 E738 E75D E76B E76C E76F E769 E784 E7A5 E7DE E843 E844 E848 E849 E84A E84B E84C E84D E87C E87D E87E E880 E881 E882 E883 E884 E885
        E886 E887 E888 E889 E88B E88C E88D E897 E8C1 E8C9 E8D2 E8D3 E8DB E8DC E8DD E8E7 E8E8 E8E9 E910 E911 E933 E934 E943 E948 E949 E94A E94B E94C E94D E94E E96F E970
        E973 E974 E97D E97E E97F E980 E981 E982 E983 E984 E985 E986 E987 E988 E989 E98A E98F E9AA E9AB E9AD E9AE E9AF E9B0 E9B1 E9B2 E9B3 E9B4 E9B5 E9B6 E9B7 E9B8
        E9B9 E9BA E9BB E9BC EA1F EA21 EA24 EA38 EA84 EC00 EC45 ED3C ED3D ED59 EDAD EDB1 EDB4 EDE0 EDE5 F093 F094 F095 F096 F108 F109 F10A F10B F10C F10D F110 F111 F12F
        F131 F13B F13C F13F F141 F142 F146 F147 F148 F149 F14A F14B F14C F14D F14E F14F F150 F151 F152 F153 F154 F155 F175 F17F F2B7 F3CC F3CD F460 F461 F462 F463 F464
        F465 F466 F4A9 EA83 EBFF F13D ED2E F714 F743 F744 F745 F746 F7AD F7AF F7B0 F7B1 F7B3 F7B5 F7B6 F7B7 F7B9 F7BA F87B F87C F87D F87E F8AA F8AB F8AE""",
    "Marlett": "F030 F068 F069 F071 F06A F06B F06C F06D F073 F0A1 F0A2 F0A3",
    "Webdings": "F020 F030 F03E F069 F06D F073 F07C F0E8",
    "Wingdings": "F020 F06A F06B F07D F07E F080 F081 F082 F083 F084 F085 F086 F087 F088 F089 F08A F08B F08C F08D F08E F08F F090 F091 F092 F093 F094 F095 F09E F09F F0A0 F0A7"}
BUTTONS = [("Segoe MDL2 Assets", "\ue921\ue922\ue923\ue8bb"), ("Segoe Fluent Icons", "\ue921\ue922\ue923\ue8bb"), ("Marlett", "\uf031\uf032\uf072")]
# (Marlett's own "minimise" is a short thick dash, the same picture as a real "-" alone: left out.)
DOTS = "•●▪■◦○‣►▸·"
FACES = [chr(c) for a, b in ((0x1F300, 0x1F321), (0x1F330, 0x1F394), (0x1F3A0, 0x1F3CB), (0x1F400, 0x1F4FD), (0x1F600, 0x1F645), (0x1F680, 0x1F6C6)) for c in range(a, b)]
_glyphs: dict = {}


def glyphs(name: str) -> list[str]:
    """Every picture sign of a symbol font that doesn't look like a letter."""
    if name not in _glyphs:
        f = QFont(name)
        f.setPixelSize(16)
        f.setStyleStrategy(QFont.NoFontMerging)
        raw = QRawFont.fromFont(f)
        no = {int(c, 16) for c in LETTERLIKE["Segoe MDL2 Assets" if name == "Segoe Fluent Icons" else name].split()}
        codes = range(0xE700, 0xF8B4) if name.startswith("Segoe") else range(0xF020, 0xF100)
        _glyphs[name] = [chr(c) for c in codes if c not in no and raw.supportsCharacter(c)]
        if raw.familyName() != name or not _glyphs[name]:
            raise OSError(f"the font {name} is missing")
    return _glyphs[name]


def symbol(r: random.Random, p: QPainter, x: float, middle: float, size: float, ink: QColor, kind: str = "") -> tuple[float, float, float, float]:
    """Paints one thing that is not text; -> its box (x0, y0, x1, y1)."""
    kind = kind or r.choices(["button", "icon", "app", "shell", "face", "box", "dot"], [30, 30, 10, 6, 6, 14, 6])[0]
    box = QRectF(x, middle - size / 2, size, size)
    p.save()
    if kind in ("button", "icon", "dot", "face"):
        if kind == "dot":
            name, sign = r.choice(["Segoe UI Symbol", "Segoe UI", "Arial"]), r.choice(DOTS)
        elif kind == "face":
            name, sign = "Segoe UI Emoji", r.choice(FACES)
        elif kind == "button":
            name, signs = r.choice(BUTTONS)
            sign = r.choice(signs)
        else:
            name = r.choices(["Segoe MDL2 Assets", "Segoe Fluent Icons", "Webdings", "Wingdings", "Marlett"], [35, 30, 14, 14, 7])[0]
            sign = r.choice(glyphs(name))
        f = QFont(name)
        f.setPixelSize(max(6, round(size)))
        p.setFont(f)
        p.setPen(ink if kind != "icon" or r.random() < 0.7 else QColor.fromHsl(r.randint(0, 359), 200, r.randint(70, 180)))
        p.drawText(box.adjusted(-size, -size, size, size), Qt.AlignCenter, sign)
        box = box.adjusted(-0.15 * size, -0.15 * size, 0.15 * size, 0.15 * size)
    elif kind == "shell":                                 # folders, files, drives, warnings, as Windows draws them
        style = QApplication.style()
        style.standardIcon(r.choice(list(QStyle.StandardPixmap))).paint(p, box.toRect())
    elif kind == "app":                                   # a program's own little picture
        p.setPen(Qt.NoPen)
        for _ in range(r.randint(2, 6)):
            p.setBrush(QColor.fromHsl(r.randint(0, 359), r.randint(60, 255), r.randint(50, 210)))
            a, b = sorted(r.uniform(0, 1) for _ in range(2))
            c, d = sorted(r.uniform(0, 1) for _ in range(2))
            q = QRectF(x + a * size, middle + (c - 0.5) * size, max((b - a) * size, 3), max((d - c) * size, 3))
            p.drawRect(q) if r.random() < 0.6 else p.drawEllipse(q)
    else:
        _tick_box(r, p, QRectF(int(x) + 0.5, int(middle - size / 2) + 0.5, int(size) - 1, int(size) - 1), ink)
    p.restore()
    return box.x(), box.y(), box.right(), box.bottom()


def _tick_box(r: random.Random, p: QPainter, q: QRectF, ink: QColor) -> None:
    """A tick box, a round button, the plus and minus of a tree."""
    p.setPen(QPen(ink, r.choice([1, 1, 2])))
    p.setBrush(Qt.NoBrush)
    p.setRenderHint(QPainter.Antialiasing, r.random() < 0.5)
    is_round, inside = r.random() < 0.33, r.choice(["", "", "tick", "cross", "fill", "plus", "minus"])
    p.drawEllipse(q) if is_round else p.drawRoundedRect(q, *[r.choice([0, 0, 2])] * 2)
    mid, k = q.center(), q.width() / 2
    a = 0.55 * k
    if not inside:
        return
    if is_round:
        p.setBrush(ink)
        p.drawEllipse(mid, k / 2, k / 2)
    elif inside == "fill":
        p.fillRect(QRectF(mid.x() - k / 2, mid.y() - k / 2, k, k), ink)
    elif inside == "tick":
        p.drawPolyline([mid + QPointF(-a, 0), mid + QPointF(-0.1 * k, 0.5 * k), mid + QPointF(0.6 * k, -0.5 * k)])
    else:
        for u, v in {"cross": [((-a, -a), (a, a)), ((-a, a), (a, -a))], "plus": [((-a, 0), (a, 0)), ((0, -a), (0, a))], "minus": [((-a, 0), (a, 0))]}[inside]:
            p.drawLine(mid + QPointF(*u), mid + QPointF(*v))
