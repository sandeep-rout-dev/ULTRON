"""Practice lines that go the same way as in real use: a small piece of a window is drawn as a program would draw it (GDI,
GDI+ or Qt), with icons, tick boxes and frames as programs have them, enlarged as look_at_window() enlarges windows that
ignore scaling; then its lines are found with find_lines() and cut with cut().

The label is what can be seen in the cut line, worked out from where each word was put: a whole line gives its text, a
piece the words in it, a symbol alone nothing, a symbol beside text the text alone. Two lines glued together, or a word
cut through, have no honest label and are dropped."""
from __future__ import annotations

import ctypes
import random
from collections import Counter
from ctypes import wintypes
from dataclasses import dataclass, field

import cv2
import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QImage, QPainter

from ..image_processing import from_qimage, to_qimage
from . import CHARS
from . import practice as P
from . import windows_text as W
from .lines import HEIGHT, Found, cut, find_lines
from .symbols import symbol

WINDOW_FONTS = ["Segoe UI", "Tahoma", "Microsoft Sans Serif", "Arial", "Calibri", "Consolas", "Courier New", "Times New Roman", "Cambria"]
OLD_FONTS = {"MS Sans Serif": (11, 13, 16), "MS Serif": (11, 13, 16), "Fixedsys": (13,), "System": (13, 16), "Courier": (13, 16), "Small Fonts": (11,), "Terminal": (13, 16)}      # drawn dot by dot
POINTS, OFTEN = (8, 8.25, 9, 9.75, 10, 11, 12, 14), (22, 12, 25, 6, 14, 10, 7, 4)      # letter sizes programs use
COLOURS = [((0, 0, 0), (255, 255, 255), 5), ((0, 0, 0), (240, 240, 240), 3), ((255, 255, 255), (0, 120, 215), 1), ((0, 102, 204), (255, 255, 255), 1),
           ((109, 109, 109), (240, 240, 240), 1), ((150, 150, 150), (243, 243, 243), 1), ((255, 255, 255), (32, 32, 32), 2), ((212, 212, 212), (30, 30, 30), 1)]      # (ink, ground, how often)
TRICKY = ("II III IV VI VII VIII XI Ill All AI Al Illinois illegal billion lily million Bill Il lI l1 1l I/O IL ill will still filling 0O O2 CO2 B2B S5 5S $5 S$ corner modern "
          "burn barn morning return clear cloud dark order o'clock l'eau it's don't 1st 11 111 1,111 0.1 0.01 10:01 -1 +1 =1 a=b x=1 i.e. e.g. No. vs. etc. "
          "my_file new_name_2 __init__ x_1 [] [x] [1] () {}").split()
WIDEST = 800                          # pixels along a cut line; longer ones are dropped (P.WIDEST = 720 is what we aim for)
COUNTS: Counter = Counter()           # what became of the found lines


@dataclass
class Row:
    text: str
    x: float
    base: float                       # the row the letters stand on
    spans: list                       # (from, to) of every word


@dataclass
class Page:
    picture: np.ndarray
    rows: list[Row]
    px: float                         # letter size
    symbols: list = field(default_factory=list)       # boxes (x0, y0, x1, y1) of things that are not text


# ---------------------------------------------------------------------------- the three ways of drawing
def _word_ends(text: str) -> list[tuple[int, int]]:
    out, at = [], 0
    for w in text.split(" "):
        out.append((at, at + len(w)))
        at += len(w) + 1
    return out


def _fit(text: str, spans: list, most: float) -> str:
    """As many words as fit; at least a few letters."""
    ends = _word_ends(text)
    n = sum(b - spans[0][0] <= most for _, b in spans)
    return text[:ends[n - 1][1] if n else max(1, int(len(text) * most / max(spans[-1][1] - spans[0][0], 1)))].strip()


class Classic(W.Gdi):
    """Programs that draw with GDI."""

    def __init__(self):
        super().__init__()
        self.g.GetGlyphIndicesW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        self.g.GetTextExtentExPointW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        self.holes: dict = {}

    def lacks(self, name: str, bold: bool, italic: bool) -> set:
        """The characters this font would draw as an empty box."""
        key = name, bold, italic
        if key not in self.holes:
            f, index = self.font(name, 16, bold, italic, W.CLEARTYPE), (wintypes.WORD * len(CHARS))()
            if f and name not in OLD_FONTS:
                self.g.SelectObject(self.dc, f[0])
                self.g.GetGlyphIndicesW(self.dc, CHARS, len(CHARS), index, 1)
            self.holes[key] = {c for c in CHARS if not c.isascii()} if name in OLD_FONTS else {c for c, i in zip(CHARS, index) if i == 0xFFFF}
        return self.holes[key]

    def spans(self, text: str) -> list:
        dx, size = (ctypes.c_int * len(text))(), wintypes.SIZE()
        self.g.GetTextExtentExPointW(self.dc, text, len(text), 0, None, dx, ctypes.byref(size))
        at = [0, *dx]
        return [(at[a], at[b]) for a, b in _word_ends(text)]

    def page(self, r, texts, name, px, bold, italic, ink, back, most, indent, spread) -> Page | None:
        f = self.font(name, round(px), bold, italic, r.choices([W.CLEARTYPE, W.SMOOTH, W.ROUGH], [74, 13, 13])[0])
        if not f:
            return None
        self.g.SelectObject(self.dc, f[0])
        m = W._Metric()
        self.g.GetTextMetricsW(self.dc, ctypes.byref(m))
        gap, edge, rows = round((m.height + m.external) * spread), round(px) + 4, []
        for k, (t, x) in enumerate(zip(texts, indent)):
            t = _fit(t, self.spans(t), most)
            if t:
                x = edge + round(x)
                rows.append(Row(t, x, edge + f[1] + k * gap, [(x + a, x + b) for a, b in self.spans(t)]))
        if not rows:
            return None
        w, h = int(max(q.spans[-1][1] for q in rows)) + edge, edge + f[1] + (len(texts) - 1) * gap + f[2] + edge
        if w > W.WIDE or h > W.TALL:
            return None
        self.g.GdiFlush()
        self.board[:h, :w, :3] = back[::-1]
        self.g.SetTextColor(self.dc, ink[0] | ink[1] << 8 | ink[2] << 16)
        for q in rows:
            self.g.TextOutW(self.dc, int(q.x), int(q.base), q.text, len(q.text))
        self.g.GdiFlush()
        return Page(self.board[:h, :w, 2::-1].copy(), rows, px)


class DotNet(W.GdiPlus):
    """Older .NET programs, which draw with GDI+."""

    def __init__(self):
        super().__init__()
        self.format, self.regions = ctypes.c_void_p(), []
        self._ok(self.g.GdipCreateStringFormat(0, 0, ctypes.byref(self.format)))
        for _ in range(32):                               # GDI+ measures up to 32 words at a time
            a = ctypes.c_void_p()
            self._ok(self.g.GdipCreateRegion(ctypes.byref(a)))
            self.regions.append(a)

    def spans(self, text: str, f) -> list:
        ends = _word_ends(text)
        ranges = (ctypes.c_int * (2 * len(ends)))(*[n for a, b in ends for n in (a, b - a)])
        self._ok(self.g.GdipSetStringFormatMeasurableCharacterRanges(self.format, len(ends), ranges))
        some = (ctypes.c_void_p * len(ends))(*[a.value for a in self.regions[:len(ends)]])
        self._ok(self.g.GdipMeasureCharacterRanges(self.on, ctypes.c_wchar_p(text), len(text), f[0], ctypes.byref(W._RectF(0, 0, 9999, 999)), self.format, len(ends), some))
        out, box = [], W._RectF()
        for a in self.regions[:len(ends)]:
            self._ok(self.g.GdipGetRegionBounds(a, self.on, ctypes.byref(box)))
            out.append((box.x, box.x + box.w))
        return out

    def drawn(self, text: str, f, brush, back, tall: float) -> list:
        """spans(), put right: at small sizes GDI+ may draw a line up to a letter shorter than it says."""
        spans = self.spans(text, f)
        w, h = min(int(spans[-1][1]) + 12, W.WIDE), min(int(tall) + 6, W.TALL)
        self.board[:h, :w, :3] = back[::-1]
        self._ok(self.g.GdipDrawString(self.on, ctypes.c_wchar_p(text), -1, f[0], ctypes.byref(W._RectF(2, 2, 0, 0)), None, brush))
        self.g.GdipFlush(self.on, 1)
        there = (np.abs(self.board[:h, :w, :3].astype(np.int16) - np.array(back[::-1], np.int16)) > 40).any(axis=(0, 2))
        if not there.any():
            return spans
        x0, said, real = spans[0][0], spans[-1][1], float(np.flatnonzero(there)[-1]) - 1
        k = min(1.0, (real - x0 + 0.05 * tall) / max(said - x0, 1.0)) if said - real > 0.2 * tall else 1.0
        return [(x0 + (a - x0) * k, x0 + (b - x0) * k) for a, b in spans]

    def page(self, r, texts, name, px, bold, italic, ink, back, most, indent, spread) -> Page | None:
        f = self.font(name, px, bold, italic)
        if not f:
            return None
        self._ok(self.g.GdipSetTextRenderingHint(self.on, r.choices([0, 5, 3, 4, 1], [60, 15, 12, 8, 5])[0]))
        tall, brush = ctypes.c_float(), ctypes.c_void_p()
        self._ok(self.g.GdipGetFontHeight(f[0], self.on, ctypes.byref(tall)))
        self._ok(self.g.GdipCreateSolidFill(ctypes.c_uint32(0xFF000000 | ink[0] << 16 | ink[1] << 8 | ink[2]), ctypes.byref(brush)))
        gap, edge, rows = tall.value * spread, int(px) + 4, []
        try:
            for k, (t, x) in enumerate(zip(texts, indent)):
                t = " ".join(t.split(" ")[:32])
                t = _fit(t, self.spans(t, f), most)
                if t:
                    x = edge + round(x)
                    rows.append(Row(t, x, edge + k * gap + f[2], [(x + a, x + b) for a, b in self.drawn(t, f, brush, back, tall.value)]))
            w, h = int(max((q.spans[-1][1] for q in rows), default=W.WIDE)) + edge, int(edge + len(texts) * gap) + edge
            if w > W.WIDE or h > W.TALL:
                return None
            self.board[:h, :w, :3] = back[::-1]
            for q in rows:
                self._ok(self.g.GdipDrawString(self.on, ctypes.c_wchar_p(q.text), -1, f[0], ctypes.byref(W._RectF(q.x, q.base - f[2], 0, 0)), None, brush))
            self.g.GdipFlush(self.on, 1)
        finally:
            self.g.GdipDeleteBrush(brush)
        return Page(self.board[:h, :w, 2::-1].copy(), rows, px)


class Modern:
    """Newer programs and browsers: Qt draws with DirectWrite, as they do."""

    def page(self, r, texts, name, px, bold, italic, ink, back, most, indent, spread) -> Page | None:
        f = P.font(name, max(1, round(px)), bold, italic)
        fm = QFontMetricsF(f)

        def spans(t):
            return [(fm.horizontalAdvance(t[:a]), fm.horizontalAdvance(t[:b])) for a, b in _word_ends(t)]
        gap, edge, part, rows = fm.lineSpacing() * spread, int(px) + 4, r.random(), []
        for k, (t, x) in enumerate(zip(texts, indent)):
            t = _fit(t, spans(t), most)
            if t:
                x = edge + x + part
                rows.append(Row(t, x, edge + fm.ascent() + k * gap, [(x + a, x + b) for a, b in spans(t)]))
        if not rows:
            return None
        image = QImage(int(max(q.spans[-1][1] for q in rows)) + edge, int(edge + len(texts) * gap) + edge, QImage.Format_RGB32)
        image.fill(QColor(*back))
        p = QPainter(image)
        p.setFont(f)
        p.setPen(QColor(*ink))
        for q in rows:
            p.drawText(QPointF(q.x, q.base), q.text)
        p.end()
        return Page(from_qimage(image), rows, px)


_pens: dict = {}


def pen(kind: str):
    if kind not in _pens:
        _pens[kind] = {"gdi": Classic, "gdi+": DotNet, "qt": Modern}[kind]()
    return _pens[kind]


# ---------------------------------------------------------------------------- a piece of a window
def _colours(r: random.Random) -> tuple[tuple, tuple]:
    """(ink, ground): often the ones Windows and its programs really use."""
    if r.random() < 0.4:
        return r.choices(COLOURS, [c[2] for c in COLOURS])[0][:2]
    back, ink = P.colours(r, r.random() < 0.45)
    return ink.getRgb()[:3], back.getRgb()[:3]


def _size(r: random.Random, kind: str) -> tuple[float, float]:
    """(letter size in pixels as drawn, how much the window is enlarged afterwards)"""
    px = r.choices(POINTS, OFTEN)[0] * 96 / 72
    if kind != "qt" and r.random() < 0.65 or kind == "qt" and r.random() < 0.25:        # ignores display scaling: drawn small, then enlarged
        zoom = r.choices([1.25, 1.5, 1.75, 2.0], [2, 6, 1, 1])[0]
    else:                                                 # draws itself at the screen's own scaling
        zoom, px = 1.0, px * r.choices([1.0, 1.25, 1.5, 2.0], [4, 2, 4, 1])[0]
    return px, zoom


def _say(r: random.Random, words: P.Words) -> str:
    """Text as in windows: with the pairs of letters that small print makes alike, places with > between, and three dots."""
    way = r.random()
    if way < 0.10:
        some = words.few(1, 5).split()
        some.insert(r.randint(0, len(some)), r.choice(TRICKY))
        return " ".join(some)
    if way < 0.14:
        return " > ".join(words.few(1, 2) for _ in range(r.randint(2, 5)))
    if way < 0.18:
        return r.choice(P.MENU) + r.choice(["...", "...", ":", "?"])
    return " ".join(words.anything().split())


def _frames(r: random.Random, page: Page, ink: tuple, back: tuple, kind: str) -> None:
    """What programs draw around text: text boxes and buttons, the outline of a list, the lines of a table, an underline, the text cursor."""
    a, px, m = page.picture, page.px, lambda lo, hi: r.uniform(lo, hi)
    tone = m(0.2, 0.9)
    colour = (0, 120, 215) if r.random() < 0.12 else tuple(int(b + (i - b) * tone) for i, b in zip(ink, back))
    thick = 1 if r.random() < 0.85 else 2

    def box(x0, y0, x1, y1):
        cv2.rectangle(a, (round(x0), round(y0)), (min(round(x1), a.shape[1] - 1), min(round(y1), a.shape[0] - 1)), colour, thick)
    top, bottom = lambda q: q.base - 0.82 * px, lambda q: q.base + 0.24 * px
    left, right = min(q.x for q in page.rows), max(q.spans[-1][1] for q in page.rows)
    if kind == "boxes":
        for q in page.rows:
            box(q.x - m(2, 0.7 * px), top(q) - m(2, 0.35 * px), q.spans[-1][1] + m(2, 4 * px), bottom(q) + m(2, 0.35 * px))
    elif kind == "list":
        box(left - m(2, 6), top(page.rows[0]) - m(2, 6), right + m(2, 3 * px), bottom(page.rows[-1]) + m(2, 6))
    elif kind == "table":
        for q, s in zip(page.rows, page.rows[1:]):
            y = round((bottom(q) + top(s)) / 2)
            cv2.line(a, (0, y), (a.shape[1], y), colour, 1)
        x = round(left - m(3, 0.6 * px))
        cv2.line(a, (x, 0), (x, a.shape[0]), colour, 1)
    elif kind == "under":
        for q in page.rows:
            y = round(q.base + max(1, px / 10)) + r.randint(0, 1)
            cv2.line(a, (round(q.x), y), (round(q.spans[-1][1]), y), ink, max(1, round(px / 16)))
    else:                                                 # the cursor, where someone is writing
        q = r.choice(page.rows)
        x = round(q.spans[-1][1]) + r.randint(1, 2)
        cv2.line(a, (x, round(top(q) - 1)), (x, round(bottom(q) + 1)), ink, 1)


def _enlarged(r: random.Random, page: Page, zoom: float) -> Page:
    """As look_at_window() does it. Windows hands over the picture of such a window moved by a part of a pixel, which blurs it a
    little: by about (0.1, 0.4) in all 14 real windows measured, at a display scaling of 150%."""
    a, (h, w) = page.picture, page.picture.shape[:2]
    dx, dy = r.choices([(max(0.0, r.gauss(0.1, 0.07)), r.gauss(0.4, 0.07)), (r.random(), r.random()), (0.0, 0.0)], [50, 25, 25])[0]
    if dx or dy:
        a = cv2.warpAffine(a, np.float32([[1, 0, dx], [0, 1, dy]]), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a = from_qimage(to_qimage(a).scaled(round(w * zoom), round(h * zoom), mode=Qt.SmoothTransformation))
    return Page(a, [Row(q.text, (q.x + dx) * zoom, (q.base + dy) * zoom, [((x0 + dx) * zoom, (x1 + dx) * zoom) for x0, x1 in q.spans]) for q in page.rows], page.px * zoom,
                [((x0 + dx) * zoom, (y0 + dy) * zoom, (x1 + dx) * zoom, (y1 + dy) * zoom) for x0, y0, x1, y1 in page.symbols])


def draw_page(r: random.Random, say, fonts: list[str], kind: str = "", size: tuple | None = None, lines: int = 0, symbols: str = "", clear: bool = False) -> Page | None:
    """symbols: "" now and then beside a line, "alone" on their own, "none". clear: large plain black text, to check the labels with."""
    kind = kind or r.choices(["gdi", "gdi+", "qt"], [38, 34, 28])[0]
    px, zoom = size or _size(r, kind)
    name = r.choice(WINDOW_FONTS) if r.random() < 0.5 and not clear else r.choice(fonts)
    if kind == "gdi" and not size and r.random() < 0.08:
        name = r.choice(list(OLD_FONTS))
        px = r.choice(OLD_FONTS[name])
    ink, back = ((0, 0, 0), (255, 255, 255)) if clear else _colours(r)
    frame = "" if clear or symbols or r.random() > 0.24 else r.choices(["boxes", "list", "table", "under", "cursor"], [35, 20, 15, 18, 12])[0]
    spread = r.uniform(1.5, 2.2) if frame in ("boxes", "table") else 1.0 if r.random() < 0.65 else r.uniform(1.0, 1.7)
    n = lines or r.choices([1, 3, 4, 5], [6, 50, 26, 18])[0]
    while n > 1 and px * 1.35 * n * spread + 2 * px > W.TALL - 20:
        n -= 1
    beside = "" if clear or symbols or frame else r.choices(["", "before", "after"], [70, 24, 6])[0]
    room = r.uniform(1.2, 2.0) * px if beside == "before" else 0.0
    indent = [room + (r.uniform(0, 4) * px if r.random() < 0.15 else 0.0) for _ in range(n)]
    bold, italic = r.random() < 0.14, r.random() < 0.06
    holes = pen("gdi").lacks(name, bold, italic) if kind != "qt" else set()          # Qt borrows missing letters from other fonts
    texts = []
    while len(texts) < n:
        t = say()
        if t and not holes.intersection(t):
            texts.append(t)
    page = pen(kind).page(r, texts, name, px, bold, italic, ink, back, 25.5 * px, indent, spread)
    if page is None:
        return None
    if frame:
        page.picture = np.ascontiguousarray(page.picture)
        _frames(r, page, ink, back, frame)
    if beside or symbols == "alone":
        a, many, far = page.picture, r.randint(3, 5), 2.4 * px
        more = far * (many + 1) if symbols == "alone" else 2.5 * px if beside == "after" else 0
        image = to_qimage(cv2.copyMakeBorder(a, 0, 0, 0, int(more), cv2.BORDER_CONSTANT, value=[int(c) for c in back]))
        p, colour = QPainter(image), QColor(*ink)
        if beside:                                        # never a bullet: "• text" is read with it
            which = r.choice(["app", "icon", "icon", "shell", "face", "box", "box"] if beside == "before" else ["icon", "icon", "box", "button"])
            for q in page.rows:
                s, off = r.uniform(0.85, 1.35) * px, r.uniform(0.25, 0.6) * px
                page.symbols.append(symbol(r, p, max(1.0, q.x - off - s) if beside == "before" else q.spans[-1][1] + off, q.base - 0.36 * px, s, colour, which))
        else:
            for k in range(many):
                page.symbols.append(symbol(r, p, a.shape[1] + (k + 0.5) * far, r.choice(page.rows).base - 0.36 * px, r.uniform(0.7, 1.4) * px, colour))
        p.end()
        page.picture = from_qimage(image)
    return _enlarged(r, page, zoom) if zoom != 1 else page


# ---------------------------------------------------------------------------- what can be seen in a found line
def label(f: Found, page: Page) -> str | None:
    """The words in the found line, "" when it holds only symbols, None when there is no honest answer."""
    pad = 0.12 * f.h + 1                                  # cut() shows this much more on every side
    left, right, top, bottom = f.cx - f.w / 2, f.cx + f.w / 2, f.cy - f.h / 2, f.cy + f.h / 2
    if abs(np.tan(np.radians(f.angle))) * f.w / 2 > 0.35 * page.px:         # the finder saw a slope: near the ends other rows would show
        COUNTS["tilted"] += 1
        return None
    band, rows = 0.5 * page.px, []                        # where the small letters of a row stand
    for q in page.rows:
        if q.spans[0][0] < right and q.spans[-1][1] > left:
            rows.append((max(0.0, min(bottom, q.base) - max(top, q.base - band)) / band, q))
    rows.sort(key=lambda a: -a[0])
    beside = [s for s in page.symbols if s[0] < right and s[2] > left and s[1] < bottom and s[3] > top]
    if not rows or rows[0][0] < 0.25:
        COUNTS["symbol alone" if beside else "nothing there"] += 1
        return "" if beside else None
    if len(rows) > 1 and rows[1][0] > 0.35:
        COUNTS["glued"] += 1
        return None
    if rows[0][0] < 0.6:
        COUNTS["off its row"] += 1
        return None
    q, near = rows[0][1], 0.12 * page.px + 0.5            # a letter's cell is a little wider than its ink
    inside = [k for k, (a, b) in enumerate(q.spans) if a >= left - pad - near and b <= right + pad + near]
    touched = [k for k, (a, b) in enumerate(q.spans) if b > left - pad + near and a < right + pad - near]
    if not inside and not touched and beside:
        COUNTS["symbol alone"] += 1
        return ""
    if inside != touched or not inside:
        COUNTS["a word cut through"] += 1
        return None
    text = " ".join(q.text.split(" ")[k] for k in inside)
    if "_" in text and bottom + pad < q.base + 0.2 * page.px:
        COUNTS["underscore cut off"] += 1
        return None
    COUNTS["whole line" if len(inside) == len(q.spans) else "piece"] += 1
    return text


def _seen(r: random.Random, page: Page | None) -> list[tuple[np.ndarray, str]]:
    if page is None:
        COUNTS["page not drawn"] += 1
        return []
    grey, out = cv2.cvtColor(page.picture, cv2.COLOR_RGB2GRAY), []
    for f in find_lines(page.picture):
        text = label(f, page)
        if text is None:
            continue
        if r.random() < 0.35:                             # another program, another screen: boxes that sit a little differently
            f = Found(f.cx, f.cy + r.gauss(0, 0.03) * f.h, f.w + r.uniform(0, 0.1) * f.h, f.h * r.uniform(0.96, 1.2), f.angle)
        line = cut(grey, f)
        if text and r.random() < 0.25:                    # and letters a little narrower or wider
            line = cv2.resize(line, (max(8, round(line.shape[1] * r.uniform(0.9, 1.12))), HEIGHT), interpolation=cv2.INTER_LINEAR)
        if line.shape[1] > WIDEST or line.shape[1] // 2 < len(text) + 2:
            COUNTS["too long" if line.shape[1] > WIDEST else "too narrow"] += 1
        else:
            out.append((line, text))
    return out


def windows_lines(r: random.Random, words: P.Words, fonts: list[str] = P.PRACTICE_FONTS, **page) -> list[tuple[np.ndarray, str]]:
    """Every line of one small piece of a window that has an honest label (about 3)."""
    return [a for a in _seen(r, draw_page(r, lambda: _say(r, words), fonts, **page)) if a[1]]


def _button_word(r: random.Random) -> str:
    return " ".join(r.choice(P.MENU) for _ in range(r.randint(1, 3)))


def not_texts(r: random.Random) -> list[tuple[np.ndarray, str]]:
    """Window buttons, icons, tick boxes and lone bullets beside a line of text, each cut out as the finder cuts it."""
    return [a for a in _seen(r, draw_page(r, lambda: _button_word(r), WINDOW_FONTS, lines=r.randint(1, 2), symbols="alone")) if not a[1]]


def lone_signs(r: random.Random, fonts: list[str] = P.PRACTICE_FONTS) -> list[tuple[np.ndarray, str]]:
    """Real single characters, each alone on its line: the counterweight to not_texts(). Not a bullet (alone, that is a symbol)
    and not a long dash (a "minimise" button looks the same)."""
    every = CHARS.strip().replace("•", "").replace("—", "")

    def say():
        return r.choice(r.choices(["0123456789", "xXoOIli-=+", every], [4, 4, 2])[0]) if r.random() < 0.65 else _button_word(r)
    return [a for a in _seen(r, draw_page(r, say, fonts, lines=5, symbols="none")) if len(a[1]) == 1]
