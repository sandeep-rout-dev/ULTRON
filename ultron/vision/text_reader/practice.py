"""Drawn text, for practising and for the frozen tests: words from several sources, set in many fonts on this computer,
on screens and on photo-like pages. Every picture comes with the text in it and where each piece stands.

Which fonts and which articles are kept for the tests is fixed here; practice never uses them."""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter

from ...paths import DATA
from ..image_processing import from_qimage
from . import CHARS

WIKI = DATA / "datasets" / "simplewiki" / "simplewiki-20261201.jsonl"

# Only the tests (and never practice) use these. Near copies of them under other names are in neither list:
# MS Reference Sans Serif (Verdana), Lucida Sans Typewriter (Lucida Console).
TEST_FONTS = ["Verdana", "Georgia", "Trebuchet MS", "Candara", "Corbel", "Constantia", "Lucida Console", "Bahnschrift"]
COMMON_FONTS = ["Segoe UI", "Arial", "Calibri", "Times New Roman", "Consolas", "Cambria", "Tahoma", "Courier New"]
PRACTICE_FONTS = COMMON_FONTS + [
    "Microsoft Sans Serif", "Garamond", "Book Antiqua", "Century Gothic", "Century Schoolbook", "Franklin Gothic Book", "Gill Sans MT",
    "Rockwell", "Palatino Linotype", "Lucida Sans", "Lucida Bright", "Lucida Fax", "Bookman Old Style", "Bell MT", "Cascadia Mono",
    "Cascadia Code", "Nirmala UI", "Ebrima", "Dubai", "Tw Cen MT", "Perpetua", "Goudy Old Style", "Swis721 BT", "Dutch801 Rm BT",
    "Yu Gothic UI", "Malgun Gothic", "Microsoft YaHei UI", "Sylfaen", "Calisto MT", "Californian FB", "High Tower Text",
    "HP Simplified", "Artifakt Element", "Comic Sans MS", "Centaur", "Segoe UI Variable", "Century", "Eras ITC", "Maiandra GD", "OCR A"]
FIXED = {"Consolas", "Courier New", "Cascadia Mono", "Cascadia Code", "Lucida Console", "OCR A"}


# ---------------------------------------------------------------------------- words
def part(title: str) -> str:
    """Which articles are for what: 1 in 50 for the tests, 1 in 50 for making choices, the rest for practice."""
    return {0: "test", 1: "choose"}.get(int(hashlib.md5(title.encode()).hexdigest(), 16) % 50, "practice")


def usable(text: str) -> bool:
    return all(c in CHARS for c in text)


def sentences(which: str, most: int = 200_000) -> list[str]:
    out = []
    with WIKI.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if part(row["title"]) != which:
                continue
            for s in re.split(r"(?<=[.!?])\s+|\n+", row["text"]):
                s = " ".join(s.split())
                if 20 <= len(s) <= 220 and usable(s) and not set(s) & set("|{}<>\\"):     # no left-over table markup
                    out.append(s)
            if len(out) >= most:
                break
    return out


MENU = ("Open Save Print Share Copy Paste Cut Undo Redo Find Replace Settings Help About Close Exit New Edit View Insert Tools Window File Home "
        "Back Next Cancel Apply OK Yes No Delete Rename Download Upload Sign in Sign out Profile Search History Bookmarks Downloads Zoom "
        "Refresh Stop Send Reply Forward Archive Mute Options More Less All None Select Select all Properties Network Bluetooth Display "
        "Sound Battery Storage Privacy Update Account Language Time Keyboard Mouse Touchpad").split()
NAMES = ("Priya Rahul Ananya Sandeep Meera Arjun Kavya Rohan Sneha Vikram Asha Imran Fatima John Mary David Sarah Wei Elena Omar Lucy Tom "
         "Nisha Dev Ravi Kiran Maria Ahmed Grace Noah").split()
GOODS = ("Milk Bread Rice Sugar Tea Coffee Eggs Butter Cheese Apples Bananas Onions Tomatoes Potatoes Soap Shampoo Toothpaste Notebook Pen "
         "Pencil Batteries Lamp Charger Oil Salt Flour Biscuits Juice Water Honey").split()
VARS = "total price count name items value result index user path data size width text line key start end rate limit".split()


class Words:
    """Pieces of text, as they turn up on screens and paper."""

    def __init__(self, rng: random.Random, prose: list[str]):
        self.r, self.prose = rng, prose

    def sentence(self) -> str:
        return self.r.choice(self.prose)

    def few(self, lo: int = 2, hi: int = 7) -> str:
        words = self.sentence().split()
        n = self.r.randint(lo, hi)
        i = self.r.randrange(max(1, len(words) - n + 1))
        return " ".join(words[i:i + n])

    def word(self) -> str:
        return re.sub(r"\W", "", self.r.choice(self.sentence().split())).lower() or "note"

    def number(self) -> str:
        r = self.r
        return r.choice([lambda: str(r.randint(0, 9)), lambda: str(r.randint(10, 9999)), lambda: f"{r.randint(1000, 9999999):,}",
                         lambda: f"{r.uniform(0, 1000):.{r.randint(1, 3)}f}", lambda: f"{r.randint(1, 100)}%", lambda: f"-{r.uniform(0, 50):.1f}",
                         lambda: f"{r.randint(1, 45)}°C", lambda: f"{r.randint(2, 99)} × {r.randint(2, 99)}"])()

    def money(self) -> str:
        n = self.r.choice([self.r.uniform(1, 100), self.r.uniform(100, 99999)])
        return self.r.choice(["₹", "₹ ", "₹", "$", "€", "£", "Rs. "]) + self.r.choice([f"{n:,.2f}", f"{n:,.0f}"])

    def when(self) -> str:
        r = self.r
        d, m, y, month = r.randint(1, 28), r.randint(1, 12), r.randint(1990, 2030), r.choice("Jan Feb March April May June July Aug Sept Oct Nov Dec".split())
        return r.choice([f"{d:02d}/{m:02d}/{y}", f"{y}-{m:02d}-{d:02d}", f"{d} {month} {y}", f"{month} {d}, {y}", f"{r.randint(0, 23):02d}:{r.randint(0, 59):02d}",
                         f"{r.randint(1, 12)}:{r.randint(0, 59):02d} {r.choice(['am', 'pm', 'AM', 'PM'])}"])

    def file(self) -> str:
        return self.word() + self.r.choice(["", "_", "-", " "]) + self.r.choice(["", self.word(), str(self.r.randint(1, 2030))]) + self.r.choice(
            [".txt", ".py", ".pdf", ".docx", ".jpg", ".png", ".xlsx", ".md", ".json", ".zip"])

    def address(self) -> str:
        r, w = self.r, self.word
        return r.choice([lambda: f"{r.choice(NAMES).lower()}{r.choice(['', '.', '_'])}{w()}{r.choice(['', str(r.randint(1, 99))])}@example.{r.choice(['com', 'org', 'in'])}",
                         lambda: f"https://www.{w()}.example.com/{w()}/{w()}?id={r.randint(1, 9999)}", lambda: f"C:\\Users\\{r.choice(NAMES)}\\{w()}\\{self.file()}",
                         lambda: f"+91 {r.randint(60000, 99999)} {r.randint(10000, 99999)}"])()

    def code(self) -> str:
        r, v, n = self.r, lambda: r.choice(VARS), self.number
        return r.choice([lambda: f"def {v()}_{v()}({v()}, {v()}={r.randint(0, 99)}):", lambda: f"{v()} = {v()}[{r.randint(0, 9)}] + {r.uniform(0, 10):.2f}",
                         lambda: f"for {v()} in range({r.randint(2, 100)}):", lambda: f"if {v()} >= {r.randint(0, 999)} and not {v()}:", lambda: f"return {{\"{v()}\": {v()}, '{v()}': None}}",
                         lambda: f"# {self.few(3, 8)}", lambda: f"print(f\"{v()}: {{{v()}}}\")", lambda: f"import {v()}", lambda: f"{v()}.{v()}({v()} * {r.randint(2, 9)} - {v()})",
                         lambda: f"while {v()} != {v()}: {v()} += 1", lambda: f"const {v()} = ({v()}) => {v()}?.{v()} || [];", lambda: f"<div class=\"{v()}-{v()}\">{self.few(1, 3)}</div>",
                         lambda: f"SELECT {v()}, {v()} FROM {v()} WHERE {v()} < {r.randint(1, 99)};", lambda: f"{v()} = [x ** 2 for x in {v()} if x % {r.randint(2, 9)} == 0]"])()

    def menu(self) -> str:
        return self.r.choice(MENU) + self.r.choice(["", "", "", "…", "   Ctrl+" + self.r.choice("ABCDFNOPSVXZ")])

    def anything(self) -> str:
        r = self.r
        text = r.choices([self.sentence, self.few, self.number, self.money, self.when, self.file, self.address, self.code, self.menu,
                          lambda: f"{r.choice(GOODS)} {r.randint(1, 9)} {r.choice(['kg', 'l', 'g', 'pcs', 'x'])}", lambda: self.few(1, 4).upper(),
                          lambda: "• " + self.few(), lambda: f"“{self.few()}”", self.jumble],
                         [30, 18, 4, 5, 4, 5, 5, 8, 4, 3, 3, 3, 2, 6])[0]()
        return text if usable(text) and text.strip() else self.few()

    def jumble(self) -> str:
        """Letters and signs in no order, so it learns shapes and not only words."""
        return "".join(self.r.choice(CHARS) for _ in range(self.r.randint(3, 16))).strip() or "x"


# ---------------------------------------------------------------------------- drawing
@dataclass
class Piece:
    text: str
    row: int                        # pieces side by side share a row
    x: float
    y: float
    w: float
    h: float


@dataclass
class Drawn:
    picture: np.ndarray
    pieces: list[Piece]
    about: dict = field(default_factory=dict)


def font(name: str, size: int, bold: bool = False, italic: bool = False) -> QFont:
    f = QFont(name)
    f.setPixelSize(size)
    f.setBold(bold)
    f.setItalic(italic)
    return f


def colours(r: random.Random, dark: bool) -> tuple[QColor, QColor]:
    """(background, text), always easy to tell apart."""
    def light(lo, hi):
        base = r.randint(lo, hi)
        return QColor(*(max(0, min(255, base + r.randint(-14, 14))) for _ in range(3)))
    back, text = (light(8, 50), light(185, 250)) if dark else (light(228, 252), light(0, 85))
    if r.random() < 0.15:                                # coloured text or a coloured ground
        hue = r.randint(0, 359)
        text = QColor.fromHsl(hue, 170, 190 if dark else 70)
    return back, text


def wrap(text: str, fm: QFontMetricsF, width: float) -> list[str]:
    lines, now = [], ""
    for word in text.split(" "):
        if now and fm.horizontalAdvance(f"{now} {word}") > width:
            lines.append(now)
            now = word
        else:
            now = f"{now} {word}" if now else word
    return lines + [now]


KINDS = ["article", "list", "table", "code", "form", "chat"]


def page(r: random.Random, words: Words, kind: str, name: str, size: int, dark: bool, width: int = 1920, height: int = 1080) -> Drawn:
    """One screen or sheet of text."""
    back, ink = colours(r, dark)
    image = QImage(width, height, QImage.Format_RGB32)
    image.fill(back)
    p, pieces, row = QPainter(image), [], 0
    p.setPen(ink)
    body, head = font(name, size), font(name, int(size * r.uniform(1.3, 1.8)), bold=r.random() < 0.6)
    left, y = r.randint(20, width // 6), float(r.randint(15, 50))
    gap = size * r.uniform(1.25, 2.1)

    def put(text: str, x: float, f: QFont) -> bool:
        fm = QFontMetricsF(f)
        text = text.strip()
        w = fm.horizontalAdvance(text)
        if not text or x + w > width - 12 or y + fm.height() > height - 8:
            return False
        p.setFont(f)
        p.drawText(QRectF(x, y, w + 20, fm.height()), 0, text)
        pieces.append(Piece(text, row, round(x, 1), round(y, 1), round(w, 1), round(fm.height(), 1)))
        return True

    if kind != "code" and r.random() < 0.8:
        put(words.few(1, 5), left, head)
        y, row = y + QFontMetricsF(head).height() * 1.3, row + 1
    fm = QFontMetricsF(body)
    room = r.uniform(0.45, 0.95) * (width - left - 20)
    while y + fm.height() < height - 8:
        if kind == "article":
            text = " ".join(words.sentence() for _ in range(r.randint(1, 4)))
            for line in wrap(text, fm, room):
                put(line, left, body)
                y, row = y + gap, row + 1
            y += gap * 0.6
            continue
        if kind == "list":
            put(r.choice(["", "", "• ", "- ", f"{row}. "]) + r.choice([words.menu, words.file, words.few, words.address])(), left, body)
        elif kind == "table":
            columns = [r.choice([f"{r.choice(GOODS)} {r.randint(1, 9)} {r.choice(['kg', 'l', 'pcs'])}", words.few(1, 3), r.choice(NAMES)]), words.money(), words.when(), words.number()]
            for i, text in enumerate(columns[:4 if width > 1200 else 2]):
                step = room / (4 if width > 1200 else 2)
                if fm.horizontalAdvance(text) < step - size:
                    put(text, left + i * step, body)
        elif kind == "code":
            put(words.code(), left + r.randint(0, 3) * fm.horizontalAdvance("    "), body)
        elif kind == "form":
            label = r.choice([words.few(1, 2) + ":", r.choice(NAMES), "Name:", "Email:", "Phone:", "Date:", "Amount:"])
            put(label, left, body)
            put(r.choice([words.address, words.when, words.money, words.number, lambda: words.few(1, 4)])(), left + room * 0.4, body)
        else:                                            # chat: short messages, left and right
            text = words.few(2, 9)
            put(text, left if r.random() < 0.5 else max(left, width - 40 - fm.horizontalAdvance(text)), body)
        y, row = y + gap, row + 1
    p.end()
    clean = [a for a in pieces if usable(a.text)]
    assert len(clean) == len(pieces)
    return Drawn(from_qimage(image), pieces, {"kind": kind, "font": name, "size": size, "dark": dark})


def like_a_photo(r: random.Random, drawn: Drawn) -> tuple[np.ndarray, np.ndarray]:
    """The same page as if photographed: tilted, unevenly lit, blurred, noisy, squeezed as a JPG.
    -> (picture, the 3x3 matrix that takes a place on the page to its place in the photo)."""
    a = drawn.picture
    h, w = a.shape[:2]
    pad = int(0.06 * w)
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    middle, angle = np.float32([w / 2, h / 2]), np.deg2rad(r.uniform(-6, 6))
    turn = np.float32([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    there = (corners - middle) @ turn.T + middle + np.float32([[r.uniform(-0.03, 0.03) * w, r.uniform(-0.03, 0.03) * h] for _ in range(4)]) + pad
    there -= there.min(0) - pad / 2
    size = np.ceil(there.max(0) + pad / 2).astype(int)
    matrix = cv2.getPerspectiveTransform(corners, there.astype(np.float32))
    desk = [r.randint(40, 200) for _ in range(3)]
    b = cv2.warpPerspective(a, matrix, (int(size[0]), int(size[1])), flags=cv2.INTER_AREA, borderValue=desk).astype(np.float32)
    yy, xx = np.mgrid[0:b.shape[0], 0:b.shape[1]].astype(np.float32)
    way = r.uniform(0, 2 * np.pi)
    slope = (np.cos(way) * (xx / b.shape[1] - 0.5) + np.sin(way) * (yy / b.shape[0] - 0.5))
    b *= (r.uniform(0.65, 1.0) + slope * r.uniform(0, 0.5))[:, :, None]
    b = cv2.GaussianBlur(b, (0, 0), r.uniform(0.4, 1.3))
    b += np.random.default_rng(r.getrandbits(32)).normal(0, r.uniform(2, 10), b.shape).astype(np.float32)
    b = np.clip(b, 0, 255).astype(np.uint8)
    _, jpg = cv2.imencode(".jpg", b[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, r.randint(50, 92)])
    return cv2.imdecode(jpg, cv2.IMREAD_COLOR)[:, :, ::-1].copy(), matrix


# ---------------------------------------------------------------------------- practice lines
WIDEST = 720                        # pixels along a cut-out line; longer practice lines lose words


def practice_line(r: random.Random, words: Words, fonts: list[str] = PRACTICE_FONTS, photo: bool | None = None) -> tuple[np.ndarray, str]:
    """One line as the line finder would cut it out of a screen or a photo (45% unless photo says which), and what it says."""
    from .lines import HEIGHT, Found, cut
    name = r.choice(COMMON_FONTS) if r.random() < 0.3 else r.choice(fonts)
    if photo is None:
        photo = r.random() < 0.45
    size = r.randint(18, 46) if photo else r.randint(11, 40)
    f = font(name, size, r.random() < 0.15, r.random() < 0.07)
    fm = QFontMetricsF(f)
    text = " ".join(words.anything().split())
    while True:
        ink = fm.tightBoundingRect(text)
        if ink.width() / max(ink.height(), 0.5 * fm.height()) * HEIGHT * 0.8 <= WIDEST:
            break
        text = text.rsplit(" ", 1)[0] if " " in text else text[: len(text) // 2]
    if ink.width() < 1 or ink.height() < 1:
        return practice_line(r, words, fonts, photo)
    back, pen = colours(r, r.random() < (0.15 if photo else 0.45))
    edge = size
    w, h = int(ink.width() + 2 * edge + 20), int(fm.height() + 2 * edge)
    image = QImage(w, h, QImage.Format_RGB32)
    image.fill(back)
    p = QPainter(image)
    p.setFont(f)
    p.setPen(pen)
    x, y = edge - ink.x() + r.random(), edge + fm.ascent() + r.random()
    p.drawText(QPointF(x, y), text)
    gap = size * r.uniform(1.2, 2.2)
    for up in (-1, 1):                                   # the lines above and below peep in
        if r.random() < 0.6:
            p.drawText(QPointF(x + r.uniform(-0.8 * edge, 2 * edge), y + up * gap), words.few(2, 9))
    p.end()
    grey = cv2.cvtColor(from_qimage(image), cv2.COLOR_RGB2GRAY)
    cx, cy, angle = x + ink.x() + ink.width() / 2, y + ink.y() + ink.height() / 2, 0.0
    if photo:
        angle = r.uniform(-7, 7)
        zoom = r.uniform(0.65, 1.15) if size > 24 else r.uniform(0.95, 1.2)
        m = cv2.getRotationMatrix2D((w / 2, h / 2), -angle, zoom)
        m[0, 1] += r.uniform(-0.08, 0.08)                # leaning, as when seen from the side
        tall = int(h * zoom + w * abs(np.sin(np.radians(angle))) * zoom) + 4
        m[1, 2] += (tall - h) / 2
        grey = cv2.warpAffine(grey, m, (int(w * max(zoom, 1)) + 8, tall), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)
        cx, cy = m @ [cx, cy, 1]
        ink = QRectF(0, 0, ink.width() * zoom, ink.height() * zoom)
        a = grey.astype(np.float32) * r.uniform(0.55, 1.0)
        a *= np.linspace(1, r.uniform(0.75, 1.0), a.shape[1], dtype=np.float32)[:: r.choice([1, -1])]
        a = cv2.GaussianBlur(a, (0, 0), r.uniform(0.35, 1.5))
        a += np.random.default_rng(r.getrandbits(32)).normal(0, r.uniform(1, 12), a.shape).astype(np.float32)
        grey = np.clip(a, 0, 255).astype(np.uint8)
        if r.random() < 0.7:
            grey = cv2.imdecode(cv2.imencode(".jpg", grey, [cv2.IMWRITE_JPEG_QUALITY, r.randint(40, 95)])[1], cv2.IMREAD_GRAYSCALE)
        angle += r.gauss(0, 0.5)
    tall = ink.height()
    if r.random() < 0.5:                                 # the finder evens out heights over a page
        tall = max(tall, r.uniform(0.6, 1.0) * fm.height() * ink.height() / max(fm.tightBoundingRect(text).height(), 1))
    tall *= r.uniform(0.94, 1.12)
    line = cut(grey, Found(cx + r.gauss(0, 0.03) * tall, cy + r.gauss(0, 0.03) * tall, ink.width() * r.uniform(0.995, 1.01) + r.uniform(0, 0.1) * tall, tall, angle))
    return line, text
