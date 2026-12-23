"""What each window of the check shows: an editor, a program with a list and a form, a table of files, or plain text, every one
with its own words, font, size and colours. Sizes are in pixels at 96 dpi, fonts in points."""
from __future__ import annotations

import random
import re
from functools import lru_cache

from PySide6.QtGui import QFont, QFontMetricsF

from ..text_reader import CHARS
from ..text_reader import practice as P
from . import texts as T

LIGHT = {"back": "#FFFFFF", "panel": "#F3F3F3", "ink": "#000000", "grey": "#5F5F5F", "field": "#FFFFFF", "line": "#ABABAB"}
DARK = {"back": "#1F1F1F", "panel": "#2B2B2B", "ink": "#FFFFFF", "grey": "#A8A8A8", "field": "#2D2D2D", "line": "#5A5A5A"}


def metrics(name, pt, bold=False):
    f = QFont(name); f.setPixelSize(max(1, round(pt * 96 / 72))); f.setBold(bold)
    return QFontMetricsF(f)


def usable(t):
    return all(c in CHARS for c in t)


@lru_cache(1)
def prose() -> tuple[str, ...]:
    """Sentences from the articles kept out of practice."""
    return tuple(s for s in P.sentences("choose") if usable(s) and not re.search(r"sex|menstr|rape|kill|murder|drug|porn|suicid|nazi|penis|vagin", s, re.I))


class Maker:
    def __init__(self, seed):
        self.r, self.prose, self.pool = random.Random(seed), prose(), {}

    def take(self, name, items):
        """Without repeats until all have been used."""
        left = self.pool.setdefault(name, [])
        if not left:
            left += items; self.r.shuffle(left)
        return left.pop()

    def sentence(self, lo, hi):
        while True:
            s = self.take("prose", self.prose)
            if lo <= len(s) <= hi:
                return s

    def date(self):
        r = self.r
        return f"{r.randint(1, 28):02d}-{r.randint(1, 12):02d}-{r.choice([2025, 2026])} {r.randint(0, 23):02d}:{r.randint(0, 59):02d}"

    # ---- the four layouts
    def notes(self, w):
        """An editor: menu, one big text box, status line."""
        fm = metrics(*w["font"]); lh = fm.height(); room = (w["w"] - 40) / 1.15
        lines, n = [], w.get("rows", 14)
        while len(lines) < n:
            t = self.sentence(40, 130) if self.r.random() < 0.4 else self.take("notes", T.NOTES)
            if fm.horizontalAdvance(t) <= room:
                lines.append(t)
        top = 32
        w["items"] = [{"t": "menu", "words": self.take("menus", T.MENUS)}, {"t": "edit", "x": 8, "y": top, "w": w["w"] - 16, "lines": lines}]
        y = top + n * lh * 1.12 + 22
        for i, t in enumerate(self.take("status", T.STATUS)):
            w["items"].append({"t": "label", "x": 14 + i * (170 if w["w"] >= 760 else (w["w"] - 20) / 4), "y": y, "text": t})
        w["h"] = y + lh + 16

    def program(self, w):
        """Menu, a list on the left, a form on the right, buttons."""
        r, fm = self.r, metrics(*w["font"]); lh = fm.height()
        many, fields = w.get("rows", 13), w.get("fields", 7)
        files = [self.take("files", T.FILES) for _ in range(many)]
        left = max(fm.horizontalAdvance(f) for f in files) * 1.15 + 30
        w["items"] = [{"t": "menu", "words": self.take("menus", T.MENUS)}, {"t": "list", "x": 10, "y": 36, "w": left, "lines": files, "on": r.randrange(many)}]
        x, y, step = left + 34, 40.0, lh * 1.12 + 14
        rows = r.sample(T.FORM, fields)
        side = max(fm.horizontalAdvance(a) for a, _ in rows) * 1.15 + 14
        for a, values in rows:
            w["items"] += [{"t": "label", "x": x, "y": y + 4, "text": a}, {"t": "edit", "x": x + side, "y": y, "w": min(330, w["w"] - x - side - 14), "lines": [self.take(a, values or T.PEOPLE)]}]
            y += step
        for t in r.sample(T.CHECKS, 2):
            w["items"].append({"t": "check", "x": x, "y": y + 2, "text": t, "on": r.random() < 0.5}); y += lh + 9
        y = max(y + 10, 36 + many * lh * 1.12 + 10) if w.get('fields') is None else y + 10
        for i, t in enumerate(self.take("buttons", T.BUTTONS)):
            w["items"].append({"t": "button", "x": x + i * 104, "y": y, "w": 94, "h": lh + 12, "text": t})
        w["h"] = max(y + lh, 36 + many * lh * 1.12) + 30

    def table(self, w):
        """A list of files with date, type and size, as in a file manager."""
        r, fm = self.r, metrics(*w["font"]); lh = fm.height()
        files = [self.take("files", T.FILES) for _ in range(w.get("rows", 12))]
        rows = [("Name", "Date modified", "Type", "Size")] + [(f, self.date(), T.KINDS_OF_FILE[f.rsplit(".", 1)[1]], f"{r.randint(1, 99_999):,} KB") for f in files]
        xs = [14.0]
        for c in range(3):
            xs.append(xs[-1] + max(fm.horizontalAdvance(a[c]) for a in rows) * 1.15 + 26)
        w["items"], y = [{"t": "label", "x": 14, "y": 10, "text": self.take("paths", ["This PC > Local Disk (D:) > Work > Clients > 2027", "C:\\Users\\Public\\Documents\\Exports", "This PC > Downloads", "D:\\Archive\\2026\\Q4"])}], 14 + lh * 1.8
        for i, row in enumerate(rows):
            w["items"] += [{"t": "label", "x": x, "y": y, "text": t, "grey": i == 0} for x, t in zip(xs, row)]
            y += lh * 1.12 + 6
        w["items"].append({"t": "label", "x": 14, "y": y + 8, "text": f"{r.randint(12, 90)} items    1 item selected  {r.uniform(1, 9):.2f} MB"})
        w["w"], w["h"] = max(w["w"], xs[-1] + 130), y + lh + 24

    def text(self, w):
        """A heading and lines of text set tight, as in one label or a message."""
        fm = metrics(*w["font"]); room = (w["w"] - 60) / 1.15
        lines = []
        while len(lines) < w.get("rows", 13):
            if self.r.random() < 0.5:
                now = ""
                for word in self.sentence(100, 220).split():
                    if now and fm.horizontalAdvance(f"{now} {word}") > room:
                        lines.append(now); now = word
                    else:
                        now = f"{now} {word}".strip()
                lines.append(now)
            else:
                t = self.take("notes", T.NOTES)
                if fm.horizontalAdvance(t) <= room:
                    lines.append(t)
        big = w["font"][1] * 1.6
        w["items"] = [{"t": "label", "x": 20, "y": 14, "text": self.take("head", T.HEADINGS), "size": big, "bold": True},
                      {"t": "para", "x": 20, "y": 22 + metrics(w["font"][0], big, True).height(), "lines": lines[:w.get("rows", 13) + 1]}]
        w["h"] = 40 + metrics(w["font"][0], big, True).height() + len(lines[:w.get("rows", 13) + 1]) * fm.height() * 1.15


KNOWN = ["Segoe UI", "Arial", "Calibri", "Tahoma", "Microsoft Sans Serif", "Consolas", "Times New Roman", "Courier New"]      # fonts the reader practises on


def fair(kind, n=24, seed=41):
    """Many small windows, every one with its own text, font, size and colours: half in fonts the reader practises on, half in others.
    Sizes in points. Every layout comes as often dark as light (n: a multiple of 8), and as often in a practised font as in another (16)."""
    r = random.Random(f"{seed} {kind}")
    sizes = [8, 8.25, 8.5, 9, 9, 9.75, 10, 10, 11, 12]
    m, out, bag = Maker(f"{seed} {kind}"), [], {"known": [], "new": [], "size": [], "layout": []}

    def next_of(name, items):
        if not bag[name]:
            bag[name] = r.sample(items, len(items))
        return bag[name].pop()
    turn = r.sample([0, 0, 0, 0, 1, 1, 1, 1], 8)
    for i in range(n):
        (layout, dark), practised = next_of("layout", [(a, b) for a in ("notes", "program", "table", "text") for b in (False, True)]), (i // 8 + turn[i % 8]) % 2 == 0
        w = {"name": f"F{i:02d}", "font": [next_of("known", KNOWN) if practised else next_of("new", P.TEST_FONTS), next_of("size", sizes)], "layout": layout, "w": r.choice([560, 640, 720]),
             "rows": {"notes": 6, "program": 6, "table": 5, "text": 5}[layout], "title": f"{m.take('head', T.HEADINGS)} - {m.take('files', T.FILES)}", "dark": dark}
        if layout == "program":
            w["fields"], w["w"] = 3, 720
        getattr(m, layout)(w)
        w["colours"] = DARK if w["dark"] else LIGHT
        out.append(w)
    return out
