"""How well a picture was read: changes needed to turn what was read into what is written, per written character.

Each piece is compared where it stands, so reading columns in another order costs nothing."""
from __future__ import annotations

import numpy as np

SAME = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "…": "..."})


def plain(text: str) -> str:
    """Curly or straight quotes, long or short dashes and the width of spaces don't count."""
    return " ".join(text.translate(SAME).split())


def changes(read: str, written: str) -> int:
    """The fewest single-character changes between the two (Levenshtein)."""
    if not read or not written:
        return len(read) + len(written)
    b = np.frombuffer(written.encode("utf-32-le"), np.uint32)
    steps = np.arange(len(b) + 1)
    row = steps.copy()
    for i, c in enumerate(read, 1):
        new = np.minimum(row[1:] + 1, row[:-1] + (b != ord(c)))
        new = np.concatenate(([i], new))
        row = np.minimum.accumulate(new - steps) + steps
    return int(row[-1])


def score(read, pieces: list[dict], matrix=None) -> tuple[int, int]:
    """-> (changes needed, characters written). `read` is a reader's lines; `matrix` takes the page to the photo."""
    rows: dict[int, dict] = {}
    for p in pieces:
        row = rows.setdefault(p["row"], {"y": p["y"] + p["h"] / 2, "h": p["h"], "parts": [], "read": []})
        row["parts"].append((p["x"], p["text"]))
    back = np.linalg.inv(np.array(matrix)) if matrix is not None else np.eye(3)
    wrong = 0
    for line in read:
        x, y, z = back @ [line.x + line.w / 2, line.y + line.h / 2, 1.0]
        x, y = x / z, y / z
        near = min(rows.values(), key=lambda a: abs(a["y"] - y), default=None)
        if near is None or abs(near["y"] - y) > 0.8 * near["h"]:
            wrong += len(plain(line.text))                     # read where nothing is written
        else:
            near["read"].append((x, line.text))
    written = 0
    for row in rows.values():
        should = plain(" ".join(t for _, t in sorted(row["parts"])))
        wrong += changes(plain(" ".join(t for _, t in sorted(row["read"]))), should)
        written += len(should)
    return wrong, written


def by_place(read: list, written: list, no_text: list[tuple] = ()) -> tuple[int, int]:
    """-> (changes needed, characters written), for a window with several columns. Both are lists of Line in picture pixels.

    Every read line is held against the written pieces it stands on; lines and pieces that touch are compared together, as one
    text in reading order. So it costs nothing to read columns in another order, to join a label with its value or to split a
    line at a wide gap; a missed piece costs its characters, a line read where nothing is written costs its own.
    no_text: places (x0, y0, x1, y1) that hold signs only, such as the buttons of a title bar; what is read there doesn't count."""
    from .screen_analysis import page_text
    read = [a for a in read if not any(x0 <= a.x + a.w / 2 <= x1 and y0 <= a.y + a.h / 2 <= y1 for x0, y0, x1, y1 in no_text)]
    boss = list(range(len(written) + len(read)))

    def top(i):
        while boss[i] != i:
            i = boss[i]
        return i
    for i, a in enumerate(written):
        for j, b in enumerate(read, len(written)):
            across, along = min(a.y + a.h, b.y + b.h) - max(a.y, b.y), min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
            if across > 0.5 * min(a.h, b.h) and along > 0.3 * min(a.w, b.w):
                boss[top(j)] = top(i)
    groups: dict[int, tuple[list, list]] = {}
    for i, a in enumerate([*written, *read]):
        groups.setdefault(top(i), ([], []))[i >= len(written)].append(a)

    def text(lines):
        return plain(" ".join(page_text(lines).split())) if lines else ""
    return sum(changes(text(r), text(w)) for w, r in groups.values()), sum(len(plain(a.text)) for a in written)
