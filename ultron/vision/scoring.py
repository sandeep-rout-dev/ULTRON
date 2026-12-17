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
