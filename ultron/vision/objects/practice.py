"""Practice photos for naming objects: read once into memory, and changed a little every time they are used."""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import cv2
import numpy as np

from . import THINGS

NEAR = 24                                                 # of 256 signs; two photos this alike are copies of each other
BITS = np.array([bin(i).count("1") for i in range(256)])


def read(path: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def signs(picture: np.ndarray) -> np.ndarray:
    """256 signs that stay nearly the same when a photo is resized or saved again."""
    g = cv2.resize(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), (17, 16), interpolation=cv2.INTER_AREA).astype(int)
    return np.packbits((g[:, 1:] > g[:, :-1]).ravel())


def copies(some: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Which of `some` are near copies of any of `others`."""
    return np.array([BITS[others ^ s].sum(1).min() <= NEAR for s in some])


def load(home: Path, split: str) -> tuple[list[np.ndarray], np.ndarray]:
    rows = json.loads((home / "chosen.json").read_text(encoding="utf-8"))[split]
    pictures = [read(home / "pictures" / split / f"{r['id']}.jpg") for r in rows]
    return pictures, np.array([THINGS.index(r["thing"]) for r in rows])


def practice(home: Path) -> tuple[list[np.ndarray], np.ndarray, int]:
    """The practice photos without near copies of a test or choosing photo -> (photos, things, how many were left out)."""
    pictures, things = load(home, "train")
    kept_back = np.stack([signs(p) for split in ("test", "validation") for p in load(home, split)[0]])
    bad = copies(np.stack([signs(p) for p in pictures]), kept_back)
    return [p for p, b in zip(pictures, bad) if not b], things[~bad], int(bad.sum())


def changed(picture: np.ndarray, size: int, r: random.Random) -> np.ndarray:
    """A random piece of the photo at `size` x `size`: mirrored half the time, tilted a little, its light and colours shifted."""
    h, w = picture.shape[:2]
    for _ in range(10):
        area, shape = h * w * r.uniform(0.25, 1.0), math.exp(r.uniform(math.log(3 / 4), math.log(4 / 3)))
        cw, ch = math.sqrt(area * shape), math.sqrt(area / shape)
        if cw <= w and ch <= h:
            break
    else:
        cw = ch = min(h, w)
    x, y = r.uniform(0, w - cw) + cw / 2, r.uniform(0, h - ch) + ch / 2
    a, flip = math.radians(r.uniform(-10, 10)), -1 if r.random() < 0.5 else 1
    sx, sy = cw / size, ch / size
    m = np.array([[flip * sx * math.cos(a), -sy * math.sin(a), 0], [flip * sx * math.sin(a), sy * math.cos(a), 0]])
    m[:, 2] = (x, y) - m[:, :2] @ (size / 2, size / 2)
    if max(sx, sy) > 1.5:                                 # shrinking a lot: soften first, or fine patterns turn to noise
        picture = cv2.GaussianBlur(picture, (0, 0), 0.4 * max(sx, sy))
    out = cv2.warpAffine(picture, m, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)
    x = out.astype(np.float32)
    if r.random() < 0.8:
        grey = x @ np.array([0.114, 0.587, 0.299], np.float32)
        x = grey[..., None] + (x - grey[..., None]) * r.uniform(0.5, 1.5)
        x = (x - x.mean()) * r.uniform(0.7, 1.35) + x.mean() * r.uniform(0.7, 1.35)
        x *= np.array([r.uniform(0.92, 1.08) for _ in range(3)], np.float32)
    elif r.random() < 0.25:
        x[:] = (x @ np.array([0.114, 0.587, 0.299], np.float32))[..., None]
    if r.random() < 0.25:                                 # a grey patch: don't lean on one part of the thing
        a, b = r.randint(size // 8, size // 3), r.randint(size // 8, size // 3)
        i, j = r.randint(0, size - a), r.randint(0, size - b)
        x[i:i + a, j:j + b] = 118
    return np.clip(x, 0, 255).astype(np.uint8)
