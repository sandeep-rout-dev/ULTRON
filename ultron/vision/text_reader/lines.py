"""Finding the lines of text in a picture: our own code, no trained model.

Letters leave sharp edges, whatever their colour. The edges are grouped into marks (about a letter each), marks standing
side by side are chained into lines, and each line is cut out, straightened and brought to the same height."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

HEIGHT = 32                          # what the network reads
TALLEST, SHORTEST = 130, 5           # marks outside this many pixels are not letters


@dataclass
class Found:
    """A line of text: the middle of its box, its size along and across the writing, and its slope in degrees."""
    cx: float
    cy: float
    w: float
    h: float
    angle: float


def marks(grey: np.ndarray) -> np.ndarray:
    """(x0, y0, x1, y1) of every mark that could be a letter."""
    soft = cv2.GaussianBlur(grey, (3, 3), 0)
    edge = cv2.morphologyEx(soft, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    noise = float(np.median(edge))
    strong = cv2.blur(cv2.dilate(edge, np.ones((15, 15), np.uint8)), (25, 25))          # how sharp edges are around here
    ink = ((edge > 14 + 2.2 * noise) & (edge > 0.33 * strong)).astype(np.uint8)
    n, label, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    x, y, w, h, area = stats[1:].T
    usual = float(np.median(h[(h >= SHORTEST) & (h <= TALLEST)])) if ((h >= SHORTEST) & (h <= TALLEST)).any() else 0.0
    out = []
    plain = (h >= 0.6 * usual) & (h <= 1.3 * usual) & (area >= 5)          # ordinary words: where the lines run
    for k in np.flatnonzero((h <= TALLEST) & (area >= 5) & (np.maximum(w, h) >= 3)):
        mine = label[y[k]:y[k] + h[k], x[k]:x[k] + w[k]] == k + 1
        parts = [(0, 0, w[k], h[k])]
        if usual and h[k] > 1.6 * usual:                 # small text: a letter can touch one on the next line
            near = plain & (x < x[k] + w[k] + 10 * usual) & (x + w > x[k] - 10 * usual)
            mids = y[near] + h[near] / 2 - y[k]
            parts = _between(mine, np.sort(mids[(mids > 0) & (mids < h[k])]), usual)
        for a, b, c, d in parts:
            if c - a <= 12 * max(d - b, 12) or _writing(mine[b:d, a:c]):
                out.append((x[k] + a, y[k] + b, x[k] + c, y[k] + d))
    return np.array(out, np.float32).reshape(-1, 4)


def _writing(mine: np.ndarray) -> bool:
    """A mark much wider than tall: a long word whose letters touch, not a ruled line or the edge of a box."""
    h, w = mine.shape
    if h < 12:
        return False
    middle = mine[h // 3:h - h // 3].astype(np.int8)
    strokes = (np.diff(middle, axis=1) == 1).sum(axis=1)                    # where ink starts, along each row
    return float(np.median(strokes)) >= 0.25 * w / h


def _between(mine: np.ndarray, mids: np.ndarray, usual: float) -> list[tuple[int, int, int, int]]:
    """A mark as tall as two lines or more, cut halfway between the middles of the lines it reaches into."""
    groups = np.split(mids, np.flatnonzero(np.diff(mids) > 0.6 * usual) + 1) if len(mids) else []
    if len(groups) < 2:
        return _apart(mine, usual)                       # no ordinary words beside it: look at the mark alone
    centres = [float(np.median(g)) for g in groups]
    cuts = [0] + [int(round((a + b) / 2)) for a, b in zip(centres, centres[1:])] + [mine.shape[0]]
    out = []
    for top, bottom in zip(cuts, cuts[1:]):
        ys, xs = np.nonzero(mine[top:bottom])
        if len(ys):
            out.append((int(xs.min()), top + int(ys.min()), int(xs.max()) + 1, top + int(ys.max()) + 1))
    return out


def _apart(mine: np.ndarray, usual: float) -> list[tuple[int, int, int, int]]:
    """A mark as tall as two lines or more, cut at the emptiest row between them: (x0, y0, x1, y1) of each part."""
    h = mine.shape[0]
    rows = mine.sum(axis=1)
    lo, hi = int(0.3 * h), int(0.7 * h) + 1
    m = lo + int(np.argmin(rows[lo:hi]))
    if rows[m] > 0.5 * float(np.median(rows[rows > 0])) or m < 0.6 * usual or h - m - 1 < 0.6 * usual:
        return [(0, 0, mine.shape[1], h)]                # one tall line of writing, a heading say: leave it whole
    out = []
    for part, top in ((mine[:m], 0), (mine[m + 1:], m + 1)):
        ys, xs = np.nonzero(part)
        if not len(ys):
            continue
        part = part[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        inner = _apart(part, usual) if part.shape[0] > 1.6 * usual else [(0, 0, part.shape[1], part.shape[0])]
        out += [(a + xs.min(), b + top + ys.min(), c + xs.min(), d + top + ys.min()) for a, b, c, d in inner]
    return out


def chain(boxes: np.ndarray) -> list[np.ndarray]:
    """Marks side by side on one line of writing -> the numbers of the marks in each line."""
    if not len(boxes):
        return []
    x0, y0, x1, y1 = boxes.T
    h, cy = y1 - y0, (y0 + y1) / 2
    size = h.copy()                                      # a dot or dash is as tall as the letters beside it
    order = np.argsort(x0)
    for i in order:
        near = (np.abs(x0 - x0[i]) < 60) & (np.abs(cy - cy[i]) < 0.8 * np.maximum(h, h[i])) & (h < 2.5 * max(h[i], 12))
        size[i] = max(h[i], np.percentile(h[near], 75)) if near.any() else h[i]
    boss = np.arange(len(boxes))

    def top(i):
        while boss[i] != i:
            boss[i] = boss[boss[i]]
            i = boss[i]
        return i
    xs = x0[order]
    for i in order:
        reach = 1.15 * size[i]
        a, b = np.searchsorted(xs, x0[i]), np.searchsorted(xs, x1[i] + reach, "right")
        next_to = order[a:b]
        big = np.maximum(size[next_to], size[i])
        over = np.minimum(y1[next_to], y1[i]) - np.maximum(y0[next_to], y0[i])
        level = (np.abs(cy[next_to] - cy[i]) < 0.55 * big) & ((over > 0.25 * np.minimum(h[next_to], h[i])) | (np.minimum(h[next_to], h[i]) < 0.45 * big))
        alike = (size[next_to] < 2.2 * size[i]) & (size[i] < 2.2 * size[next_to])
        for j in next_to[level & alike]:
            ri, rj = top(i), top(j)
            if ri != rj:
                boss[rj] = ri
    roots = np.array([top(i) for i in range(len(boxes))])
    return [np.flatnonzero(roots == r) for r in np.unique(roots)]


def join(boxes: np.ndarray, groups: list[np.ndarray]) -> list[np.ndarray]:
    """Pieces of one line that came apart (a lone underscore, a far full stop) are put together again."""
    groups = [g[np.argsort(boxes[g, 0])] for g in groups]
    while True:
        ends = np.array([[boxes[g[0], 0], boxes[g, 2].max(), np.median((boxes[g[:4], 1] + boxes[g[:4], 3]) / 2), np.median((boxes[g[-4:], 1] + boxes[g[-4:], 3]) / 2),
                          (boxes[g, 3] - boxes[g, 1]).max()] for g in groups])
        best = None
        for i, (_, right, _, cy, tall) in enumerate(ends):
            gap = ends[:, 0] - right
            big = np.maximum(ends[:, 4], tall)
            fits = (gap > -0.6 * big) & (gap < 1.0 * big) & (np.abs(ends[:, 2] - cy) < 0.5 * big) & (np.minimum(ends[:, 4], tall) > 0.04 * big)
            fits &= (np.minimum(ends[:, 4], tall) > 0.45 * big) | (np.minimum([len(g) for g in groups], len(groups[i])) <= 4)
            fits[i] = False
            if fits.any():
                best = i, int(np.flatnonzero(fits)[np.argmin(np.abs(gap[fits]))])
                break
        if best is None:
            return groups
        i, j = best
        both = np.concatenate([groups[i], groups[j]])
        groups = [g for k, g in enumerate(groups) if k not in best] + [both[np.argsort(boxes[both, 0])]]


def slope_of(b: np.ndarray, tall: float, long: float) -> tuple[float, bool]:
    """How much a line climbs, from the feet of its letters, and whether it is long enough to be sure."""
    if len(b) < 5 or long < 4 * tall:
        return 0.0, False
    big = (b[:, 3] - b[:, 1]) > 0.5 * np.median(b[:, 3] - b[:, 1])
    px, py, slope = (b[big, 0] + b[big, 2]) / 2, b[big, 3], 0.0
    for _ in range(3):
        if len(px) < 3 or np.ptp(px) < 1:
            return 0.0, False
        slope, base = np.polyfit(px, py, 1)
        off = np.abs(py - slope * px - base)
        keep = off <= np.percentile(off, 80) + 0.5        # leave out the letters that hang lower
        px, py = px[keep], py[keep]
    return float(np.clip(slope, -0.35, 0.35)), len(px) >= 10 and long > 10 * tall


def find_lines(picture: np.ndarray) -> list[Found]:
    grey = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY)
    boxes = marks(grey)
    lines = []                                            # (marks, slope, trusted)
    for group in join(boxes, chain(boxes)):
        b = boxes[group]
        tall, long = float((b[:, 3] - b[:, 1]).max()), float(b[:, 2].max() - b[:, 0].min())
        if tall >= SHORTEST or long >= 6:
            lines.append((b, *slope_of(b, tall, long)))
    sure = np.array([[(b[:, 1].min() + b[:, 3].max()) / 2, slope] for b, slope, trusted in lines if trusted])
    out = []
    for b, slope, trusted in lines:
        if not trusted:                                   # a short line hangs like the longer ones near it
            if len(sure):
                near = np.argsort(np.abs(sure[:, 0] - (b[:, 1].min() + b[:, 3].max()) / 2))[:5]
                slope = float(np.median(sure[near, 1]))
            elif abs(slope) < 0.04:
                slope = 0.0
        my = (b[:, 1] + b[:, 3]) / 2
        mx = (b[:, 0] + b[:, 2]) / 2
        angle = np.arctan(slope)
        c, s = np.cos(angle), np.sin(angle)
        along = np.concatenate([b[:, 0] * c + my * s, b[:, 2] * c + my * s])
        half = (b[:, 3] - b[:, 1]) / 2
        across = -mx * s + my * c
        lo, hi, left, right = (across - half).min(), (across + half).max(), along.min(), along.max()
        mid_a, mid_b = (left + right) / 2, (lo + hi) / 2
        out.append(Found(mid_a * c - mid_b * s, mid_a * s + mid_b * c, right - left, hi - lo, float(np.degrees(angle))))
    if out:                                               # "am" or "-" alone looks tall when stretched: keep the page's own size
        usual = float(np.median([f.h for f in out]))
        out = [f if f.h >= 0.75 * usual else Found(f.cx, f.cy, f.w, 0.75 * usual if f.h > 0.3 * usual else usual, f.angle) for f in out]
    return out


def cut(grey: np.ndarray, f: Found) -> np.ndarray:
    """The line, straightened, HEIGHT pixels tall: 0 is the background, 1 the strongest ink, whatever the colours."""
    pad = 0.12 * f.h + 1
    scale = HEIGHT / (f.h + 2 * pad)
    width = max(8, int(round((f.w + 2 * pad) * scale)))
    a = np.radians(f.angle)
    c, s = np.cos(a) / scale, np.sin(a) / scale
    back = np.float32([[c, -s, f.cx - c * width / 2 + s * HEIGHT / 2], [s, c, f.cy - s * width / 2 - c * HEIGHT / 2]])
    if scale < 0.6:                                       # shrinking a lot: smooth first
        grey = cv2.GaussianBlur(grey, (0, 0), 0.4 / scale)
    line = cv2.warpAffine(grey, back, (width, HEIGHT), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return even(line)


def even(line: np.ndarray) -> np.ndarray:
    line = line.astype(np.float32)
    ground = float(np.median(line))
    lo, hi = np.percentile(line, [1, 99])
    off = line - ground if hi - ground > ground - lo else ground - line
    return np.clip(off / max(hi - ground, ground - lo, 8.0), -0.3, 1.2)
