"""Finding the lines of text in a picture: our own code, no trained model.

Letters leave sharp edges, whatever their colour. The edges are grouped into marks (about a letter each, in small text a
whole word), marks standing side by side are chained into lines, and each line is cut out, straightened and brought to the
same height. Ruled lines, the outlines of boxes and photos have sharp edges too, so they are left out on the way."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

HEIGHT = 32                          # what the network reads
TALLEST, SHORTEST = 130, 5           # marks outside this many pixels are not letters
EDGE = 2                             # a mark reaches this many pixels past the ink of its letters
DARK = 0.35                          # how strong ink is, against the strongest around it
STRAIGHT = 5.0                       # an even edge this many letters long is a ruled line, not writing


@dataclass
class Found:
    """A line of text: the middle of its box, its size along and across the writing, and its slope in degrees."""
    cx: float
    cy: float
    w: float
    h: float
    angle: float


# ---------------------------------------------------------------------------- marks
def _usual(h: np.ndarray) -> float:
    """The height of most marks."""
    h = h[(h >= SHORTEST) & (h <= TALLEST)]
    return float(np.median(h)) if len(h) else 0.0


def marks(grey: np.ndarray) -> np.ndarray:
    """(x0, y0, x1, y1) of every mark that could be a letter or a word."""
    soft = cv2.GaussianBlur(grey, (3, 3), 0)
    edge = cv2.morphologyEx(soft, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    noise = float(np.median(edge))
    strong = cv2.blur(cv2.dilate(edge, np.ones((15, 15), np.uint8)), (25, 25))          # how sharp edges are around here
    ink = ((edge > 14 + 2.2 * noise) & (edge > 0.33 * strong)).astype(np.uint8)
    n, label, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    usual = _usual(stats[1:, 3])
    if usual and noise < 1 and _without_frames(ink, soft, usual):              # a screen: a photo has no even ground
        n, label, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        usual = _usual(stats[1:, 3])
    if not usual:
        return np.empty((0, 4), np.float32)              # nothing has the size of a letter
    x, y, w, h, area = stats[1:].T
    out = []
    for k in np.flatnonzero((area >= 5) & (w >= 3) & ~_rings(grey, label, stats, usual)):          # a stroke has two edges; a thinner mark is a bit of a frame
        a, b, c, d = x[k], y[k], x[k] + w[k], y[k] + h[k]
        if h[k] > 1.6 * usual or w[k] > 12 * max(h[k], 12) or (w[k] > 2 * usual and area[k] < 0.5 * w[k] * h[k]):    # not one word
            out += _letters(grey[b:d, a:c], label[b:d, a:c] == k + 1, a, b, usual - 2 * EDGE)
        else:
            out.append((a, b, c, d))
    out = np.array(out, np.float32).reshape(-1, 4)
    wide, tall, usual = out[:, 2] - out[:, 0] - 2 * EDGE, out[:, 3] - out[:, 1] - 2 * EDGE, usual - 2 * EDGE
    ruled = (tall < 0.3 * usual) & (wide > 2 * usual)              # longer than any dash
    return _between(out[(tall <= TALLEST) & ~ruled], usual)


def _without_frames(ink: np.ndarray, soft: np.ndarray, usual: float) -> bool:
    """Takes ruled lines and the outlines of boxes (buttons, lists, text boxes, bubbles, tables, underlines) out of the ink, so
    that the letters beside them stand alone. -> whether there were any.
    A ruled line is an even edge much longer than a letter. Two of them, one above the other and as long, are the top and the
    bottom of a box; its sides stand at their ends, or a little outside them when the corners are round."""
    s, faint = soft.astype(np.int16), 6
    dy, dx = np.zeros(s.shape, np.int16), np.zeros(s.shape, np.int16)
    dy[1:-1], dx[:, 1:-1] = np.abs(s[2:] - s[:-2]), np.abs(s[:, 2:] - s[:, :-2])
    down = ((dy > faint) & (dx <= faint)).astype(np.uint8)          # changes from row to row but not along the row; the tops of
    along = ((dx > faint) & (dy <= faint)).astype(np.uint8)         # small letters change both ways
    flat = cv2.morphologyEx(down, cv2.MORPH_OPEN, np.ones((1, max(int(STRAIGHT * usual), 24)), np.uint8))
    upright = cv2.morphologyEx(along, cv2.MORPH_OPEN, np.ones((int(2 * STRAIGHT * usual), 1), np.uint8))     # windows, panels, tables
    n, rule, stats, _ = cv2.connectedComponentsWithStats(flat, connectivity=8)
    x, y, w, h, _ = stats[1:].T
    good, sides = np.zeros(n, bool), []                   # sides: (from which x, which way is out, top, bottom)
    good[1:] = w > 2 * STRAIGHT * usual                   # long enough to stand alone: an underline, the edge of a panel
    for i in range(n - 1):
        same = np.flatnonzero((np.abs(x - x[i]) <= 5) & (np.abs(x + w - x[i] - w[i]) <= 5) & (y > y[i] + 0.8 * usual))
        if len(same):
            j = same[np.argmin(y[same])]                  # the nearest one below: this box
            good[[i + 1, j + 1]] = True
            sides += [(x[i], -1, y[i], y[j] + h[j]), (x[i] + w[i], 1, y[i], y[j] + h[j])]
    if not good.any() and not upright.any():
        return False
    ink[cv2.dilate(good[rule].astype(np.uint8), np.ones((3, 11), np.uint8)) > 0] = 0            # with their ends, which look like specks
    ink[cv2.dilate(upright, np.ones((11, 3), np.uint8)) > 0] = 0
    if not sides:
        return True
    side = cv2.morphologyEx(along, cv2.MORPH_OPEN, np.ones((max(int(1.15 * usual), 9), 1), np.uint8))
    stands = []                                           # the column of a straight side
    for at, _, top, bottom in sides:                      # square corners: the side stands right at the end
        a, b = max(at - 4, 0), at + 4
        here = side[top:bottom, a:b]
        stands.append(a + int(here.sum(0).argmax()) if here.any(1).mean() > 0.6 else None)
        if stands[-1] is not None:
            ink[top:bottom, a:b][cv2.dilate(here, np.ones((1, 3), np.uint8)) > 0] = 0
    _, label, st, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    for line, (at, out, top, bottom) in zip(stands, sides):              # round corners: a bow outside the end, from top to bottom, or bits of it
        far = 12 if line is not None else int(min(1.8 * usual, 0.6 * (bottom - top)))
        a, b = (max(at - far, 0), at + 4) if out < 0 else (max(at - 4, 0), at + far)
        for k in np.unique(label[max(top - 2, 0):bottom + 2, a:b]):
            x0, y0, x1, y1 = st[k, 0], st[k, 1], st[k, 0] + st[k, 2], st[k, 1] + st[k, 3]
            if not k or x0 < a - 1 or x1 > b + 1 or y0 < top - 4 or y1 > bottom + 4:
                continue
            if line is not None:                          # what is left of the side crosses its column, or is a speck in the corner; text in a table does not
                bit = x1 - x0 <= 2 or x0 < line < x1 - 1 or y1 <= top + 8 or y0 >= bottom - 8
            else:
                bit = y1 - y0 > 0.7 * (bottom - top) or y0 <= top + 5 or y1 >= bottom - 5
            if bit:
                ink[label == k] = 0
    return True


def _rings(grey: np.ndarray, label: np.ndarray, stats: np.ndarray, usual: float) -> np.ndarray:
    """Which marks are only a circle round some text (a badge, a numbered step, someone's initials)?"""
    x, y, w, h, _ = stats[1:].T
    ring = np.zeros(len(x), bool)
    for k in np.flatnonzero((h - 2 * EDGE > 1.4 * (usual - 2 * EDGE)) & (h <= TALLEST + 2 * EDGE) & (w > 0.7 * h) & (w < 2.5 * h)):
        edge = 0.15 * h[k]
        mine = label[y[k]:y[k] + h[k], x[k]:x[k] + w[k]] == k + 1
        middle = mine[int(0.45 * h[k]):int(0.55 * h[k]) + 1].any(0), mine[:, int(0.45 * w[k]):int(0.55 * w[k]) + 1].any(1)
        if not all(m[:int(0.28 * len(m))].any() and m[int(0.72 * len(m)):].any() and not m[int(0.28 * len(m)):int(0.72 * len(m))].any() for m in middle):
            continue                                      # not an outline: something of it crosses the middle
        inside = np.flatnonzero((x > x[k] + edge) & (y > y[k] + edge) & (x + w < x[k] + w[k] - edge) & (y + h < y[k] + h[k] - edge) & (h > 0.25 * h[k]))
        if len(inside):
            a, b, c, d = x[inside].min(), y[inside].min(), (x + w)[inside].max(), (y + h)[inside].max()
            ring[k] = not (label[b:d, a:c] == k + 1).any() and not all(_blob(grey[y[i]:y[i] + h[i], x[i]:x[i] + w[i]]) for i in inside)
    return ring


def _blob(grey: np.ndarray) -> bool:
    """A filled round thing, such as the hole of a large letter or the dot in a round button: not a letter."""
    off = np.abs(grey.astype(np.float32) - np.median(np.concatenate([grey[0], grey[-1], grey[:, 0], grey[:, -1]])))
    ink = np.argwhere(off > 0.5 * max(off.max(), 8.0))
    if len(ink) < 5:
        return True
    tall, wide = np.ptp(ink, 0) + 1
    if max(wide, tall) > 2.2 * min(wide, tall):           # a stroke: 1, l, -
        return False
    around = cv2.contourArea(cv2.convexHull(ink.astype(np.int32))) + wide + tall          # from the middles of the pixels to their outsides
    return len(ink) > 0.8 * around


def _letters(grey: np.ndarray, mine: np.ndarray, x: int, y: int, usual: float) -> list[tuple[int, int, int, int]]:
    """A mark looked at again by its ink alone, without the soft edges that make small letters touch."""
    mine = cv2.morphologyEx(mine.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))          # the middle of a soft stroke has no edge
    left, top, w, h, area = cv2.connectedComponentsWithStats((even(grey) > DARK) * mine, connectivity=8)[2][1:].T
    ink = (h <= TALLEST) & ((w < 1.5 * h) | (area > 0.15 * w * h))                  # the rest: ruled lines and the edges of boxes
    if not ink.any():
        return []
    left, top, w, h, area = left[ink], top[ink], w[ink], h[ink], area[ink]
    k = int(np.argmax(h))                                 # a small circle that melts together with the text in it
    inside = (left > left[k]) & (top > top[k] + 0.1 * h[k]) & (left + w < left[k] + w[k]) & (top + h < top[k] + 0.9 * h[k]) & (h > 0.25 * h[k])
    if h[k] > 1.4 * usual and 0.7 * h[k] < w[k] < 2.5 * h[k] and inside.any() and inside.sum() == (h > 0.25 * h[k]).sum() - 1 and not all(_blob(grey[top[i] - 1:top[i] + h[i] + 1, left[i] - 1:left[i] + w[i] + 1]) for i in np.flatnonzero(inside)):
        left, top, w, h, area = left[inside], top[inside], w[inside], h[inside], area[inside]
    boxes = np.column_stack([x + left - EDGE, y + top - EDGE, x + left + w + EDGE, y + top + h + EDGE])
    whole = (*boxes[:, :2].min(0), *boxes[:, 2:].max(0))
    high = whole[3] - whole[1] - 2 * EDGE
    if np.median(h) > 0.5 * high:                         # one line of writing: one mark
        return [whole]
    if np.median(h) < 0.4 * usual or area[(h > 0.4 * usual) & (h < 2.8 * usual)].sum() < 0.7 * area.sum():
        return [whole] if high < 1.6 * usual else []      # quotes and dots in one word, or specks and blots: a photo
    return [tuple(b) for b in boxes]


def _between(boxes: np.ndarray, usual: float) -> np.ndarray:
    """Marks still too tall, with words on two lines beside them: letters that really touch, cut halfway between those lines.
    A tall mark without them is large writing and stays."""
    x0, y0, x1, y1 = boxes.T
    h, cy = y1 - y0 - 2 * EDGE, (y0 + y1) / 2
    word, keep, parts = (h > 0.6 * usual) & (h < 1.4 * usual), np.ones(len(boxes), bool), []
    for k in np.flatnonzero(h > 1.6 * usual):
        a, b, c, d = boxes[k]
        beside = np.sort(cy[word & (cy > b) & (cy < d) & (x1 > a - 3 * usual) & (x0 < c + 3 * usual)])
        rows = [np.median(g) for g in np.split(beside, np.flatnonzero(np.diff(beside) > 0.6 * usual) + 1)] if len(beside) else []
        if len(rows) > 1 and np.diff(rows).min() > 1.1 * usual:
            cuts = [b, *((p + q) / 2 for p, q in zip(rows, rows[1:])), d]
            parts += [(a, p, c, q) for p, q in zip(cuts, cuts[1:])]
            keep[k] = False
    return np.concatenate([boxes[keep], np.array(parts, np.float32).reshape(-1, 4)])


# ---------------------------------------------------------------------------- lines
def _upper(h: np.ndarray) -> float:
    """np.percentile(h, 75), but quick for a few numbers."""
    h, at = np.sort(h), 0.75 * (len(h) - 1)
    k = int(at)
    return h[k] + (at - k) * (h[min(k + 1, len(h) - 1)] - h[k])


def chain(boxes: np.ndarray) -> list[np.ndarray]:
    """Marks side by side on one line of writing -> the numbers of the marks in each line."""
    if not len(boxes):
        return []
    x0, y0, x1, y1 = boxes.T
    h, cy = np.maximum(y1 - y0 - 2 * EDGE, 1), (y0 + y1) / 2          # the ink itself: in small text the marks of two lines overlap
    size, mid = np.maximum(h, SHORTEST), cy.copy()       # a dot or dash is as tall as the letters beside it, and on their line
    order = np.argsort(x0)
    xs = x0[order]
    for i in order:
        near = order[np.searchsorted(xs, x0[i] - 60, "right"):np.searchsorted(xs, x0[i] + 60)]
        near = near[(np.abs(cy[near] - cy[i]) < 0.8 * np.maximum(h[near], h[i])) & (h[near] < 2.5 * max(h[i], 12))]
        size[i] = max(size[i], _upper(h[near]))
        letters = near[h[near] >= 0.45 * size[i]]
        if h[i] < 0.45 * size[i] and len(letters):
            mid[i] = cy[letters[np.argmin(np.abs(cy[letters] - cy[i]))]]
    boss = np.arange(len(boxes))

    def top(i):
        while boss[i] != i:
            boss[i] = boss[boss[i]]
            i = boss[i]
        return i
    for i in order:
        reach = 1.15 * (size[i] + 2 * EDGE)
        a, b = np.searchsorted(xs, x0[i]), np.searchsorted(xs, x1[i] + reach, "right")
        next_to = order[a:b]
        big = np.maximum(size[next_to], size[i])
        over = np.minimum(y1[next_to], y1[i]) - np.maximum(y0[next_to], y0[i]) - 2 * EDGE
        level = (np.abs(mid[next_to] - mid[i]) < 0.55 * big) & ((over > 0.25 * np.minimum(h[next_to], h[i])) | (np.minimum(h[next_to], h[i]) < 0.45 * big))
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

    def ends_of(g):                                       # left, right, middle of the first and of the last few marks, tallest mark, how many
        b = boxes[g]
        return b[0, 0], b[:, 2].max(), np.median((b[:4, 1] + b[:4, 3]) / 2), np.median((b[-4:, 1] + b[-4:, 3]) / 2), (b[:, 3] - b[:, 1]).max(), len(g)

    def fits(a, b):                                       # may b go on where a ends? One of the two may be many.
        gap, many, more = b[..., 0] - a[..., 1], a[..., 5], b[..., 5]
        big = np.where(more > many, b[..., 4], np.where(more < many, a[..., 4], np.maximum(a[..., 4], b[..., 4])))      # as tall as the longer piece
        small, tall = np.minimum(a[..., 4], b[..., 4]), np.maximum(a[..., 4], b[..., 4])
        return ((gap > -0.6 * big) & (gap < 1.0 * big) & (np.abs(b[..., 2] - a[..., 3]) < 0.5 * big) & (small > 0.04 * big)
                & ((small > 0.45 * big) | (np.minimum(more, many) <= 4)) & (tall < 2.2 * big))                          # not a photo or an icon beside a line
    ends, i = np.array([ends_of(g) for g in groups], float).reshape(-1, 6), 0
    while i < len(groups):
        ok = fits(ends[i], ends)
        ok[i] = False
        if not ok.any():
            i += 1
            continue
        j = int(np.flatnonzero(ok)[np.argmin(np.abs(ends[ok, 0] - ends[i, 1]))])
        both = np.concatenate([groups[i], groups[j]])
        both = both[np.argsort(boxes[both, 0])]
        groups = [g for k, g in enumerate(groups) if k not in (i, j)] + [both]
        ends = np.vstack([np.delete(ends, (i, j), 0), ends_of(both)])
        i -= j < i
        before = np.flatnonzero(fits(ends[:i], ends[-1]))                # those before had no partner; only the new piece can be one
        i = int(before[0]) if len(before) else i
    return groups


def slope_of(b: np.ndarray, tall: float, long: float) -> tuple[float, bool]:
    """How much a line climbs, from the feet of its letters, and whether it is long enough to be sure."""
    if len(b) < 5 or long < 4 * tall:
        return 0.0, False
    big = (b[:, 3] - b[:, 1]) > 0.5 * np.median(b[:, 3] - b[:, 1])
    px, py, slope = (b[big, 0] + b[big, 2]) / 2, b[big, 3], 0.0
    if max(np.mean(np.abs(py - foot) <= 1) for foot in np.unique(py)) >= 0.5:       # a screen: the letters stand on one row
        return 0.0, len(px) >= 10 and long > 10 * tall
    feet = px, py
    for _ in range(3):
        if len(px) < 3 or np.ptp(px) < 1:
            return 0.0, False
        slope, base = np.polyfit(px, py, 1)
        off = np.abs(py - slope * px - base)
        keep = off <= np.percentile(off, 80) + 0.5        # leave out the letters that hang lower
        px, py = px[keep], py[keep]
    straight = np.mean(np.abs(feet[1] - slope * feet[0] - base) < 0.08 * tall + 1) >= 0.5          # not so for the edges in a photo
    return float(np.clip(slope, -0.35, 0.35)), len(px) >= 10 and long > 10 * tall and bool(straight)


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
    out = [Found(f.cx, f.cy, max(f.w - min(2 * EDGE, 0.15 * f.h), 1.0), f.h - min(2 * EDGE, 0.2 * f.h), f.angle) for f in _outermost(out)]       # close around the letters
    if out:                                               # "am" or "-" alone looks tall when stretched: keep the page's own size
        usual = float(np.median([f.h for f in out]))
        out = [f if f.h >= 0.75 * usual else Found(f.cx, f.cy, f.w, 0.75 * usual if f.h > 0.3 * usual else usual, f.angle) for f in out]
    return out


def _outermost(lines: list[Found]) -> list[Found]:
    """Without the lines that lie inside another: the dot of a large i, the hole of a large o."""
    cx, cy, w, h = np.array([[f.cx, f.cy, f.w, f.h] for f in lines], np.float32).reshape(-1, 4).T
    return [f for f in lines if not ((np.abs(cx - f.cx) + f.w / 2 < w / 2 + EDGE) & (np.abs(cy - f.cy) + f.h / 2 < h / 2 + EDGE) & (h > 1.5 * f.h)).any()]


# ---------------------------------------------------------------------------- cutting out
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
