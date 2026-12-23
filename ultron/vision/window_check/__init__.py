"""How well are real windows read? Many small windows of several kinds, each with its own known text, are opened far off the
screen (never in front, never on the taskbar), pictured the way ULTRON pictures any window, and closed again.

  old      programs that ignore display scaling, text drawn by GDI+ (older .NET)
  old_gdi  the same, text drawn by GDI (classic programs)
  new      programs that know about display scaling, drawn by GDI
  wpf      WPF programs (DirectWrite)
  edge     the same contents as a browser page
  today    short browser pages as they look today: settings, editor, mail, article, shop, chat, search, document

Which windows there are follows from the seed alone, so a set nobody has seen can be made at any time."""
from __future__ import annotations

import ctypes
import html
import json
import re
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from ctypes import wintypes
from pathlib import Path
from xml.sax.saxutils import quoteattr

import cv2
import numpy as np

from .. import image_processing as ip
from ..screen_analysis import Line
from .contents import fair, prose
from .pages import core_page, small

HERE = Path(__file__).resolve().parent
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
KINDS = ("old", "old_gdi", "new", "wpf", "edge", "today")
SCALE = 1.5                              # this laptop's display scaling; the browser pages are drawn with it as well
EDGE = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"
QUIET = ["--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check", "--disable-background-networking", "--disable-sync", "--disable-component-update",
         "--disable-extensions", "--disable-default-apps", "--disable-domain-reliability", "--disable-client-side-phishing-detection", "--metrics-recording-only", "--no-pings",
         "--host-resolver-rules=MAP * ~NOTFOUND", "--hide-scrollbars", "--mute-audio", "--disable-features=msEdgeUpdateLaunchServicesPreferredVersion,Translate,OptimizationHints,MediaRouter"]      # no window, nothing online


# ---------------------------------------------------------------------------- windows
def xaml(w: dict) -> str:
    """The same window for WPF. WPF counts in 1/96 inch, whatever the display scaling."""
    c, q, pt, parts = w["colours"], quoteattr, 96 / 72, []
    for it in w["items"]:
        at = f'Canvas.Left="{it.get("x", 0):.1f}" Canvas.Top="{it.get("y", 0):.1f}"'
        if it["t"] == "menu":
            items = "".join(f'<MenuItem Header={q(t.replace("_", "__"))} Foreground="{c["ink"]}"/>' for t in it["words"])
            parts.append(f'<Menu {at} Width="{w["w"]:.0f}" Background="{c["panel"]}" Foreground="{c["ink"]}" FontFamily={q(w["font"][0])} FontSize="{w["font"][1] * pt:.2f}">{items}</Menu>')
        elif it["t"] == "label":
            more = (f' FontSize="{it["size"] * pt:.2f}"' if it.get("size") else "") + (' FontWeight="Bold"' if it.get("bold") else "") + (f' Foreground="{c["grey"]}"' if it.get("grey") else "")
            parts.append(f'<TextBlock {at} Text={q(it["text"])}{more}/>')
        elif it["t"] == "para":
            parts.append(f'<TextBlock {at}>' + "<LineBreak/>".join(f"<Run Text={q(t)}/>" for t in it["lines"]) + "</TextBlock>")
        elif it["t"] == "list":
            items = "".join(f'<ListBoxItem Padding="3,0" {"IsSelected=" + q("True") if i == it["on"] else ""}>{html.escape(t)}</ListBoxItem>' for i, t in enumerate(it["lines"]))
            parts.append(f'<ListBox {at} Width="{it["w"]:.0f}" Background="{c["field"]}" Foreground="{c["ink"]}" BorderBrush="{c["line"]}">{items}</ListBox>')
        elif it["t"] == "edit":
            text = "&#10;".join(html.escape(t, quote=True) for t in it["lines"])
            parts.append(f'<TextBox {at} Width="{it["w"]:.0f}" Padding="2" AcceptsReturn="{len(it["lines"]) > 1}" Background="{c["field"]}" Foreground="{c["ink"]}" BorderBrush="{c["line"]}" Text="{text}"/>')
        elif it["t"] == "check":
            parts.append(f'<CheckBox {at} Foreground="{c["ink"]}" IsChecked="{bool(it["on"])}" Content={q(it["text"])}/>')
        elif it["t"] == "button":
            parts.append(f'<Button {at} Width="{it["w"]:.0f}" Height="{it["h"]:.0f}" Background="{c["field"]}" Foreground="{c["ink"]}" BorderBrush="{c["line"]}" Content={q(it["text"])}/>')
    return (f'<Window xmlns="http://schemas.microsoft.com/winfx/2006/xaml/presentation" Title={q(w["title"])} Width="{w["w"] + 16:.0f}" Height="{w["h"] + 60:.0f}" Left="-2600" Top="40" '
            f'WindowStartupLocation="Manual" ShowActivated="False" ShowInTaskbar="False" Background="{c["back"] if w["layout"] in ("text", "table") else c["panel"]}" Foreground="{c["ink"]}" '
            f'FontFamily={q(w["font"][0])} FontSize="{w["font"][1] * pt:.2f}"><Canvas>{"".join(parts)}</Canvas></Window>')


def _to_picture(handle: int):
    """What takes a place in the window's own pixels to a place in ULTRON's picture of it (the same sums as in look_at_window)."""
    import win32gui
    u = ctypes.windll.user32
    before = u.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    try:
        left, top, _, _ = win32gui.GetWindowRect(handle)
        edge, small_ = wintypes.RECT(), ip._unscaled(handle)
        ctypes.windll.dwmapi.DwmGetWindowAttribute(handle, 9, ctypes.byref(edge), ctypes.sizeof(edge))
    finally:
        u.SetThreadDpiAwarenessContext(ctypes.c_void_p(before))
    dx, dy = round(max(edge.left - left, 0) * small_), round(max(edge.top - top, 0) * small_)
    return lambda x, y: ((x - dx) / small_, (y - dy) / small_), 1 / small_


def _steady(handle: int, most: int = 12) -> np.ndarray:
    """The window's picture once it has stopped changing: on a busy computer a text box can still be empty at first."""
    last = ip.look_at_window(handle)
    for _ in range(most):
        time.sleep(0.12)
        now = ip.look_at_window(handle)
        if now.shape == last.shape and np.array_equal(now, last):
            return now
        last = now
    return last


def empty_places(picture: np.ndarray, pieces: list[Line]) -> list[str]:
    """Texts that should be in the picture but whose place shows nothing."""
    grey, out = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY).astype(int), []
    for p in pieces:
        part = grey[int(p.y) + 3:int(p.y + p.h) - 3, int(p.x) + 3:int(p.x + p.w) - 3]              # inside a frame, if there is one
        if not part.size or np.abs(part - np.median(part)).max() < 40:
            out.append(p.text)
    return out


def open_and_look(kind: str, windows: list[dict], folder: Path, tag: str) -> list[dict]:
    """Every window with its "picture" and "pieces" (what stands where). The windows are gone when this returns."""
    import pywintypes  # noqa: F401  (first: see ip.windows)
    import win32gui
    import win32process
    for w in windows:                                     # one of a kind, so that only my own window can be found
        w["title"] = f'{w["title"].split(" (")[0]} ({w["name"]} {"dark" if w["dark"] else "light"}, {tag} {kind.replace("_", " ")})'
    todo, places = folder / f"{kind}_list.json", folder / f"{kind}_places.json"
    todo.write_text(json.dumps([{**w, "xaml": xaml(w)} if kind == "wpf" else w for w in windows]), encoding="utf-8")
    start = time.time()
    p = subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(HERE / "open_windows.ps1"), "-kind", kind, "-list", str(todo),
                          "-places", str(places), "-seconds", "40"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
    try:
        while not places.exists():
            if p.poll() is not None:
                raise RuntimeError(f"the {kind} windows did not open: " + p.stdout.read().decode("utf-8", "replace")[-1500:])
            if time.time() - start > 60:
                raise RuntimeError(f"the {kind} windows took too long to open")
            time.sleep(0.1)
        time.sleep(1.0)
        said, out = json.loads(places.read_text(encoding="utf-8")), []
        for i, w in enumerate(windows):
            handle = win32gui.FindWindow(None, w["title"])
            if not handle or win32process.GetWindowThreadProcessId(handle)[1] != p.pid:
                raise RuntimeError(f"not my window: {w['title']}")
            move, k = _to_picture(handle)
            pieces = [Line(o["text"], *move(o["x"], o["y"]), o["w"] * k, o["h"] * k) for o in said["places"] if o["win"] == i]
            for _ in range(8):                            # until it stands still and every text is there
                picture = _steady(handle)
                if not empty_places(picture, pieces):
                    break
                time.sleep(0.3)
            title = [Line(w["title"], 44, 8, 9.0 * len(w["title"]), 30)]
            out.append({"kind": kind, "name": w["name"], "layout": w["layout"], "font": w["font"], "dark": w["dark"], "picture": picture, "pieces": title + pieces, "no_text": title_bar(picture.shape[1])})
        return out
    finally:
        p.kill()
        p.wait()


def title_bar(width: int) -> list[tuple]:
    """The icon and the three buttons of a window's title bar: signs, not text."""
    return [(width - 143 * SCALE, 0, width, 31 * SCALE), (0, 0, 22 * SCALE, 31 * SCALE)]


# ---------------------------------------------------------------------------- browser pages
def draw_pages(todo: list[dict], folder: Path, limit: float = 60.0) -> list[dict]:
    """The pages {html, w, h, ...} drawn by one start of Edge without a window: each is a frame on one big sheet, cut out afterwards."""
    columns, left, cells = [0, 0], [0, 1010], []
    for t in todo:                                        # two columns, always the shorter one
        c = int(columns[0] > columns[1])
        cells.append((left[c], columns[c]))
        columns[c] += t["h"] + 8
    frames = "".join(f'<iframe srcdoc="{html.escape(t["html"], quote=True)}" style="position:absolute;left:{x}px;top:{y}px;width:{t["w"]}px;height:{t["h"]}px;border:0"></iframe>' for t, (x, y) in zip(todo, cells))
    wide, tall, page, png = 2020, max(columns), folder / "sheet.html", folder / "sheet.png"
    page.write_text(f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>html,body{{margin:0;background:#888}}body{{width:{wide}px;height:{tall}px;overflow:hidden}}</style></head>'
                    f'<body>{frames}<script>{(HERE / "places.js").read_text(encoding="utf-8")}</script></body></html>', encoding="utf-8")
    p = subprocess.Popen([EDGE, *QUIET, f"--user-data-dir={folder / 'edge'}", f"--force-device-scale-factor={SCALE}", f"--window-size={wide},{tall}", f"--screenshot={png}", "--dump-dom", page.as_uri()],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=NO_WINDOW)
    try:
        said = p.communicate(timeout=limit)[0].decode("utf-8", "replace")
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True, creationflags=NO_WINDOW)       # this one and what it started, nothing else
        raise RuntimeError("the browser pages took too long") from None
    got = json.loads(html.unescape(re.search(r'<pre id="places"[^>]*>(.*?)</pre>', said, re.S)[1]))
    sheet, s, out = cv2.cvtColor(cv2.imread(str(png)), cv2.COLOR_BGR2RGB), got["scale"], []
    for t, g in zip(todo, got["pages"]):
        picture = sheet[round(g["y"] * s):round((g["y"] + g["h"]) * s), round(g["x"] * s):round((g["x"] + g["w"]) * s)].copy()
        pieces = [Line(o["text"], o["l"] * s, o["t"] * s, (o["r"] - o["l"]) * s, (o["b"] - o["t"]) * s) for o in g["pieces"]]
        out.append({**{k: t[k] for k in ("kind", "name", "layout", "font", "dark")}, "picture": picture, "pieces": pieces, "no_text": []})
    return out


# ---------------------------------------------------------------------------- the whole set
def make(seed: int, n: int = 24) -> list[dict]:
    """4 n windows and pages: {kind, name, layout, font, dark, picture, pieces, no_text}. n: a multiple of 8, so that every layout comes as often dark as light."""
    half = n // 2
    prose()                                               # read once, before the threads start
    plan = {"old": fair("old", half, seed), "old_gdi": fair("old_gdi", n - half, seed), "new": fair("new", n, seed), "wpf": fair("wpf", n, seed)}
    web = [{**w, "html": page, "w": a, "h": b, "kind": "edge"} for w in fair("edge", half, seed) for page, a, b in [core_page(w)]] + [{**w, "kind": "today"} for w in small(n - half, seed)]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder, ThreadPoolExecutor(5) as pool:        # side by side: most of the time is spent waiting
        jobs = [pool.submit(open_and_look, k, some, Path(folder), str(seed)) for k, some in plan.items()] + [pool.submit(draw_pages, web, Path(folder))]
        rows = [r for job in jobs for r in job.result()]
    for r in rows:
        gone = empty_places(r["picture"], r["pieces"])
        if gone:
            raise RuntimeError(f"not everything was drawn in {r['kind']} {r['name']}: {gone[:3]}")
    return rows


def difference(rows: list[dict], a: str, b: str, times: int = 4000) -> tuple[float, float, float]:
    """By how many points more reader a gets wrong than reader b (below 0: a is better), and the middle 95% of what other
    windows like these would say: the windows are drawn again and again, inside every kind. rows: {kind, chars, wrong: {reader: n}}"""
    rng, top, bottom = np.random.default_rng(1), 0, 0
    for k in sorted({r["kind"] for r in rows}):
        d = np.array([[r["wrong"][a] - r["wrong"][b], r["chars"]] for r in rows if r["kind"] == k], float)
        s = d[rng.integers(0, len(d), (times, len(d)))].sum(1)
        top, bottom = top + s[:, 0], bottom + s[:, 1]
    lo, hi = np.percentile(100 * top / bottom, [2.5, 97.5])
    return 100 * sum(r["wrong"][a] - r["wrong"][b] for r in rows) / sum(r["chars"] for r in rows), float(lo), float(hi)
