"""Read real windows with known text, with several readers. Not a frozen test: a check on real screens. The windows open far
off the screen, never in front.

  python scripts/check_real_windows.py --seed-from new.pt --own old.pt --own new.pt [--out result.json]
      96 windows and browser pages of six kinds (ultron/vision/window_check), counted by place. The seed is the first 8
      hexadecimal digits of the file's SHA-256, so nobody can know the windows before the model is finished. --seed N: a chosen one.
  python scripts/check_real_windows.py --set try|kept|kept2 [--own model.pt] [--out result.json]
      a few Windows PowerShell windows that ignore display scaling, title included, compared as one text. "try" was used while
      improving the reader, "kept" was used up on 2026-12-18; "kept2" was written on 2026-12-22, before the second training of
      the reader was built, and is scored once.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402, F401  (before Qt)

from ultron.vision import image_processing as ip  # noqa: E402
from ultron.vision.scoring import changes, plain  # noqa: E402
from ultron.vision.screen_analysis import WindowsReader, page_text  # noqa: E402

TRY_TEXT = """Meeting notes for Friday, 18 December 2026
Budget for the new laptop: Rs 54,990 (approved)
Send the report to the team before 5:30 pm.
File: C:\\Users\\Sandeep\\Documents\\plan_v2.docx
1. Check the battery settings
2. Update Python to version 3.12.8
The quick brown fox jumps over the lazy dog."""

KEPT_TEXT = """Shopping list for the weekend (Saturday 9 am)
Rice 5 kg, milk 2 l, eggs x12, bananas - total Rs 1,245.50
Call the bank about account 0042-7781 before noon.
Download: https://example.org/files/setup_2026.exe
- Water the plants every 3 days
- Read chapter 7 of "Clean Code" and take notes
Jackdaws love my big sphinx of quartz!"""

KEPT2_TEXT = """Library card 5519-0382, valid until 30 June 2027
Please return "Little Women" and 3 other books by Monday.
Late fee: Rs 12 per day (first 2 days free)
Folder: D:\\Photos\\Holiday\\Goa_2025\\IMG_1187.jpg
* Bill paid online - receipt no. 1I7l-B0O8
* Ask Lily, Ian and Bill about lunch at 1:15 pm
Pack my box with five dozen liquor jugs."""

TEXTS = {"try": TRY_TEXT, "kept": KEPT_TEXT, "kept2": KEPT2_TEXT}
SETS = {"try": [("Segoe UI", 11), ("Consolas", 11), ("Calibri", 10), ("Tahoma", 9), ("Segoe UI", 8), ("Tahoma", 8), ("Calibri", 9), ("Lucida Console", 9)],
        "kept": [("Arial", 9), ("Verdana", 8), ("Times New Roman", 10), ("Courier New", 10), ("Microsoft Sans Serif", 8.25), ("Georgia", 10)],
        "kept2": [("Segoe UI", 9), ("Microsoft Sans Serif", 8), ("Arial", 8), ("Verdana", 9), ("Trebuchet MS", 9), ("Candara", 10), ("Lucida Console", 8),
                  ("Corbel", 9), ("Constantia", 10), ("Consolas", 9)]}

FORM = r"""param($file, $font, $size, $title)
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
$f = New-Object Windows.Forms.Form
$f.Text = $title; $f.Width = 1100; $f.Height = 420; $f.StartPosition = 'Manual'; $f.Left = -4000; $f.Top = 60; $f.ShowInTaskbar = $false
$l = New-Object Windows.Forms.Label
$l.Dock = 'Fill'; $l.Font = New-Object Drawing.Font($font, [single]$size); $l.Text = [IO.File]::ReadAllText($file)
$l.BackColor = 'White'; $l.ForeColor = 'Black'; $l.Padding = New-Object Windows.Forms.Padding(16)
$f.Controls.Add($l)
$t = New-Object Windows.Forms.Timer; $t.Interval = 30000; $t.Add_Tick({ $f.Close() }); $t.Start()
[Windows.Forms.Application]::Run($f)
"""


def pictures_of(folder: Path, text: str, looks: list[tuple[str, float]]) -> list:
    """(title, picture) of a window for every font and size. The windows open together, which saves waiting."""
    import pywintypes  # noqa: F401  (first: see ip.windows)
    import win32gui
    (folder / "text.txt").write_text(text, encoding="utf-8")
    (folder / "form.ps1").write_text(FORM, encoding="utf-8")
    titles = [f"ULTRON reading check {font} {size}" for font, size in looks]
    shells = [subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(folder / "form.ps1"),
                                str(folder / "text.txt"), font, str(size), title]) for (font, size), title in zip(looks, titles)]
    try:
        for _ in range(100):
            time.sleep(0.25)
            open_now = {t: win32gui.FindWindow(None, t) for t in titles}
            if all(open_now.values()):
                break
        else:
            raise SystemExit("some windows did not open")
        time.sleep(1.5)
        return [(t, ip.look_at_window(open_now[t])) for t in titles]
    finally:
        for shell in shells:
            shell.kill()


def fixed_set(name: str, readers: dict) -> dict:
    text, rows = TEXTS[name], []
    with tempfile.TemporaryDirectory() as folder:
        for (font, size), (title, picture) in zip(SETS[name], pictures_of(Path(folder), text, SETS[name])):
            truth = plain(" ".join((title + " " + text).split()))
            for who, r in readers.items():
                said = plain(" ".join(page_text(r.read(picture)).split()))
                rows.append({"font": font, "size": size, "reader": who, "wrong": changes(said, truth), "written": len(truth), "read": said})
    total = {}
    for who in readers:
        mine = [x for x in rows if x["reader"] == who]
        total[who] = round(100 * sum(x["wrong"] for x in mine) / sum(x["written"] for x in mine), 2)
        print(f"{who:10s} {total[who]:6.2f}%   " + "  ".join(f"{x['font']} {x['size']}: {100 * x['wrong'] / x['written']:.1f}" for x in mine))
    return {"set": name, "character_errors_percent": total, "rows": rows}


def fresh_set(seed: int, n: int, readers: dict, keep: str) -> dict:
    from ultron.vision.scoring import by_place
    from ultron.vision.window_check import KINDS, difference, make
    rows = make(seed, n)
    for r in rows:
        r["wrong"], r["reads"] = {}, {}
        for who, reader in readers.items():
            read = reader.read(r["picture"])
            r["wrong"][who], r["chars"] = by_place(read, r["pieces"], r["no_text"])
            r["reads"][who] = [a.text for a in read]
        if keep:
            Path(keep).mkdir(parents=True, exist_ok=True)
            ip.to_qimage(r["picture"]).save(f"{keep}/{r['kind']}_{r['name']}.png")

    def percent(who, some):
        return round(100 * sum(r["wrong"][who] for r in some) / sum(r["chars"] for r in some), 2)
    table = {k: {who: percent(who, [r for r in rows if k in ("all", r["kind"])]) for who in readers} for k in (*KINDS, "all")}
    print(f"seed {seed}: {len(rows)} windows and pages, {sum(r['chars'] for r in rows)} characters; characters wrong in percent")
    print(" " * 10 + "".join(f"{who:>10s}" for who in readers))
    for k, line in table.items():
        print(f"{k:10s}" + "".join(f"{v:10.2f}" for v in line.values()))
    names, between = list(readers), {}
    for i, a in enumerate(names):
        for b in names[:i]:
            d, lo, hi = difference(rows, a, b)
            between[f"{a} - {b}"] = [round(d, 2), round(lo, 2), round(hi, 2)]
            print(f"{a} minus {b}: {d:+.2f} points, 95% band {lo:+.2f} to {hi:+.2f}")
    return {"seed": seed, "windows": len(rows), "characters": sum(r["chars"] for r in rows), "character_errors_percent": table, "difference_points_and_95_percent_band": between,
            "rows": [{k: r[k] for k in ("kind", "name", "layout", "font", "dark", "chars", "wrong", "reads")} for r in rows]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS))
    ap.add_argument("--seed", type=int)
    ap.add_argument("--seed-from", default="", help="a model file; its fingerprint is the seed")
    ap.add_argument("--windows", type=int, default=24, help="how many of each kind (old, new, WPF, browser); a multiple of 8")
    ap.add_argument("--own", action="append", default=[], help="a model of our own reader; may be given several times (default: the one in use)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--keep", default="", help="a folder for the pictures")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if sum((args.set is not None, args.seed is not None, bool(args.seed_from))) != 1:
        ap.error("give one of --set, --seed and --seed-from")
    sys.stdout.reconfigure(encoding="utf-8")
    if args.threads:
        torch.set_num_threads(args.threads)
    from PySide6.QtWidgets import QApplication

    from ultron.vision.text_reader import OwnReader
    app = QApplication.instance() or QApplication([])  # noqa: F841  (letter widths are measured with it)
    windows = WindowsReader()
    readers = {"Windows": windows, **({Path(f).stem: OwnReader.from_file(f) for f in args.own} or {"own": OwnReader.from_file()})}
    try:
        if args.set:
            result = fixed_set(args.set, readers)
        else:
            seed = args.seed if args.seed is not None else int(hashlib.sha256(Path(args.seed_from).read_bytes()).hexdigest()[:8], 16)
            result = fresh_set(seed, args.windows, readers, args.keep)
    finally:
        windows.close()
    if args.out:
        Path(args.out).write_text(json.dumps({"evaluated": time.strftime("%Y-%m-%d %H:%M"), **result}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
