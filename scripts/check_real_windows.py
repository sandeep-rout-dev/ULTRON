"""Read real Windows windows with known text, with both readers. Not a frozen test: a check on real screens.

  python scripts/check_real_windows.py --set try|kept|kept2 [--out result.json]

Each window is a Windows PowerShell window (it ignores display scaling, like many older programs) that shows the text
below in one font and size, drawn by Windows itself. "try" is used while improving the reader; "kept" is only looked at
once, at the end, so its score is fair. "kept" was used up on 2026-12-18 (the small-text fix); "kept2" was written on
2026-12-22, before the second training of the reader was built. The title is counted as part of the text.
"""
from __future__ import annotations

import argparse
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
$f.Text = $title; $f.Width = 1100; $f.Height = 420; $f.StartPosition = 'CenterScreen'; $f.TopMost = $true
$l = New-Object Windows.Forms.Label
$l.Dock = 'Fill'; $l.Font = New-Object Drawing.Font($font, [single]$size); $l.Text = [IO.File]::ReadAllText($file)
$l.BackColor = 'White'; $l.ForeColor = 'Black'; $l.Padding = New-Object Windows.Forms.Padding(16)
$f.Controls.Add($l)
$t = New-Object Windows.Forms.Timer; $t.Interval = 30000; $t.Add_Tick({ $f.Close() }); $t.Start()
[void]$f.ShowDialog()
"""


def pictures_of(folder: Path, text: str, looks: list[tuple[str, float]]) -> list:
    """(title, picture) of a window for every font and size. The windows open together, which saves waiting."""
    (folder / "text.txt").write_text(text, encoding="utf-8")
    (folder / "form.ps1").write_text(FORM, encoding="utf-8")
    titles = [f"ULTRON reading check {font} {size}" for font, size in looks]
    shells = [subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(folder / "form.ps1"),
                                str(folder / "text.txt"), font, str(size), title]) for (font, size), title in zip(looks, titles)]
    try:
        for _ in range(100):
            time.sleep(0.25)
            open_now = {t: h for h, t in ip.windows()}
            if all(t in open_now for t in titles):
                break
        else:
            raise SystemExit("some windows did not open")
        time.sleep(1.5)
        return [(t, ip.look_at_window(open_now[t])) for t in titles]
    finally:
        for shell in shells:
            shell.kill()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=list(SETS), required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    from ultron.vision.text_reader import OwnReader
    readers = [WindowsReader(), OwnReader.from_file(args.model or None)]
    text = TEXTS[args.set]
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        for (font, size), (title, picture) in zip(SETS[args.set], pictures_of(Path(folder), text, SETS[args.set])):
            truth = plain(" ".join((title + " " + text).split()))
            for r in readers:
                said = plain(" ".join(page_text(r.read(picture)).split()))
                rows.append({"font": font, "size": size, "reader": r.name, "wrong": changes(said, truth), "written": len(truth), "read": said})
                print(f"{font} {size}pt  {r.name:20s} {100 * rows[-1]['wrong'] / len(truth):5.1f}% wrong   {said}", flush=True)
    readers[0].close()
    total = {r.name: round(100 * sum(x["wrong"] for x in rows if x["reader"] == r.name) / sum(x["written"] for x in rows if x["reader"] == r.name), 2)
             for r in readers}
    print("all windows:", total)
    if args.out:
        Path(args.out).write_text(json.dumps({"set": args.set, "evaluated": time.strftime("%Y-%m-%d %H:%M"), "character_errors_percent": total,
                                              "rows": rows}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
