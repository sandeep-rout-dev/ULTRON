"""Read real Windows windows with known text, with both readers. Not a frozen test: a check on real screens.

  python scripts/check_real_windows.py --set try|kept [--out result.json]

Each window is a Windows PowerShell window (it ignores display scaling, like many older programs) that shows the text
below in one font and size, drawn by Windows itself. "try" is used while improving the reader; "kept" is only looked at
once, at the end, so its score is fair. The title is counted as part of the text.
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

SETS = {"try": [("Segoe UI", 11), ("Consolas", 11), ("Calibri", 10), ("Tahoma", 9), ("Segoe UI", 8), ("Tahoma", 8), ("Calibri", 9), ("Lucida Console", 9)],
        "kept": [("Arial", 9), ("Verdana", 8), ("Times New Roman", 10), ("Courier New", 10), ("Microsoft Sans Serif", 8.25), ("Georgia", 10)]}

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


def picture_of(folder: Path, text: str, font: str, size: float):
    (folder / "text.txt").write_text(text, encoding="utf-8")
    (folder / "form.ps1").write_text(FORM, encoding="utf-8")
    title = f"ULTRON reading check {font} {size}"
    shell = subprocess.Popen(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(folder / "form.ps1"),
                              str(folder / "text.txt"), font, str(size), title])
    try:
        for _ in range(80):
            time.sleep(0.25)
            found = [h for h, t in ip.windows() if t == title]
            if found:
                break
        else:
            raise SystemExit(f"the window for {font} did not open")
        time.sleep(1.0)
        return title, ip.look_at_window(found[0])
    finally:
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
    text = TRY_TEXT if args.set == "try" else KEPT_TEXT
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        for font, size in SETS[args.set]:
            title, picture = picture_of(Path(folder), text, font, size)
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
