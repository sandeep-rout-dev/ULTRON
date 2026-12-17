"""Score the reading tests of Phase 11.

  python scripts/evaluate_vision.py --reader windows --test screen [--folder TRY-OUT FOLDER] [--out result.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402, F401  (before Qt)

from ultron.paths import DATA  # noqa: E402
from ultron.vision.image_processing import open_picture  # noqa: E402
from ultron.vision.scoring import score  # noqa: E402

EVAL, PICTURES = ROOT / "config" / "eval", DATA / "datasets" / "vision_tests"
SHA = {"vision_screen_test_v1.json": "6613647d", "vision_photo_test_v1.json": "d169f5fc"}


def reader(name: str, model: str = ""):
    from ultron.vision.screen_analysis import WindowsReader
    if name == "windows":
        return WindowsReader()
    from ultron.vision.text_reader import OwnReader
    return OwnReader.from_file(model) if model else OwnReader.from_file()


def run(read, test: dict, folder: Path) -> dict:
    rows = []
    read(open_picture(folder / test["items"][0]["file"]))                # warm up: the first picture starts the helper
    for it in test["items"]:
        data = (folder / it["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != it["sha256"]:
            raise SystemExit(f"{it['file']} has changed")
        picture = open_picture(folder / it["file"])
        start = time.perf_counter()
        lines = read(picture)
        seconds = time.perf_counter() - start
        wrong, written = score(lines, it["pieces"], it.get("matrix"))
        rows.append({"file": it["file"], "kind": it["kind"], "font": it["font"], "size": it["size"], "dark": it["dark"], "new_font": it["new_font"],
                     "wrong": wrong, "written": written, "seconds": round(seconds, 3), "read": [a.text for a in lines]})

    def rate(some) -> float:
        some = list(some)
        return round(100 * sum(r["wrong"] for r in some) / max(1, sum(r["written"] for r in some)), 2)
    return {"character_errors_percent": rate(rows), "known_fonts": rate(r for r in rows if not r["new_font"]), "new_fonts": rate(r for r in rows if r["new_font"]),
            "by_kind": {k: rate(r for r in rows if r["kind"] == k) for k in sorted({r["kind"] for r in rows})},
            "light": rate(r for r in rows if not r["dark"]), "dark": rate(r for r in rows if r["dark"]),
            "small_text": rate(r for r in rows if r["size"] < 18), "median_seconds": round(statistics.median(r["seconds"] for r in rows), 3), "rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader", choices=["windows", "own"], required=True)
    ap.add_argument("--model", default="")
    ap.add_argument("--test", choices=["screen", "photo"], required=True)
    ap.add_argument("--folder", default="", help="a try-out made by make_vision_tests.py --try-out, instead of the frozen test")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    name = f"vision_{args.test}_test_v1.json"
    path = (Path(args.folder) if args.folder else EVAL) / name
    if not args.folder and hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:8] != SHA[name]:
        raise SystemExit(f"{name} has changed; a frozen test must not change")
    r = reader(args.reader, args.model)
    res = run(r.read, json.loads(path.read_text(encoding="utf-8")), Path(args.folder) if args.folder else PICTURES)
    res = {"reader": r.name, "test": name, "frozen": not args.folder, "evaluated": time.strftime("%Y-%m-%d %H:%M"), **res}
    print({k: v for k, v in res.items() if k != "rows"})
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    getattr(r, "close", lambda: None)()


if __name__ == "__main__":
    main()
