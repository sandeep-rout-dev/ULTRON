"""Make the two frozen reading tests of Phase 11 (run once; then never changed).

  config/eval/vision_screen_test_v1.json   60 drawn screens, 1920 x 1080: ten each of article, list, table, code, form and chat
  config/eval/vision_photo_test_v1.json    60 drawn pages made to look like photos
The JSON holds the words, their places and each picture's fingerprint; the pictures are in C:/ULTRON_DATA/datasets/vision_tests.

Half of each test uses common fonts, half the eight fonts ULTRON's own reader never practises with. All sentences come
from articles kept out of its practice (ultron/vision/text_reader/practice.py).

Usage: python scripts/make_vision_tests.py [--try-out FOLDER]     (--try-out: other pictures, for looking at, nothing frozen)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "windows"                # Windows' own text drawing, as on a real screen
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PySide6.QtGui import QFontDatabase  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from ultron.paths import DATA  # noqa: E402
from ultron.vision.image_processing import png  # noqa: E402
from ultron.vision.text_reader import practice as P  # noqa: E402

EVAL, PICTURES = ROOT / "config" / "eval", DATA / "datasets" / "vision_tests"


def make(which: str, seed: int, prose: list[str], folder: Path, new_fonts: list[str]) -> dict:
    items = []
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(60):
        r = random.Random(f"{seed}-{which}-{i}")
        new = i % 2 == 1
        name = (new_fonts if new else P.COMMON_FONTS)[(i // 2) % 8]
        photo = which == "photo"
        drawn = P.page(r, P.Words(r, prose), P.KINDS[(i // 2) % 6], name, r.randint(22, 40) if photo else r.randint(13, 30),
                       r.random() < (0.1 if photo else 0.5), *((1400, 1000) if photo else (1920, 1080)))
        picture, matrix = P.like_a_photo(r, drawn) if photo else (drawn.picture, None)
        data = png(picture)
        file = f"{which}_{i:02d}.png"
        (folder / file).write_bytes(data)
        items.append({"file": file, "sha256": hashlib.sha256(data).hexdigest(), **drawn.about, "new_font": new,
                      **({"matrix": matrix.tolist()} if photo else {}), "pieces": [vars(p) for p in drawn.pieces]})
    return {"made_with": f"scripts/make_vision_tests.py, seed {seed}", "text": "Simple English Wikipedia (CC BY-SA 4.0), articles kept out of practice, "
            "and made-up names, numbers, files and code", "characters": sum(len(p["text"]) for it in items for p in it["pieces"]), "items": items}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--try-out")
    args = ap.parse_args()
    app = QApplication([])  # noqa: F841
    here = set(QFontDatabase.families())
    missing = [f for f in P.TEST_FONTS + P.PRACTICE_FONTS if f not in here]
    if missing:
        raise SystemExit(f"fonts missing on this computer: {missing}")
    assert not set(P.TEST_FONTS) & set(P.PRACTICE_FONTS)
    prose = P.sentences("choose" if args.try_out else "test")
    for which in ("screen", "photo"):
        out = (Path(args.try_out) if args.try_out else EVAL) / f"vision_{which}_test_v1.json"
        if out.exists() and not args.try_out:
            raise SystemExit(f"{out} exists already and is frozen")
        test = make(which, 900 if args.try_out else 1112, prose, Path(args.try_out) if args.try_out else PICTURES,
                    P.PRACTICE_FONTS[8:16] if args.try_out else P.TEST_FONTS)          # the tests' own fonts stay unseen until the end
        out.write_text(json.dumps(test, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(out, test["characters"], "characters", hashlib.sha256(out.read_bytes()).hexdigest()[:8])


if __name__ == "__main__":
    main()
