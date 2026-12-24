"""Practice and test pictures for naming objects (Phase 11, part 5), from Open Images.

Approved by the user on 2026-12-24 after being shown size (about 11 GB downloaded, about 0.3 GB kept), source and
licence. Labels: CC BY 4.0 (Google). Pictures: CC BY 2.0, each by its own author; only pictures whose listed licence
is CC BY 2.0 are kept, and every kept picture's author, title and page are written to credits.jsonl beside them.

A picture is used when exactly one of the 10 things is marked as in it by a person (Open Images' human-verified
labels). Each picture is shrunk as it arrives (longest side 256 pixels) and the large copy is never written to disk.

  python scripts/get_object_pictures.py lists    # which pictures, from the label lists (needs the lists downloaded)
  python scripts/get_object_pictures.py fetch    # download and shrink them; can be stopped and run again
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.paths import DATA  # noqa: E402

HOME = DATA / "datasets" / "open_images"
LISTS = HOME / "lists"
PICTURES = HOME / "pictures"
CHOSEN = HOME / "chosen.json"
CREDITS = HOME / "credits.jsonl"
MIRROR = "https://open-images-dataset.s3.amazonaws.com/{split}/{id}.jpg"     # the copy Open Images' own downloader uses
LICENCE = "https://creativecommons.org/licenses/by/2.0/"
THINGS = {"person": ["Person"], "cat": ["Cat"], "dog": ["Dog"], "car": ["Car"], "bicycle": ["Bicycle"], "chair": ["Chair"],
          "bottle": ["Bottle"], "cup": ["Coffee cup", "Mug", "Cup"], "book": ["Book"], "laptop": ["Laptop"]}
WANT = {"train": 2000, "validation": 100, "test": 100}                       # pictures of each thing
FILES = {"train": ("train-annotations-human-imagelabels-boxable.csv", "train-images-boxable-with-rotation.csv"),
         "validation": ("validation-annotations-human-imagelabels-boxable.csv", "validation-images-with-rotation.csv"),
         "test": ("test-annotations-human-imagelabels-boxable.csv", "test-images-with-rotation.csv")}
LONGEST = 256


def mids() -> dict[str, str]:
    names = {}
    with open(LISTS / "oidv7-class-descriptions.csv", encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            names.setdefault(row[1], row[0])
    missing = [v for vs in THINGS.values() for v in vs if v not in names]
    if missing:
        raise SystemExit(f"not in the class list: {missing}")
    return {names[v]: k for k, vs in THINGS.items() for v in vs}


def choose() -> None:
    to_thing, rng, chosen = mids(), random.Random(2412), {}
    for split, (labels, info) in FILES.items():
        marked: dict[str, set[str]] = {}
        with open(LISTS / labels, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["LabelName"] in to_thing and row["Confidence"] == "1":
                    marked.setdefault(row["ImageID"], set()).add(to_thing[row["LabelName"]])
        one = {i: next(iter(t)) for i, t in marked.items() if len(t) == 1}
        about = {}
        with open(LISTS / info, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["ImageID"] in one and row["License"] == LICENCE:
                    about[row["ImageID"]] = {"author": row["Author"], "title": row["Title"], "page": row["OriginalLandingURL"]}
        by: dict[str, list[str]] = {}
        for i in sorted(about):
            by.setdefault(one[i], []).append(i)
        rows = []
        for thing in THINGS:
            ids = by.get(thing, [])
            pick = rng.sample(ids, min(WANT[split], len(ids)))
            rows += [{"id": i, "thing": thing, **about[i]} for i in sorted(pick)]
            print(f"{split:<11} {thing:<8} {len(ids):>7} to choose from, {len(pick)} chosen", flush=True)
        chosen[split] = rows
    CHOSEN.write_text(json.dumps(chosen, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"written {CHOSEN}")


def shrink(data: bytes) -> bytes:
    """The picture with its longest side at most 256 pixels, as JPEG. Raises ValueError for anything not a picture."""
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("not a picture")
    h, w = img.shape[:2]
    scale = LONGEST / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, out = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("could not be written")
    return out.tobytes()


def fetch_one(split: str, row: dict) -> tuple[str, int]:
    path = PICTURES / split / f"{row['id']}.jpg"
    if path.exists():
        return "had", 0
    req = urllib.request.Request(MIRROR.format(split=split, id=row["id"]), headers={"User-Agent": "picture-fetch"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            small = shrink(data)
            tmp = path.with_suffix(".part")
            tmp.write_bytes(small)
            tmp.replace(path)
            return "got", len(data)
        except (OSError, ValueError):                      # gone from the mirror, cut off, or not a picture
            time.sleep(2 * (attempt + 1))
    return "failed", 0


def fetch(workers: int) -> None:
    import cv2  # noqa: F401  (fails here, loudly, if the picture package is missing)
    chosen = json.loads(CHOSEN.read_text(encoding="utf-8"))
    start, total, counts = time.time(), 0, {"had": 0, "got": 0, "failed": 0}
    for split in ("test", "validation", "train"):
        (PICTURES / split).mkdir(parents=True, exist_ok=True)
        rows = chosen[split]
        with ThreadPoolExecutor(workers) as pool:
            for n, (what, size) in enumerate(pool.map(lambda r: fetch_one(split, r), rows), 1):
                counts[what] += 1
                total += size
                if n % 500 == 0 or n == len(rows):
                    print(f"{split:<11} {n}/{len(rows)}  {counts}  {total / 1e9:.2f} GB downloaded, "
                          f"{(time.time() - start) / 60:.1f} min", flush=True)
    with open(CREDITS, "w", encoding="utf-8") as f:
        for split, rows in chosen.items():
            for r in rows:
                if (PICTURES / split / f"{r['id']}.jpg").exists():
                    f.write(json.dumps({"split": split, **r, "licence": LICENCE}, ensure_ascii=False) + "\n")
    print("done", counts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["lists", "fetch"])
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    choose() if args.step == "lists" else fetch(args.workers)


if __name__ == "__main__":
    main()
