"""Score naming objects on the frozen test (Phase 11, mark 5): the right name for at least 70% of 1,000 photos.
"Not sure" counts as wrong. Every photo must still be the one that was frozen, or nothing is scored.

  python scripts/evaluate_objects.py --model C:/ULTRON_DATA/models/objects/v1.pt --out documentation/benchmarks/vision_objects_v1.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from ultron.paths import DATA  # noqa: E402
from ultron.vision.objects import NOT_SURE, THINGS, ObjectNamer  # noqa: E402
from ultron.vision.objects.practice import read  # noqa: E402

TEST = ROOT / "config" / "eval" / "vision_object_test_v1.json"
PICTURES = DATA / "datasets" / "open_images" / "pictures" / "test"


def score(namer: ObjectNamer, items: list[dict], folder: Path) -> dict:
    changed = [i["id"] for i in items if hashlib.sha256((folder / f"{i['id']}.jpg").read_bytes()).hexdigest() != i["sha256"]]
    if changed:
        raise SystemExit(f"{len(changed)} photos are not the frozen ones, for example {changed[0]}")
    table, answers, start = {t: dict.fromkeys((*THINGS, NOT_SURE), 0) for t in THINGS}, [], time.perf_counter()
    for i in items:
        said, sure = namer.name(read(folder / f"{i['id']}.jpg"))
        table[i["thing"]][said] += 1
        answers.append({"id": i["id"], "thing": i["thing"], "said": said, "sure": round(sure, 3)})
    right, unsure = sum(table[t][t] for t in THINGS), sum(table[t][NOT_SURE] for t in THINGS)
    return {"photos": len(items), "right_percent": round(100 * right / len(items), 1), "not_sure_percent": round(100 * unsure / len(items), 1),
            "right_when_it_says_a_name_percent": round(100 * right / max(1, len(items) - unsure), 1),
            "seconds_a_photo": round((time.perf_counter() - start) / len(items), 3), "thing_to_answers": table, "answers": answers}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    got = score(ObjectNamer.load(Path(args.model)), json.loads(TEST.read_text(encoding="utf-8"))["items"], PICTURES)
    got = {"model": args.model, "sha256": hashlib.sha256(Path(args.model).read_bytes()).hexdigest(), "test": TEST.name, **got}
    Path(args.out).write_text(json.dumps(got, indent=1), encoding="utf-8")
    print({k: v for k, v in got.items() if k not in ("answers", "thing_to_answers")})
    for t, row in got["thing_to_answers"].items():
        print(f"{t:<8} right {row[t]:>3}   " + ", ".join(f"{k} {v}" for k, v in sorted(row.items(), key=lambda a: -a[1]) if v and k != t))


if __name__ == "__main__":
    main()
