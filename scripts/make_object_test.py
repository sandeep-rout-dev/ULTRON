"""Freeze the object-naming test (Phase 11, mark 5): 100 pictures of each of the 10 things, from Open Images' own
test part (scripts/get_object_pictures.py), written down with a fingerprint of each shrunk picture so a changed or
missing picture is noticed. Made once, before any object training; never changed afterwards.

  python scripts/make_object_test.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.get_object_pictures import CHOSEN, LICENCE, PICTURES, THINGS  # noqa: E402

OUT = ROOT / "config" / "eval" / "vision_object_test_v1.json"


def main() -> None:
    if OUT.exists():
        raise SystemExit(f"{OUT} is frozen; it is never made again")
    rows = json.loads(CHOSEN.read_text(encoding="utf-8"))["test"]
    items, missing = [], 0
    for r in rows:
        path = PICTURES / "test" / f"{r['id']}.jpg"
        if not path.exists():
            missing += 1
            continue
        items.append({"id": r["id"], "thing": r["thing"], "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "author": r["author"], "page": r["page"]})
    per = {t: sum(i["thing"] == t for i in items) for t in THINGS}
    test = {"name": "vision_object_test_v1", "source": "Open Images V7 test part, human-verified image labels",
            "licence": f"labels CC BY 4.0 (Google); pictures {LICENCE}, each by its author (listed)",
            "rule": "exactly one of the 10 things marked as in the picture; shrunk to at most 256 pixels a side",
            "things": list(THINGS), "per_thing": per, "missing_from_mirror": missing, "items": items}
    OUT.write_text(json.dumps(test, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(items)} pictures written to {OUT} ({missing} could not be downloaded): {per}")


if __name__ == "__main__":
    main()
