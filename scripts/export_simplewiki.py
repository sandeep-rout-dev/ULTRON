"""Simple English Wikipedia articles as plain text, for pretraining ULTRON-small (documentation/SMALL_V1_PLAN.md).

  python scripts/export_simplewiki.py C:/ULTRON_DATA/raw/simplewiki/simplewiki-20261201-pages-articles.xml.bz2

Writes C:/ULTRON_DATA/datasets/simplewiki/simplewiki-20261201.jsonl ({"title", "text"} per article; text CC BY-SA 4.0).
Redirects, other namespaces and stubs under 30 words are left out.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.knowledge.encyclopedia import pages  # noqa: E402
from ultron.knowledge.wikitext import article  # noqa: E402
from ultron.paths import DATA  # noqa: E402

OUT = DATA / "datasets" / "simplewiki" / "simplewiki-20261201.jsonl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts, start = {"kept": 0, "redirect": 0, "namespace": 0, "short": 0, "words": 0}, time.time()
    with open(out.with_suffix(".part"), "w", encoding="utf-8") as f:
        for title, wikitext in pages(Path(args.dump)):
            if wikitext.upper().startswith("#REDIRECT"):
                counts["redirect"] += 1
                continue
            if ":" in title.split(" ")[0]:
                counts["namespace"] += 1
                continue
            text = article(wikitext)
            words = len(text.split())
            if words < 30:
                counts["short"] += 1
                continue
            f.write(json.dumps({"title": title, "text": text}, ensure_ascii=False) + "\n")
            counts["kept"] += 1
            counts["words"] += words
            if counts["kept"] % 20000 == 0:
                print(counts, flush=True)
    out.with_suffix(".part").replace(out)
    counts.update(source=Path(args.dump).name, license="CC BY-SA 4.0", minutes=round((time.time() - start) / 60, 1))
    out.with_suffix(".json").write_text(json.dumps(counts, indent=1), encoding="utf-8")
    print(counts)


if __name__ == "__main__":
    main()
