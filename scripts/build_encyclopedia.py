"""Build ULTRON's offline encyclopedia from a Simple English Wikipedia dump.

  python scripts/build_encyclopedia.py C:/ULTRON_DATA/raw/simplewiki/simplewiki-20261201-pages-articles.xml.bz2

Dump: https://dumps.wikimedia.org/simplewiki/ (text CC BY-SA 4.0). Check its SHA-1 against
the dump's sha1sums.txt before building.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.knowledge import Encyclopedia, build  # noqa: E402
from ultron.paths import ENCYCLOPEDIA  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("--out", default=str(ENCYCLOPEDIA))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    start = time.time()
    counts = build(Path(args.dump), Path(args.out), report=lambda s: print(s, flush=True))
    counts["minutes"] = round((time.time() - start) / 60, 1)
    counts["source"] = Path(args.dump).name
    counts["size_mb"] = round(Path(args.out).stat().st_size / 2**20)
    print(json.dumps(counts))
    Path(args.out).with_suffix(".json").write_text(json.dumps(counts, indent=1), encoding="utf-8")
    book = Encyclopedia(args.out)
    for q in ["capital of Japan", "largest planet", "who wrote Romeo and Juliet", "what is water made of",
              "first president of the United States", "when did World War II end", "what does the Earth orbit"]:
        try:
            print(q, "->", book.lookup(q))
        except Exception as e:
            print(q, "->", e)


if __name__ == "__main__":
    main()
