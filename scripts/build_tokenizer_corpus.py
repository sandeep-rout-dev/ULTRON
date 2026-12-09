"""Build the development corpus for tokenizer training from data already on this machine.

Sources (licenses recorded in the manifest):
  * English: Europarl sample shipped with NLTK data (European Parliament
    proceedings, statmt.org/europarl: "not aware of any copyright restrictions").
    It is pre-tokenized ("minute ' s silence ,"), so it is de-tokenized back
    to normal spacing first.
  * Code: the CPython standard library from the local Python install
    (PSF License v2).

Held out for evaluation (never trained on): the last Europarl file, and ~10%
of stdlib files chosen by a hash of their path (stable across runs).

Output: C:/ULTRON_DATA/datasets/tokenizer_dev/{train,heldout}.jsonl + manifest.json
"""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

EUROPARL = Path.home() / "AppData/Roaming/nltk_data/corpora/europarl_raw/english"
STDLIB = Path(r"C:/Users/KIIT/anaconda3/Lib")
OUT = Path("C:/ULTRON_DATA/datasets/tokenizer_dev")


def detokenize(line: str) -> str:
    s = line.strip()
    s = re.sub(r" ' (s|t|re|ve|m|ll|d)\b", r"'\1", s)        # minute ' s -> minute's
    s = re.sub(r" (n't)\b", r"\1", s)                        # do n't -> don't
    s = re.sub(r'" ([^"]*?) "', r'"\1"', s)                  # " quoted " -> "quoted"
    s = re.sub(r"(^|\s)' ([^']*?) '", r"\1'\2'", s)          # ' quoted ' -> 'quoted'
    s = re.sub(r" ([,.;:!?%)\]}])", r"\1", s)                # word , -> word,
    s = re.sub(r"([(\[{]) ", r"\1", s)                       # ( word -> (word
    s = re.sub(r"(\d) ([.,]) (\d)", r"\1\2\3", s)            # 3 . 5 -> 3.5
    return s


def stable_bucket(key: str, n: int = 10) -> int:
    return int(hashlib.sha1(key.encode()).hexdigest(), 16) % n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-mb", type=float, default=3.0, help="cap on training code, MB")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    train, held = [], []

    files = sorted(EUROPARL.iterdir())
    for i, f in enumerate(files):
        lines = [detokenize(l) for l in f.read_text(encoding="utf-8", errors="replace").splitlines()]
        text = "\n".join(l for l in lines if l and not l.startswith("<"))
        (held if i == len(files) - 1 else train).append({"source": "europarl", "file": f.name, "text": text})

    code_train = []
    for f in sorted(STDLIB.rglob("*.py")):
        rel = f.relative_to(STDLIB).as_posix()
        if rel.startswith("site-packages/"):
            continue
        try:
            text = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        doc = {"source": "cpython-stdlib", "file": rel, "text": text}
        (held if stable_bucket(rel) == 0 else code_train).append(doc)
    random.Random(0).shuffle(code_train)
    budget, used = int(args.code_mb * 1e6), 0
    for d in code_train:
        n = len(d["text"].encode())
        if used + n > budget:
            continue
        train.append(d)
        used += n

    def write(name, docs):
        with (OUT / name).open("w", encoding="utf-8") as fh:
            for d in docs:
                fh.write(json.dumps(d, ensure_ascii=False) + "\n")

    write("train.jsonl", train)
    write("heldout.jsonl", held)

    def stats(docs):
        out = {}
        for d in docs:
            s = out.setdefault(d["source"], {"docs": 0, "bytes": 0})
            s["docs"] += 1
            s["bytes"] += len(d["text"].encode())
        return out

    manifest = {
        "purpose": "development tokenizer (retrain on Phase 5 pretraining mix)",
        "licenses": {"europarl": "Europarl sample via NLTK data; statmt.org states no known copyright restrictions",
                     "cpython-stdlib": "Python Software Foundation License v2"},
        "train": stats(train), "heldout": stats(held),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
    print("\nde-tokenization example:\n ", train[0]["text"].splitlines()[3][:200])


if __name__ == "__main__":
    main()
