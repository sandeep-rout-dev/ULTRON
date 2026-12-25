"""Check that no held-out document is in a training file.

  python scripts/check_heldout_leak.py TRAIN_BIN HELDOUT_BIN [HELDOUT_BIN ...] [--out report.json]

Documents are <|bos|> ... <|eos|> runs of tokens. From each held-out document,
windows of 32 tokens are taken every 64 tokens. Every 32-token window of the
training file is hashed and looked up. A held-out document counts as leaked
when at least half of its windows occur in training: then most of its text is
there. Single matching windows happen by chance or from boilerplate (licence
headers in code) and are counted, not called leaks.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WINDOW, EVERY, CHUNK = 32, 64, 25_000_000
BASE = np.uint64(0x9E3779B97F4A7C15)
BOS = 1  # checked against the tokenizer in main()


def window_hashes(t: np.ndarray, window: int = WINDOW) -> np.ndarray:
    """Hash of every `window`-token run in t (wrapping 64-bit arithmetic)."""
    t = t.astype(np.uint64)
    n = len(t) - window + 1
    if n <= 0:
        return np.zeros(0, dtype=np.uint64)
    h = np.zeros(n, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for k in range(window):
            h = h * BASE + t[k:k + n]
    return h


def documents(tokens: np.ndarray, bos: int):
    starts = np.flatnonzero(tokens == bos)
    ends = np.append(starts[1:], len(tokens))
    for s, e in zip(starts, ends):
        yield tokens[s + 1:e]


def probes_of(paths, bos: int, window: int = WINDOW, every: int = EVERY):
    """[(file, doc index, array of window hashes)] for every held-out document long enough."""
    out = []
    for p in paths:
        tokens = np.fromfile(p, dtype=np.uint16)
        for i, doc in enumerate(documents(tokens, bos)):
            h = window_hashes(doc, window)[::every]
            if len(h):
                out.append((str(p), i, h))
    return out


def _scan(args):
    path, start, stop, probes, chunk = args
    data = np.memmap(path, dtype=np.uint16, mode="r")
    found = set()
    for s in range(start, stop, chunk):
        e = min(stop + WINDOW - 1, s + chunk + WINDOW - 1, len(data))
        h = window_hashes(np.asarray(data[s:e]))
        idx = np.clip(np.searchsorted(probes, h), 0, len(probes) - 1)
        found.update(np.unique(h[probes[idx] == h]).tolist())
    return found


def check(train: Path, heldout: list[Path], bos: int, procs: int = 4, log=print, chunk: int = CHUNK) -> dict:
    t0 = time.time()
    docs = probes_of(heldout, bos)
    probes = np.unique(np.concatenate([h for _, _, h in docs])) if docs else np.zeros(0, np.uint64)
    n = len(np.memmap(train, dtype=np.uint16, mode="r"))
    step = -(-n // (procs * 4))
    jobs = [(str(train), s, min(s + step, n), probes, chunk) for s in range(0, n, step)]
    found: set[int] = set()
    pool = Pool(procs) if procs > 1 else None
    try:
        for i, part in enumerate(pool.imap_unordered(_scan, jobs) if pool else map(_scan, jobs), 1):
            found |= part
            log(f"  scanned {i}/{len(jobs)} parts of {train.name}")
    finally:
        if pool:
            pool.close()
    report = {"train": str(train), "train_tokens": n, "window": WINDOW, "every": EVERY, "files": {}}
    for path in heldout:
        mine = [h for f, _, h in docs if f == str(path)]
        shares = [float(np.mean([int(x) in found for x in h.tolist()])) for h in mine]
        report["files"][str(path)] = {
            "documents": len(mine), "leaked (half or more of the text in training)": sum(s >= 0.5 for s in shares),
            "documents with any matching window": sum(s > 0 for s in shares),
            "windows matching": round(float(np.mean(shares)) if shares else 0.0, 5)}
    report["leaked_total"] = sum(v["leaked (half or more of the text in training)"] for v in report["files"].values())
    report["seconds"] = round(time.time() - t0)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train", type=Path)
    ap.add_argument("heldout", type=Path, nargs="+")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    from ultron.core.tokenizer import UltronTokenizer
    meta = json.loads(a.train.with_suffix(".json").read_text())
    tok = UltronTokenizer.load(ROOT / "config/tokenizers/ultron-8192-micro_v1.json")
    if meta.get("tokenizer_fingerprint") != tok.fingerprint:
        raise SystemExit("the training file was made with another tokenizer")
    report = check(a.train, a.heldout, tok.special_id("<|bos|>"), a.procs)
    text = json.dumps(report, indent=2)
    print(text)
    if a.out:
        a.out.write_text(text)


if __name__ == "__main__":
    main()
