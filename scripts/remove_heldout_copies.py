"""Remove from a training file every document that holds most of a held-out document.

  python scripts/remove_heldout_copies.py SRC_DIR OUT_DIR HELDOUT_BIN [HELDOUT_BIN ...] [--procs 12]

scripts/check_heldout_leak.py found held-out documents whose text is mostly in training: near-copies with a few
changed lines (forked code, the same page crawled twice, a cleaner that changed between builds), which the
train/held-out split by exact text and the near-copy check let through.

A held-out document is cut into 32-token windows every 64 tokens. A training document is removed when it holds
at least half of some held-out document's windows (and at least two). Windows found more than 1,000 times in
training are boilerplate (licence headers, navigation text) and count for nothing on their own.

SRC_DIR's train.bin is read; OUT_DIR gets the new train.bin, SRC_DIR's held-out files and reports, and
removed_copies.json. SRC_DIR is left as it was.

  python scripts/remove_heldout_copies.py --in-place DIR HELDOUT_BIN [...]

needs no free disk: each removed document's tokens are overwritten with tokens moved from the end of the file,
then the file is shortened. Kept text is unchanged, only moved; a few documents end up split into pieces, which
training does not mind (its windows start anywhere). The plan is saved first, and nothing at the end is changed
before the shortening, so a run that is cut off is finished by running it again.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("check_heldout_leak", Path(__file__).with_name("check_heldout_leak.py"))
leak = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(leak)

BOILERPLATE = 1000


def _hits(args):
    """Positions and hashes of windows that are probes, and the positions of <|bos|>, in [start, stop)."""
    path, start, stop, probes, bos, chunk = args
    data = np.memmap(path, dtype=np.uint16, mode="r")
    pos, hashes, starts = [], [], []
    for s in range(start, stop, chunk):
        part = np.asarray(data[s:min(stop + leak.WINDOW - 1, s + chunk + leak.WINDOW - 1, len(data))])
        starts.append(np.flatnonzero(part[:min(chunk, stop - s)] == bos) + s)
        h = leak.window_hashes(part)[:min(chunk, stop - s)]
        idx = np.clip(np.searchsorted(probes, h), 0, len(probes) - 1)
        m = np.flatnonzero(probes[idx] == h)
        pos.append(m + s)
        hashes.append(h[m])
    return np.concatenate(pos), np.concatenate(hashes), np.concatenate(starts)


def find_copies(train: Path, heldout: list[Path], bos: int, procs: int = 12, chunk: int = leak.CHUNK,
                log=print) -> tuple[np.ndarray, np.ndarray, dict]:
    """(document start positions, sorted indices of documents to remove, counts)."""
    docs = [d for d in leak.probes_of(heldout, bos) if len(d[2]) >= 2]
    owners = defaultdict(list)                  # window hash -> held-out documents that have it
    for k, (_, _, h) in enumerate(docs):
        for x in set(h.tolist()):
            owners[x].append(k)
    probes = np.array(sorted(owners), dtype=np.uint64)
    n = len(np.memmap(train, dtype=np.uint16, mode="r"))
    step = -(-n // (procs * 4))
    jobs = [(str(train), s, min(s + step, n), probes, bos, chunk) for s in range(0, n, step)]
    pos, hashes, starts = [], [], []
    pool = Pool(procs) if procs > 1 else None
    try:
        for i, (p, h, b) in enumerate(pool.imap(_hits, jobs) if pool else map(_hits, jobs), 1):
            pos.append(p), hashes.append(h), starts.append(b)
            log(f"  scanned {i}/{len(jobs)} parts")
    finally:
        if pool:
            pool.close()
    pos, hashes, starts = np.concatenate(pos), np.concatenate(hashes), np.concatenate(starts)
    common = Counter(hashes.tolist())
    keep = np.array([common[x] <= BOILERPLATE for x in hashes.tolist()], dtype=bool)
    doc_of = np.searchsorted(starts, pos[keep], side="right") - 1
    pairs = set(zip(doc_of.tolist(), hashes[keep].tolist()))
    held = Counter()                            # (training document, held-out document) -> windows shared
    for t, x in pairs:
        for k in owners[x]:
            held[(t, k)] += 1
    remove = set()
    leaked = set()
    for (t, k), c in held.items():
        if c >= max(2, len(docs[k][2]) / 2):
            remove.add(t)
            leaked.add(k)
    counts = {"heldout_documents_checked": len(docs), "heldout_documents_with_copies": len(leaked),
              "training_documents": int(len(starts)), "training_documents_removed": len(remove),
              "boilerplate_windows_ignored": int(sum(1 for v in common.values() if v > BOILERPLATE))}
    return starts, np.array(sorted(remove), dtype=np.int64), counts


def write_without(src: Path, dst: Path, starts: np.ndarray, remove: np.ndarray) -> tuple[int, int]:
    """Copy src to dst leaving out the documents in `remove`. Returns (tokens, tokens removed)."""
    data = np.memmap(src, dtype=np.uint16, mode="r")
    ends = np.append(starts[1:], len(data))
    cut = 0
    with dst.open("wb") as out:
        prev = 0
        for d in remove.tolist():
            np.asarray(data[prev:starts[d]]).tofile(out)
            cut += int(ends[d] - starts[d])
            prev = int(ends[d])
        for s in range(prev, len(data), 1 << 26):
            np.asarray(data[s:min(s + (1 << 26), len(data))]).tofile(out)
    return len(data) - cut, cut


def holes_of(starts: np.ndarray, remove: np.ndarray, n: int) -> list:
    """[(start, end)] token spans of the documents to remove, in order."""
    ends = np.append(starts[1:], n)
    return [(int(starts[d]), int(ends[d])) for d in remove.tolist()]


def fill_plan(holes: list, n: int) -> tuple[int, list]:
    """(new length, [(hole start, source start, length)]): kept tokens past the new end fill the holes before it."""
    new_n = n - sum(e - s for s, e in holes)
    inside = [(s, min(e, new_n)) for s, e in holes if s < new_n]          # what must be filled
    after = [(max(s, new_n), e) for s, e in holes if e > new_n]           # removed tokens past the end: skipped
    src, src_pos, moves = [], new_n, []
    for s, e in after + [(n, n)]:
        if src_pos < s:
            src.append((src_pos, s))
        src_pos = max(src_pos, e)
    for hs, he in inside:
        need = he - hs
        while need:
            a, b = src[0]
            take = min(need, b - a)
            moves.append((he - need, a, take))
            need -= take
            src[0] = (a + take, b)
            if src[0][0] == b:
                src.pop(0)
    assert not src, "kept tokens left over past the new end"
    return new_n, moves


def remove_in_place(path: Path, holes: list) -> tuple[int, int]:
    """Overwrite the removed documents with kept tokens from the end, then shorten. Returns (tokens, removed)."""
    n = path.stat().st_size // 2
    new_n, moves = fill_plan(holes, n)
    with path.open("r+b") as fh:
        for dst, src, length in moves:
            fh.seek(2 * src)
            buf = fh.read(2 * length)
            fh.seek(2 * dst)
            fh.write(buf)
        fh.flush()
        fh.truncate(2 * new_n)
    return new_n, n - new_n


def main_in_place(a):
    from ultron.core.tokenizer import UltronTokenizer
    meta_path, train = a.out / "train.json", a.out / "train.bin"
    meta = json.loads(meta_path.read_text())
    plan_path = a.out / "removal_plan.json"
    if "heldout_copies_removed" in meta:
        raise SystemExit("already done")
    tok = UltronTokenizer.load(ROOT / "config/tokenizers/ultron-8192-micro_v1.json")
    if meta.get("tokenizer_fingerprint") != tok.fingerprint:
        raise SystemExit("the training file was made with another tokenizer")
    t0 = time.time()
    if plan_path.exists() and json.loads(plan_path.read_text()).get("tokens_before") == meta["tokens"]:
        plan = json.loads(plan_path.read_text())                            # a run that was cut off
    else:
        starts_all, remove, counts = find_copies(train, a.heldout, tok.special_id("<|bos|>"), a.procs)
        if len(starts_all) != meta["docs"]:
            raise SystemExit(f"found {len(starts_all):,} documents, train.json says {meta['docs']:,}")
        plan = {**counts, "tokens_before": meta["tokens"], "docs_before": meta["docs"],
                "holes": holes_of(starts_all, remove, meta["tokens"])}
        plan_path.write_text(json.dumps(plan))
    holes = [tuple(h) for h in plan["holes"]]
    if train.stat().st_size != 2 * plan["tokens_before"]:
        new_n, _ = fill_plan(holes, plan["tokens_before"])
        if train.stat().st_size != 2 * new_n:
            raise SystemExit("train.bin is neither its old nor its new size; it cannot be finished safely")
        tokens, cut = new_n, plan["tokens_before"] - new_n                  # shortened already; only the json is left
    else:
        tokens, cut = remove_in_place(train, holes)
    report = {k: v for k, v in plan.items() if k != "holes"}
    report.update({"tokens_removed": cut, "tokens_left": tokens, "in_place": True,
                   "heldout_files": [str(p) for p in a.heldout], "seconds": round(time.time() - t0)})
    (a.out / "removed_copies.json").write_text(json.dumps(report, indent=2))
    meta_path.write_text(json.dumps({**meta, "tokens": tokens, "docs": meta["docs"] - len(holes),
                                     "heldout_copies_removed": {"documents": len(holes), "tokens": cut}}, indent=2))
    plan_path.unlink()
    print(json.dumps(report, indent=2))


def main():
    if "--in-place" in sys.argv:
        ap = argparse.ArgumentParser()
        ap.add_argument("--in-place", dest="out", type=Path, required=True)
        ap.add_argument("heldout", type=Path, nargs="+")
        ap.add_argument("--procs", type=int, default=12)
        return main_in_place(ap.parse_args())
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("heldout", type=Path, nargs="+")
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    from ultron.core.tokenizer import UltronTokenizer
    meta = json.loads((a.src / "train.json").read_text())
    tok = UltronTokenizer.load(ROOT / "config/tokenizers/ultron-8192-micro_v1.json")
    if meta.get("tokenizer_fingerprint") != tok.fingerprint:
        raise SystemExit("the training file was made with another tokenizer")
    t0 = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    starts, remove, counts = find_copies(a.src / "train.bin", a.heldout, tok.special_id("<|bos|>"), a.procs)
    print(json.dumps(counts), flush=True)
    if len(starts) != meta["docs"]:
        raise SystemExit(f"found {len(starts):,} documents, train.json says {meta['docs']:,}")
    (a.out / "removal_plan.json").write_text(json.dumps({**counts, "remove": remove.tolist()}))  # kept if space stops it
    need = 2 * meta["tokens"] + (3 << 30)
    free = shutil.disk_usage(a.out).free
    if free < need:
        raise SystemExit(f"not enough disk: the new file needs {need / 2**30:,.1f} GB with 3 GB to spare, "
                         f"{free / 2**30:,.1f} GB is free")
    tokens, cut = write_without(a.src / "train.bin", a.out / "train.bin", starts, remove)
    if (a.out / "train.bin").stat().st_size != 2 * tokens:
        raise SystemExit("the new file has the wrong size")
    for f in a.src.iterdir():
        if f.name.startswith("val_") or f.name in ("data_report.json", "join_state.json"):
            shutil.copy2(f, a.out / f.name)
    report = {**counts, "tokens_removed": cut, "tokens_left": tokens, "heldout_files": [str(p) for p in a.heldout],
              "seconds": round(time.time() - t0)}
    (a.out / "removed_copies.json").write_text(json.dumps(report, indent=2))
    (a.out / "train.json").write_text(json.dumps(
        {**meta, "tokens": tokens, "docs": meta["docs"] - len(remove),
         "heldout_copies_removed": {"documents": len(remove), "tokens": cut}}, indent=2))   # last: marks it complete
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
