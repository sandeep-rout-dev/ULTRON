"""Join two prepared datasets into one, for one training run.

  python scripts/join_shards.py FIRST_DIR SECOND_DIR OUT_DIR

Both must be made with the same tokenizer (checked by its fingerprint) and be
complete (train.bin's size matches its .json). FIRST_DIR's train.bin is moved
into OUT_DIR (no copy, same drive) and SECOND_DIR's is appended to it, so the
join needs no extra disk. Training draws windows from the whole file, so the
two halves are mixed during training.

Held-out files: FIRST_DIR's keep their names; SECOND_DIR's get "_part2" added.
If the join is cut off, running it again finishes it.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

CHUNK = 64 << 20


def _meta(path: Path) -> dict:
    meta = json.loads(path.with_suffix(".json").read_text())
    if path.stat().st_size != 2 * meta["tokens"]:
        raise SystemExit(f"{path} is {path.stat().st_size:,} bytes but its .json says {meta['tokens']:,} tokens")
    return meta


def join(first: Path, second: Path, out: Path, log=print) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "join_state.json"
    target = out / "train.bin"
    if state_path.exists():                          # a join that was cut off: go back to its first half
        state = json.loads(state_path.read_text())
        if (out / "train.json").exists():
            log("already joined")
            return json.loads((out / "train.json").read_text())
        with target.open("r+b") as fh:
            fh.truncate(2 * state["first"]["tokens"])
    else:
        m1, m2 = _meta(first / "train.bin"), _meta(second / "train.bin")
        if m1.get("tokenizer_fingerprint") != m2.get("tokenizer_fingerprint"):
            raise SystemExit("the two datasets were made with different tokenizers")
        state = {"first": m1, "second": m2, "first_dir": str(first), "second_dir": str(second)}
        state_path.write_text(json.dumps(state, indent=2))
        (first / "train.bin").rename(target)
        (first / "train.json").unlink()
    m1, m2 = state["first"], state["second"]
    with target.open("ab") as dst, (second / "train.bin").open("rb") as src:
        shutil.copyfileobj(src, dst, CHUNK)
    if target.stat().st_size != 2 * (m1["tokens"] + m2["tokens"]):
        raise SystemExit(f"joined file has the wrong size: {target.stat().st_size:,} bytes")
    for f in first.glob("val_*"):
        f.rename(out / f.name)
    for f in second.glob("val_*"):
        shutil.copy2(f, out / f.name.replace(f.stem, f.stem + "_part2", 1))
    reports = {}
    for d, key in ((first, "part1"), (second, "part2")):
        r = d / "data_report.json"
        if r.exists():
            reports[key] = json.loads(r.read_text())
    (out / "data_report.json").write_text(json.dumps(
        {"joined": True, "train_tokens_total": m1["tokens"] + m2["tokens"], **reports}, indent=2))
    meta = {"tokens": m1["tokens"] + m2["tokens"], "docs": m1["docs"] + m2["docs"],
            "tokenizer_fingerprint": m1["tokenizer_fingerprint"], "split": "train",
            "mix": f"{m1.get('mix')} + {m2.get('mix')}",
            "parts": [{"mix": m.get("mix"), "tokens": m["tokens"], "docs": m["docs"]} for m in (m1, m2)]}
    (out / "train.json").write_text(json.dumps(meta, indent=2))   # written last: marks the join complete
    log(f"joined {m1['tokens'] / 1e6:,.1f}M + {m2['tokens'] / 1e6:,.1f}M = {meta['tokens'] / 1e6:,.1f}M tokens -> {out}")
    return meta


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    join(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
