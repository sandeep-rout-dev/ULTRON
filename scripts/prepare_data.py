"""Build a pretraining dataset from a mix config.

  python scripts/prepare_data.py config/data/micro_mix.yaml

Steps for each source, streaming:
  read -> clean/filter -> exact dedup -> near-dup (MinHash) -> train/val split
  -> (optional) collect tokenizer-training sample -> tokenize -> append to shards
until the source's token budget is reached.

If the mix names a tokenizer that does not exist yet and `train_tokenizer` is
set, a sample of the cleaned text (proportional to the budgets) is collected
first and the tokenizer is trained on it.

Outputs in out_dir: train.bin (+ .json), val_<source>.bin (+ .json), data_report.json

A second build that is to be trained together with an earlier one can name it:

  prime:
    from: config/data/earlier_mix.yaml
    sources:
      codeparrot: {dedup: minhash, files: [0, 6]}
      fineweb_edu: {dedup: exact, files: [0, 7]}

Every document in those files is then cleaned (with the earlier build's
settings) and remembered by the de-duplicators first (nothing is written), so
this build skips their copies. "exact" only catches identical copies, but is
much faster. `files` must name exactly the files the earlier build read: the
registry may list more by now, and remembering this build's own files would
throw them all away.
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.core.tokenizer import UltronTokenizer  # noqa: E402
from ultron.training.datasets.registry import REGISTRY, iter_documents, pick_files  # noqa: E402
from ultron.training.preprocessing.clean import CleanConfig, Cleaner  # noqa: E402
from ultron.training.preprocessing.dedup import ExactDeduper, MinHashDeduper  # noqa: E402
from ultron.training.preprocessing.shards import ParallelEncoder, ShardWriter, split_of  # noqa: E402

DATA_ROOT = Path("C:/ULTRON_DATA/datasets")


def clean_stream(name, spec, exact, minhash, stats):
    src = REGISTRY[name]
    cleaner = Cleaner(CleanConfig(**spec.get("clean", {})))
    cleaner.stats = stats  # shared, so counts survive when the source stops at its budget
    use_minhash = spec.get("dedup", "exact") == "minhash"
    for raw in iter_documents(src, DATA_ROOT, pick_files(src, spec.get("files"))):
        text = cleaner(raw)
        if text is None:
            continue
        if exact.is_duplicate(text):
            stats["exact_duplicates"] += 1
            continue
        if use_minhash and minhash.is_duplicate(text):
            stats["near_duplicates"] += 1
            continue
        yield text


def train_tokenizer(cfg, tok_path: Path, log):
    budgets = {n: s["train_tokens"] for n, s in cfg["sources"].items()}
    total = sum(budgets.values())
    sample_bytes = cfg.get("tokenizer_sample_mb", 30) * 1e6
    texts = []
    for name, spec in cfg["sources"].items():
        want = sample_bytes * budgets[name] / total
        got, stats = 0, Counter()
        for t in clean_stream(name, spec, ExactDeduper(), MinHashDeduper(), stats):
            texts.append(t)
            got += len(t.encode())
            if got >= want:
                break
        log(f"tokenizer sample: {name} {got / 1e6:.1f} MB")
    tok = UltronTokenizer.train(texts, vocab_size=cfg["vocab_size"], name=tok_path.stem,
                                metadata={"trained_for_mix": cfg["name"], "sample_mb": cfg.get("tokenizer_sample_mb", 30)},
                                log=log)
    tok.save(tok_path)
    log(f"tokenizer saved: {tok_path} (fingerprint {tok.fingerprint})")
    return tok


def prime_dedupers(cfg, exact, minhash, log) -> dict:
    """Remember the documents an earlier build read, so this one skips their copies."""
    prime = cfg.get("prime")
    if not prime:
        return {}
    earlier_path = Path(prime["from"])
    earlier = yaml.safe_load((earlier_path if earlier_path.is_absolute() else ROOT / earlier_path)
                             .read_text(encoding="utf-8-sig"))
    done = {}
    for name, want in prime["sources"].items():
        how = want.get("dedup")
        if how not in ("exact", "minhash") or "files" not in want:
            raise SystemExit(f"prime: {name} needs dedup ('exact' or 'minhash') and the files the earlier build read")
        spec = {**earlier["sources"][name], "dedup": how, "files": want["files"]}
        t0, stats, n = time.time(), Counter(), 0
        for _ in clean_stream(name, spec, exact, minhash, stats):
            n += 1
        done[name] = {"how": how, "files": want["files"], "documents_remembered": n, "copies_within": stats["exact_duplicates"]
                      + stats["near_duplicates"], "seconds": round(time.time() - t0)}
        log(f"remembered {n:,} documents of {name} from {prime['from']} ({how}, {time.time() - t0:,.0f}s)")
    return done


def main():
    cfg = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8-sig"))  # tolerate a BOM (Notepad, PowerShell)
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    log_fh = (out / "prepare.log").open("a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_fh.write(line + "\n")
        log_fh.flush()

    tok_path = ROOT / cfg["tokenizer"]
    if not tok_path.exists():
        if not cfg.get("train_tokenizer"):
            raise SystemExit(f"tokenizer {tok_path} missing and train_tokenizer is not set")
        tok = train_tokenizer(cfg, tok_path, log)
    else:
        tok = UltronTokenizer.load(tok_path)
    if tok.vocab_size > 65535:
        raise SystemExit("uint16 shards need vocab < 65,536")

    val_permille = int(cfg.get("val_fraction", 0.005) * 1000)
    val_cap = cfg.get("val_max_tokens_per_source", 1_000_000)
    exact, minhash = ExactDeduper(), MinHashDeduper()   # shared across sources: no cross-source copies
    primed = prime_dedupers(cfg, exact, minhash, log)
    train_w = ShardWriter(out / "train.bin")
    encoder = ParallelEncoder(str(tok_path), workers=cfg.get("workers", 8))
    report = {"mix": cfg["name"], "tokenizer": str(tok_path), "tokenizer_fingerprint": tok.fingerprint,
              "sources": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    if primed:
        report["primed_from"] = {"mix": cfg["prime"]["from"], "sources": primed}
    t_all = time.time()
    try:
        for name, spec in cfg["sources"].items():
            budget = spec["train_tokens"]
            src = REGISTRY[name]
            stats = Counter()
            val_w = ShardWriter(out / f"val_{name}.bin")
            t0 = time.time()
            train_tokens = 0
            docs = ((split_of(t, val_permille), t) for t in clean_stream(name, spec, exact, minhash, stats))
            for split, arr in encoder.encode_stream(docs):
                if split == "val":                       # beyond the cap they are dropped, never trained on
                    if val_w.tokens < val_cap:
                        val_w.write(arr)
                    else:
                        stats["val_docs_dropped"] += 1
                else:
                    train_w.write(arr)
                    train_tokens += len(arr)
                    stats["train_docs"] += 1
                if train_tokens >= budget:
                    break
                if stats["train_docs"] and stats["train_docs"] % 20000 == 0:
                    log(f"  {name}: {train_tokens / 1e6:,.1f}M / {budget / 1e6:,.0f}M tokens "
                        f"({train_tokens / max(1, time.time() - t0) / 1e3:,.0f}k tok/s)")
            val_w.close({"source": name, "tokenizer_fingerprint": tok.fingerprint, "split": "val"})
            report["sources"][name] = {
                "license": src.license, "llm_generated": src.llm_generated, "budget_tokens": budget,
                "files": [u.rsplit("/", 1)[-1] for u in pick_files(src, spec.get("files"))],
                "train_tokens": train_tokens, "val_tokens": val_w.tokens, "val_docs": val_w.docs,
                "seconds": round(time.time() - t0), "budget_reached": train_tokens >= budget,
                "filter_stats": dict(stats)}
            log(f"{name}: train {train_tokens / 1e6:,.1f}M tokens, val {val_w.tokens / 1e6:,.2f}M tokens, "
                f"{dict(stats)}")
    finally:
        encoder.close()
        train_w.close({"tokenizer_fingerprint": tok.fingerprint, "split": "train", "mix": cfg["name"]})
    report["train_tokens_total"] = train_w.tokens
    report["seconds"] = round(time.time() - t_all)
    (out / "data_report.json").write_text(json.dumps(report, indent=2))
    log(f"done: {train_w.tokens / 1e6:,.1f}M train tokens in {report['seconds']}s -> {out}")


if __name__ == "__main__":
    main()
