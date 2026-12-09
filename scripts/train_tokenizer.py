"""Train an ULTRON BPE tokenizer.

  python scripts/train_tokenizer.py --vocab-size 8192
  python scripts/train_tokenizer.py --vocab-size 4096,8192,16384
"""
import argparse
import json
import time
from pathlib import Path

from ultron.core.tokenizer import UltronTokenizer

ROOT = Path(__file__).resolve().parents[1]


def read_docs(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)["text"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="C:/ULTRON_DATA/datasets/tokenizer_dev/train.jsonl")
    ap.add_argument("--vocab-size", default="8192", help="one size or a comma-separated list")
    ap.add_argument("--name", default="ultron-dev")
    ap.add_argument("--out-dir", default=str(ROOT / "config" / "tokenizers"))
    args = ap.parse_args()
    corpus = Path(args.corpus)
    manifest = corpus.parent / "manifest.json"
    meta = {"corpus": corpus.as_posix(),
            "corpus_manifest": json.loads(manifest.read_text()) if manifest.exists() else None}

    for vs in (int(v) for v in args.vocab_size.split(",")):
        t = time.perf_counter()
        tok = UltronTokenizer.train(read_docs(corpus), vocab_size=vs, name=f"{args.name}-{vs}",
                                    metadata={**meta, "requested_vocab_size": vs})
        secs = time.perf_counter() - t
        tok.metadata["train_seconds"] = round(secs, 1)
        out = Path(args.out_dir) / f"{args.name}-{vs}.json"
        tok.save(out)
        print(f"saved {out}  vocab={tok.vocab_size}  fingerprint={tok.fingerprint}  {secs:.1f}s")


if __name__ == "__main__":
    main()
