"""Make encyclopedia-lookup practice once, in parallel, and save it for prepare_chat.py.

  python scripts/make_knowledge_practice.py --n 16000 --out C:/ULTRON_DATA/shards/knowledge_practice.jsonl
"""
import argparse
import json
import sys
import time
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def part(job):
    seed, n = job
    from ultron.knowledge import encyclopedia
    from ultron.training.instruction_tuning import knowledge_tasks as K
    return [asdict(ex) for ex in K.train_examples(encyclopedia(), n, seed)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=16000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    start, each = time.time(), -(-args.n // args.workers)
    with Pool(args.workers) as pool:
        parts = pool.map(part, [(seed, each) for seed in range(args.workers)])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [ex for p in parts for ex in p][:args.n]
    with out.open("w", encoding="utf-8") as f:
        for ex in rows:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"{len(rows)} examples in {time.time() - start:.0f}s -> {out}")


if __name__ == "__main__":
    main()
