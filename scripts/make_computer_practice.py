"""Make computer-control practice once, in parallel, and save it for prepare_chat.py.

Each example runs ULTRON's calls on a stand-in computer with the real tools, so this takes a while.

  python scripts/make_computer_practice.py --out C:/ULTRON_DATA/shards/computer_practice_v7.jsonl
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
    seed, scale = job
    from ultron.training.instruction_tuning import computer_tasks as C
    return [asdict(ex) for ex in C.train_examples(seed, scale)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    start = time.time()
    with Pool(args.workers) as pool:                     # each worker makes 1/workers of every task, from its own seed
        parts = pool.map(part, [(seed, 1 / args.workers) for seed in range(args.workers)])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [ex for p in parts for ex in p]
    with out.open("w", encoding="utf-8") as f:
        for ex in rows:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"{len(rows)} examples in {time.time() - start:.0f}s -> {out}")


if __name__ == "__main__":
    main()
