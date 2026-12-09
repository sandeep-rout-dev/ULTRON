"""Measure real training-step speed for different settings (same tokens per optimizer step).

  python scripts/benchmark_training.py --variants base,b16a2,b4a8,fused,t12
Each variant: 1 warm-up step + N timed optimizer steps of the micro model on real data.
Run it while no training is running, or the numbers are meaningless.
"""
import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.core.language_model import UltronLM, get_config  # noqa: E402
from ultron.training.datasets.loader import TokenShard  # noqa: E402

VARIANTS = {
    "base":  dict(batch=8, accum=4, fused=False, threads=16),
    "b16a2": dict(batch=16, accum=2, fused=False, threads=16),
    "b4a8":  dict(batch=4, accum=8, fused=False, threads=16),
    "fused": dict(batch=8, accum=4, fused=True, threads=16),
    "b16a2_fused": dict(batch=16, accum=2, fused=True, threads=16),
    "t12":   dict(batch=8, accum=4, fused=False, threads=12),
    "t8":    dict(batch=8, accum=4, fused=False, threads=8),
}


def run(v, shard, steps):
    torch.set_num_threads(v["threads"])
    torch.manual_seed(0)
    model = UltronLM(get_config("micro"))
    decay = [p for p in model.parameters() if p.dim() >= 2]
    nod = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nod, "weight_decay": 0.0}],
                            lr=1e-3, betas=(0.9, 0.95), fused=v["fused"] or None)
    amp = torch.autocast("cpu", dtype=torch.bfloat16)

    def step(i):
        for m in range(v["accum"]):
            x, y = shard.batch(v["batch"], 512, 1, i * v["accum"] + m)
            with amp:
                _, loss = model(x, y)
            (loss / v["accum"]).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    step(0)
    t = time.perf_counter()
    for i in range(1, steps + 1):
        step(i)
    dt = time.perf_counter() - t
    return round(v["batch"] * v["accum"] * 512 * steps / dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="base,b16a2,b4a8,fused,t12")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--data", default="C:/ULTRON_DATA/shards/micro_v1_450m/train.bin")
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    shard = TokenShard(args.data)
    res = {}
    for name in args.variants.split(","):
        res[name] = run(VARIANTS[name], shard, args.steps)
        print(f"{args.label} {name:<12} {res[name]:>6,} tokens/s", flush=True)
    out = ROOT / "documentation" / "benchmarks" / "training_speed.jsonl"
    with out.open("a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "label": args.label, **res}) + "\n")


if __name__ == "__main__":
    main()
