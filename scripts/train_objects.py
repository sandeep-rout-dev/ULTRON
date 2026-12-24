"""Train ULTRON's own network for naming objects (Phase 11, part 5), from random weights.

Practice: the Open Images practice photos (scripts/get_object_pictures.py), changed a little each time. Everything is chosen
on the choosing photos; the frozen test is only used to leave near copies of its photos out. Progress is saved after every
round; the same command goes on from there after a shutdown.

  python scripts/train_objects.py --out C:/ULTRON_DATA/models/objects/v1.pt
  ... --trial 40     (measure the speed, save nothing)
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from scripts.train_text_reader import save  # noqa: E402
from ultron.paths import DATA  # noqa: E402
from ultron.vision.objects import THINGS, ObjectNet, as_input, limit, views  # noqa: E402
from ultron.vision.objects import practice as P  # noqa: E402

HOME = DATA / "datasets" / "open_images"


def mixed(x: torch.Tensor, y: torch.Tensor, r: random.Random) -> tuple[torch.Tensor, torch.Tensor]:
    """Half the batches: each photo blended with another, or with a piece of another pasted in; the answer is shared likewise."""
    if r.random() < 0.5:
        return x, y
    other = torch.randperm(len(x))
    part = r.betavariate(0.4, 0.4) if r.random() < 0.5 else None
    if part is not None:
        return x * part + x[other] * (1 - part), y * part + y[other] * (1 - part)
    n, side = x.shape[-1], math.sqrt(1 - r.betavariate(1, 1))
    a, i, j = round(n * side), r.randrange(n), r.randrange(n)
    i0, i1, j0, j1 = max(0, i - a // 2), min(n, i + a // 2), max(0, j - a // 2), min(n, j + a // 2)
    x = x.clone()
    x[:, :, i0:i1, j0:j1] = x[other][:, :, i0:i1, j0:j1]
    part = 1 - (i1 - i0) * (j1 - j0) / n ** 2
    return x, y * part + y[other] * (1 - part)


@torch.inference_mode()
def chances(net: ObjectNet, pictures: list[np.ndarray], size: int, bf16: bool) -> np.ndarray:
    """As ObjectNamer.chances, many at a time."""
    net.eval()
    out = []
    for i in range(0, len(pictures), 32):
        some = pictures[i:i + 32]
        x = as_input(np.concatenate([views(p, size) for p in some]))
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            said = net(torch.cat([x, x.flip(3)]))
        out.append(said.float().softmax(1).reshape(2, len(some), 3, -1).mean((0, 2)).numpy())
    return np.concatenate(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--rounds", type=int, default=90)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--width", type=int, default=48)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--rate", type=float, default=2e-3)
    ap.add_argument("--skip", type=float, default=0.1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--trial", type=int, default=0)
    args = ap.parse_args(argv)
    if not args.trial:
        out = Path(args.out).resolve()
        if out.suffix != ".pt":
            raise SystemExit("Say with --out where the network goes; the name has to end in .pt.")
        if out.exists():
            raise SystemExit(f"{out} is finished already. Move it away to train again.")
        out.parent.mkdir(parents=True, exist_ok=True)
        part, log = out.with_suffix(".part"), out.with_name(out.stem + "_log.jsonl")
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)       # below normal: the laptop stays usable
    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    pictures, things, left_out = P.practice(HOME)
    choose, choose_things = P.load(HOME, "validation")
    blocks = (2, 2, 2, 2)
    net = ObjectNet(args.width, blocks, args.skip).to(memory_format=torch.channels_last)
    smooth = ObjectNet(args.width, blocks)                                  # a running average of the network; this one is used
    smooth.load_state_dict(net.state_dict())
    smooth.to(memory_format=torch.channels_last)
    plain = [p for p in net.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": [p for p in net.parameters() if p.ndim > 1], "weight_decay": 0.05}, {"params": plain, "weight_decay": 0.0}], lr=args.rate)
    per = len(pictures) // args.batch
    steps, warm = args.rounds * per, 3 * per

    def rate(step: int) -> float:
        return step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, steps - warm))) + 1e-3
    run = {k: getattr(args, k) for k in ("rounds", "batch", "width", "size", "rate", "skip")} | {"practice": len(pictures), "left_out": left_out}
    print(f"{sum(p.numel() for p in net.parameters()):,} parameters from random weights; {len(pictures)} practice photos, {left_out} near copies left out", flush=True)
    first, before = 0, 0.0
    if not args.trial and part.exists():
        p = torch.load(part, weights_only=True)
        if p["run"] != run:
            raise SystemExit(f"{part} belongs to a run with other settings. Move it away to start afresh.")
        net.load_state_dict(p["net"])
        smooth.load_state_dict(p["smooth"])
        opt.load_state_dict(p["opt"])
        first, before = p["round"], p["seconds"]
        print(f"going on after round {first}", flush=True)
    start, step = time.time() - before, first * per
    with ThreadPoolExecutor(6) as pool:
        for n in range(first, args.rounds):
            r = random.Random(f"objects-{n}")
            torch.manual_seed(n)
            order = r.sample(range(len(pictures)), len(pictures))
            batches = [order[k * args.batch:(k + 1) * args.batch] for k in range(per)]

            def make(ids: list[int]) -> tuple[np.ndarray, list[int]]:
                return np.stack([P.changed(pictures[i], args.size, random.Random(f"{n}-{i}")) for i in ids]), ids
            net.train()
            total, waiting, begun = 0.0, [pool.submit(make, b) for b in batches[:12]], time.time()
            for k in range(per):
                x, ids = waiting.pop(0).result()
                if k + 12 < per:
                    waiting.append(pool.submit(make, batches[k + 12]))
                y = torch.nn.functional.one_hot(torch.from_numpy(things[ids]), len(THINGS)).float() * 0.9 + 0.1 / len(THINGS)
                x, y = mixed(as_input(x), y, r)
                for g in opt.param_groups:
                    g["lr"] = args.rate * rate(step)
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=args.bf16):
                    said = net(x.contiguous(memory_format=torch.channels_last))
                loss = torch.nn.functional.cross_entropy(said.float(), y)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
                step += 1
                keep = min(0.998, (1 + step) / (10 + step))
                with torch.no_grad():
                    for a, b in zip(smooth.state_dict().values(), net.state_dict().values()):
                        a.lerp_(b, 1 - keep) if a.is_floating_point() else a.copy_(b)
                total += loss.item()
                if args.trial and k == 9:
                    begun = time.time()
                if args.trial and k + 1 == args.trial:
                    each = (time.time() - begun) / (args.trial - 10)
                    print(f"{each:.3f} s a step -> {steps:,} steps take {each * steps / 3600:.1f} hours")
                    pool.shutdown(cancel_futures=True)
                    return
            seconds = time.time() - start
            save(torch, {"run": run, "round": n + 1, "seconds": seconds, "net": net.state_dict(), "smooth": smooth.state_dict(), "opt": opt.state_dict()}, part)
            line = {"round": n + 1, "loss": round(total / per, 4), "seconds": round(seconds)}
            if (n + 1) % 5 == 0 or n + 1 == args.rounds:
                line["choosing"] = round(100 * float((chances(smooth, choose, args.size, args.bf16).argmax(1) == choose_things).mean()), 1)
            print(line, flush=True)
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(line) + "\n")
    # which size to look at pictures with, and when to say "not sure": both on the choosing photos
    found = {s: chances(smooth, choose, s, args.bf16) for s in (args.size, args.size * 5 // 4 // 8 * 8, args.size * 3 // 2 // 8 * 8)}
    score = {s: float((c.argmax(1) == choose_things).mean()) for s, c in found.items()}
    size = max(score, key=score.get)
    least = limit(found[size], choose_things)
    save(torch, {"state": smooth.state_dict(), "width": args.width, "blocks": list(blocks), "size": size, "least": least, "things": list(THINGS)}, out)
    out.with_name(out.stem + "_report.json").write_text(json.dumps({**run, "parameters": sum(p.numel() for p in net.parameters()), "hours": round((time.time() - start) / 3600, 2),
        "choosing_by_size": {s: round(100 * v, 1) for s, v in score.items()}, "size_used": size, "not_sure_below": least}, indent=1), encoding="utf-8")
    part.unlink(missing_ok=True)
    print("saved", out, score, "not sure below", least)


if __name__ == "__main__":
    main()
