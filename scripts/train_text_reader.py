"""Train ULTRON's own text reader from random weights (Phase 11, part 4).

Practice lines are drawn on this computer while it trains (ultron/vision/text_reader/practice.py), so no line is seen twice.
The frozen tests' fonts and articles are never used. Progress is saved every 500 steps; the same command goes on from
there after a shutdown.

Usage: python scripts/train_text_reader.py [--steps 20000] [--trial 60]      (--trial: measure the speed, save nothing)
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def draw(batches: mp.Queue, number: int, seed: int, size: int, which: str = "practice") -> None:
    """A helper process: draws lines for ever, similar widths together."""
    os.environ["QT_QPA_PLATFORM"] = "windows"
    import cv2
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from ultron.vision.text_reader import practice as P
    cv2.setNumThreads(1)
    app = QApplication([])  # noqa: F841
    r = random.Random(f"{seed}-{number}")
    words = P.Words(r, P.sentences(which))
    while True:
        lines = sorted((P.practice_line(r, words) for _ in range(size * 6)), key=lambda a: a[0].shape[1])
        groups = [lines[i:i + size] for i in range(0, len(lines), size)]
        r.shuffle(groups)
        for g in groups:
            x = np.zeros((size, 1, 32, (g[-1][0].shape[1] + 15) // 16 * 16), np.float16)
            for k, (line, _) in enumerate(g):
                x[k, 0, :, :line.shape[1]] = line
            while True:
                try:
                    batches.put((x, [line.shape[1] for line, _ in g], [text for _, text in g]), timeout=5)
                    break
                except queue.Full:
                    if not mp.parent_process().is_alive():             # the trainer was stopped: don't stay behind
                        os._exit(0)


def helpers(n: int, seed: int, size: int, which: str = "practice"):
    batches = mp.Queue(maxsize=24)
    some = [mp.Process(target=draw, args=(batches, i, seed, size, which), daemon=True) for i in range(n)]
    for p in some:
        p.start()
    return batches, some


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--width", type=int, default=192)
    ap.add_argument("--rate", type=float, default=1.5e-3)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--helpers", type=int, default=4)
    ap.add_argument("--out", default="")
    ap.add_argument("--trial", type=int, default=0)
    args = ap.parse_args()
    import torch

    from ultron.paths import TEXT_READER
    from ultron.vision.scoring import changes, plain
    from ultron.vision.text_reader import CHARS, OwnReader, ReaderNet
    sys.stdout.reconfigure(encoding="utf-8")
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    code = {c: i + 1 for i, c in enumerate(CHARS)}
    net = ReaderNet(args.width)
    opt = torch.optim.AdamW(net.parameters(), lr=args.rate, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.rate, total_steps=args.steps, pct_start=0.05)
    lossf = torch.nn.CTCLoss(zero_infinity=True)
    print(f"{sum(p.numel() for p in net.parameters()):,} parameters, random weights", flush=True)

    out = Path(args.out) if args.out else TEXT_READER
    part, log = out.with_suffix(".part"), out.parent / "train_log.jsonl"
    run = {k: v for k, v in vars(args).items() if k in ("steps", "batch", "width", "rate")}
    first, before = 0, 0.0
    if part.exists() and not args.trial:
        p = torch.load(part, weights_only=True)
        if p["run"] != run:
            raise SystemExit(f"{part} belongs to a run with other settings. Delete it to start afresh.")
        net.load_state_dict(p["net"])
        opt.load_state_dict(p["opt"])
        sched.load_state_dict(p["sched"])
        first, before = p["step"], p["seconds"]
        print(f"going on from step {first}", flush=True)
    batches, some = helpers(args.helpers, 1000 + first, args.batch)         # new lines after a restart, never the old ones again
    checking, checkers = helpers(1, 5, args.batch, "choose")
    kept = [checking.get() for _ in range(12)]                             # the same lines every time, from articles kept out of practice
    for p in checkers:
        p.terminate()

    def check() -> float:
        wrong = written = 0
        reader = OwnReader(net)
        for x, wide, texts in kept:
            for said, text in zip(reader.read_lines([x[k, 0, :, :w].astype("float32") for k, w in enumerate(wide)]), texts):
                wrong, written = wrong + changes(plain(said), plain(text)), written + len(plain(text))
        net.train()
        return round(100 * wrong / written, 2)
    batches.get()
    net.train()
    start, waited, total, n = time.time() - before, 0.0, 0.0, 0
    last = args.trial or args.steps
    trial_from = None
    for step in range(first + 1, last + 1):
        if args.trial and step == 11:
            trial_from, waited = time.time(), 0.0                          # leave the slow start out
        t = time.time()
        x, wide, texts = batches.get()
        waited += time.time() - t
        with torch.autocast("cpu", dtype=torch.bfloat16):
            said = net(torch.from_numpy(x).float())
        said = said.float().log_softmax(2).transpose(0, 1)
        labels = [[code[c] for c in t] for t in texts]
        loss = lossf(said, torch.tensor([c for a in labels for c in a]), torch.tensor([(w + 1) // 2 for w in wide]), torch.tensor([len(a) for a in labels]))
        opt.zero_grad()
        loss.backward()
        size = torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        if torch.isfinite(size):
            opt.step()
        sched.step()
        total, n = total + loss.item(), n + 1
        if args.trial:
            continue
        if step % 100 == 0:
            print(f"step {step}/{args.steps} loss {total / n:.4f} {time.time() - start:.0f}s waited {waited:.0f}s", flush=True)
            total, n, waited = 0.0, 0, 0.0
        if step % 500 == 0 or step == args.steps:
            out.parent.mkdir(parents=True, exist_ok=True)
            seconds = time.time() - start
            new = part.with_suffix(".new")
            torch.save({"run": run, "step": step, "seconds": seconds, "net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict()}, new)
            new.replace(part)
            if step % 1000 == 0 or step == args.steps:
                wrong = check()
                print(f"   kept lines: {wrong}% of characters wrong", flush=True)
                with log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": step, "kept_lines_percent": wrong, "seconds": round(seconds)}) + "\n")
    if args.trial:
        each = (time.time() - trial_from) / (last - 10)
        print(f"{each:.3f} s a step ({waited / (last - 10):.3f} s of it waiting for lines) -> {args.steps:,} steps take {each * args.steps / 3600:.1f} hours")
    else:
        torch.save({"state": net.state_dict(), "width": args.width, "chars": CHARS}, out)
        (out.parent / "train_report.json").write_text(json.dumps({**run, "parameters": sum(p.numel() for p in net.parameters()), "lines": args.steps * args.batch,
                                                                  "hours": round((time.time() - start) / 3600, 2), "kept_lines_percent": check()}, indent=1), encoding="utf-8")
        part.unlink(missing_ok=True)
        print("saved", out)
    for p in some:
        p.terminate()


if __name__ == "__main__":
    main()
