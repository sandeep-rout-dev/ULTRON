"""Train ULTRON's own text reader (Phase 11, part 4), from random weights or on from a reader it trained before.

Practice lines are drawn on this computer while it trains, so no line is seen twice: photos and screens
(ultron/vision/text_reader/practice.py) and pieces of windows as real programs draw them (practice_windows.py). The frozen
tests' fonts and articles are never used. Progress is saved every 500 steps; the same command goes on from there after a
shutdown. The reader in use is never written over: a new one stands beside it until it has been scored.

Usage: python scripts/train_text_reader.py --start C:/ULTRON_DATA/models/text_reader/best.pt --out C:/ULTRON_DATA/models/text_reader/v2.pt
       ... --trial 60      (measure the speed, save nothing)
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import multiprocessing as mp
import os
import queue
import random
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TEXT, NARROW = {"photo": 18, "screen": 8, "windows": 30}, {"nothing": 4, "sign": 4}        # lines of each kind in a batch of 64
LEAST = 30                          # a line counts as at least this many letters, or one icon would weigh as much as ten sentences
KEPT = {"photo": 10, "screen": 6, "windows": 12, "nothing": 4, "sign": 4}                   # batches kept to measure with


def draw(batches: mp.Queue, number: int, seed: int, shares: dict, which: str, most: int) -> None:
    """A helper process: draws lines for ever. Text of like width comes together; the narrow kinds are spread over all batches."""
    os.environ["QT_QPA_PLATFORM"] = "windows"
    threading.Thread(target=lambda: (mp.parent_process().join(), os._exit(0)), daemon=True).start()         # the trainer was stopped: don't stay behind
    import ctypes

    import cv2
    import numpy as np
    from PySide6.QtWidgets import QApplication

    from ultron.vision.text_reader import practice as P
    from ultron.vision.text_reader import practice_windows as W
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)       # below normal: the laptop stays usable
    cv2.setNumThreads(1)
    app = QApplication([])  # noqa: F841
    r = random.Random(f"{seed}-{number}")
    words = P.Words(r, P.sentences(which, most))
    more = {"photo": lambda: [P.practice_line(r, words, photo=True)], "screen": lambda: [P.practice_line(r, words, photo=False)],
            "windows": lambda: W.windows_lines(r, words), "nothing": lambda: W.not_texts(r), "sign": lambda: W.lone_signs(r)}
    spare: dict[str, list] = {k: [] for k in more}

    def some(kinds: dict, times: int = 1) -> list:
        out = []
        for k in kinds:
            n = shares.get(k, 0) * times
            while len(spare[k]) < n:
                spare[k] += more[k]()
            out += spare[k][:n]
            del spare[k][:n]
        return out
    while True:
        lines = sorted(some(TEXT, 6), key=lambda a: a[0].shape[1])
        size = len(lines) // 6
        groups = [lines[i * size:(i + 1) * size] for i in range(6)]
        r.shuffle(groups)
        for g in groups:
            g = g + some(NARROW)
            x = np.zeros((len(g), 1, 32, (max(a.shape[1] for a, _ in g) + 15) // 16 * 16), np.float16)
            for k, (line, _) in enumerate(g):
                x[k, 0, :, :line.shape[1]] = line
            batches.put((x, [a.shape[1] for a, _ in g], [text for _, text in g]))


class Helpers:
    """The processes that draw. When one stops by a fault, or nothing comes any more, all are started again with other lines and
    a new queue: a helper that died hard keeps its places in the old one for ever."""
    PATIENCE = 180                                        # seconds without a batch; the first one takes about 15

    def __init__(self, n: int, seed: int, shares: dict, which: str = "practice", most: int = 200_000):
        self.args, self.numbers, self.n, self.failed, self.some = (seed, shares, which, most), itertools.count(), n, 0, []
        self._start()

    def _start(self) -> None:
        self.stop()
        far, self.batches = mp.Queue(maxsize=24), queue.Queue(maxsize=2)
        self.some = [mp.Process(target=draw, args=(far, next(self.numbers), *self.args), daemon=True) for _ in range(self.n)]
        for p in self.some:
            p.start()

        def fetch(far, near):                             # apart from the training: half a batch, from a helper that died while sending it, blocks for ever
            while True:
                near.put(far.get())
        threading.Thread(target=fetch, args=(far, self.batches), daemon=True).start()

    def look_after(self, waited: float = 0.0) -> bool:
        """-> whether they had to be started again"""
        codes = [p.exitcode for p in self.some]
        if not any(c is not None for c in codes) and waited < self.PATIENCE:
            return False
        self.failed += 1
        if self.failed > 3:                               # and nothing drawn in between
            raise SystemExit("The processes that draw the lines keep stopping; the reason stands above.")
        print(f"   helpers stopped or stuck (codes {codes}); starting them again", flush=True)
        self._start()
        return True

    def get(self):
        since = time.time()
        while True:
            try:
                got = self.batches.get(timeout=5)
                self.failed = 0
                return got
            except queue.Empty:
                if self.look_after(time.time() - since):
                    since = time.time()

    def stop(self) -> None:
        for p in self.some:
            p.terminate()


def save(torch, what: dict, path: Path) -> None:
    """Whole or not at all, also when the laptop goes off right after."""
    new = path.with_name(path.name + ".new")
    with new.open("wb") as f:
        torch.save(what, f)
        f.flush()
        os.fsync(f.fileno())
    for again in range(40):
        try:
            new.replace(path)
            return
        except PermissionError:                           # another program is looking at the old one
            if again == 39:
                raise
            time.sleep(0.5)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="", help="a finished reader to go on from; without it: random weights")
    ap.add_argument("--out", default="", help="where the new reader goes; never the reader in use")
    ap.add_argument("--steps", type=int, default=10_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--width", type=int, default=192)
    ap.add_argument("--rate", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--helpers", type=int, default=3)
    ap.add_argument("--every", type=int, default=500, help="save after this many steps")
    ap.add_argument("--sentences", type=int, default=200_000)
    ap.add_argument("--trial", type=int, default=0)
    args = ap.parse_args(argv)
    from ultron.paths import TEXT_READER
    out = Path(args.out).resolve() if args.out else None
    if not args.trial:
        if out is None:
            raise SystemExit("Say with --out where the new reader goes.")
        if out.suffix != ".pt":
            raise SystemExit("The name after --out has to end in .pt.")
        if out == TEXT_READER.resolve():
            raise SystemExit(f"{out} is the reader in use. Write the new one beside it; it takes over only after it has been scored.")
        if out.exists():
            raise SystemExit(f"{out} is finished already. Move it away to train again.")
        out.parent.mkdir(parents=True, exist_ok=True)
    import torch

    from ultron.vision.scoring import changes, plain
    from ultron.vision.text_reader import CHARS, OwnReader, ReaderNet, as_labels
    sys.stdout.reconfigure(encoding="utf-8")
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    code = {c: i + 1 for i, c in enumerate(CHARS)}
    shares = {k: max(1, round(n * args.batch / 64)) for k, n in (TEXT | NARROW).items()}
    net = ReaderNet(args.width)
    run = {k: v for k, v in vars(args).items() if k in ("steps", "batch", "width", "rate")} | {"shares": shares, "least": LEAST, "start": "random weights"}
    if args.start:
        old = torch.load(args.start, map_location="cpu", weights_only=True)
        if old["chars"] != CHARS or old["width"] != args.width:
            raise SystemExit(f"{args.start} has other characters or another width.")
        net.load_state_dict(old["state"])
        run["start"] = hashlib.sha256(Path(args.start).read_bytes()).hexdigest()[:16]
    opt = torch.optim.AdamW(net.parameters(), lr=args.rate, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.rate, total_steps=args.steps, pct_start=max(0.05, 2 / args.steps))
    print(f"{sum(p.numel() for p in net.parameters()):,} parameters, from {args.start or 'random weights'}", flush=True)

    first, before = 0, 0.0
    if out and not args.trial:
        part, log = out.with_suffix(".part"), out.with_name(out.stem + "_log.jsonl")
        if part.exists():
            p = torch.load(part, weights_only=True)
            if p["run"] != run:
                raise SystemExit(f"{part} belongs to a run with other settings. Move it away to start afresh.")
            net.load_state_dict(p["net"])
            opt.load_state_dict(p["opt"])
            sched.load_state_dict(p["sched"])
            first, before = p["step"], p["seconds"]
            print(f"going on from step {first}", flush=True)
    lines = Helpers(args.helpers, 2_000_000 + first, shares, most=args.sentences)      # new lines after a restart, and never those of the first training
    kept = {}
    checking = {k: Helpers(1, 5, {k: args.batch}, "choose", args.sentences) for k in ({} if args.trial else shares)}
    for k, some in checking.items():                                       # the same lines every time, from articles kept out of practice
        kept[k] = [some.get() for _ in range(KEPT[k])]
        some.stop()

    def check() -> dict:
        """Characters wrong on the kept lines, in percent; for "nothing": how often something was read, in percent."""
        reader, found = OwnReader(net), {}
        for k, sets in kept.items():
            wrong = written = spoke = n = 0
            for x, wide, texts in sets:
                for said, text in zip(reader.read_lines([x[i, 0, :, :w].astype("float32") for i, w in enumerate(wide)]), texts):
                    wrong, written, spoke, n = wrong + changes(plain(said), plain(text)), written + len(plain(text)), spoke + bool(said), n + 1
            found[k] = round(100 * (spoke / n if k == "nothing" else wrong / max(written, 1)), 2)
        net.train()
        return found
    if not first and not args.trial:
        print("   kept lines before:", check(), flush=True)
    lines.get()
    net.train()
    start, waited, total, n = time.time() - before, 0.0, 0.0, 0
    last, trial_from, seen = args.trial or args.steps, 0.0, {}
    for step in range(first + 1, last + 1):
        if args.trial and step == 11:
            trial_from, waited = time.time(), 0.0                          # leave the slow start out
        t = time.time()
        x, wide, texts = lines.get()
        waited += time.time() - t
        with torch.autocast("cpu", dtype=torch.bfloat16):
            said = net(torch.from_numpy(x).float())
        said = said.float().log_softmax(2).transpose(0, 1)
        labels = [[code[c] for c in as_labels(t)] for t in texts]
        sizes = torch.tensor([len(a) for a in labels])
        loss = torch.nn.functional.ctc_loss(said, torch.tensor([c for a in labels for c in a], dtype=torch.long), torch.tensor([(w + 1) // 2 for w in wide]), sizes,
                                            reduction="none", zero_infinity=True)
        loss = (loss / sizes.clamp(min=LEAST)).mean()
        opt.zero_grad()
        loss.backward()
        size = torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        if torch.isfinite(size):
            opt.step()
        sched.step()
        total, n = total + loss.item(), n + 1
        if args.trial:
            continue
        if step % min(100, args.every) == 0:
            print(f"step {step}/{args.steps} loss {total / n:.4f} {time.time() - start:.0f}s waited {waited:.0f}s", flush=True)
            total, n, waited = 0.0, 0, 0.0
            lines.look_after()
        if step % args.every == 0 or step == args.steps:
            seconds = time.time() - start
            save(torch, {"run": run, "step": step, "seconds": seconds, "net": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict()}, part)
            if step % (2 * args.every) == 0 or step == args.steps:
                seen = check()
                print("   kept lines:", seen, flush=True)
                with log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": step, **seen, "seconds": round(seconds)}) + "\n")
    lines.stop()
    if args.trial:
        each = (time.time() - trial_from) / (last - 10)
        print(f"{each:.3f} s a step ({waited / (last - 10):.3f} s of it waiting for lines) -> {args.steps:,} steps take {each * args.steps / 3600:.1f} hours")
        return
    save(torch, {"state": net.state_dict(), "width": args.width, "chars": CHARS}, out)
    out.with_name(out.stem + "_report.json").write_text(json.dumps({**run, "parameters": sum(p.numel() for p in net.parameters()), "lines": args.steps * sum(shares.values()),
                                                                    "hours": round((time.time() - start) / 3600, 2), "kept_lines": seen or check()}, indent=1), encoding="utf-8")
    part.unlink(missing_ok=True)
    print("saved", out)


if __name__ == "__main__":
    main()
