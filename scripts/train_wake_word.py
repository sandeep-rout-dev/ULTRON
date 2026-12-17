"""Train ULTRON's own "Hey ULTRON" model from random weights.

Practice: the libritts_r practice speakers (scripts/make_wake_data.py), minus 100 kept for choosing the threshold;
real speech, noise and babble from LibriSpeech dev-clean (30 speakers practice, 10 kept for the threshold).
Nothing from LibriSpeech test-clean, the CMU arctic voices or Windows' voices is used.

The threshold is the lowest one with at most 0.5 false wakes per hour on the kept dev-clean speakers
(stricter than the pass mark's 1 per hour), using the same "2 checks in a row" rule as the live detector.
Progress is saved every 250 steps; the same command goes on from there after a shutdown.
Usage: python scripts/train_wake_word.py [--steps 6000]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.make_voice_tests import librispeech  # noqa: E402
from ultron.paths import DATA, LIBRISPEECH, WAKE_WORD  # noqa: E402
from ultron.voice.audio import RATE, load  # noqa: E402
from ultron.voice.wake_word import WINDOW, WakeNet, stream_wakes  # noqa: E402

DATASET = DATA / "datasets" / "wake_word"


def trim(x: np.ndarray, level: float = 0.02) -> np.ndarray:
    """Cut silence at both ends."""
    loud = np.flatnonzero(np.abs(x) > level * np.abs(x).max())
    return x[max(loud[0] - 800, 0): loud[-1] + 800] if len(loud) else x


def read_tts(ids: list[str]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    wake, other = [], []
    for sid in ids:
        f = DATASET / f"{sid}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        for i, k in enumerate(z["kinds"]):
            clip = trim(z[f"clip{i}"].astype(np.float32) / 32768)
            (wake if k == "wake" else other).append(clip)
    return wake, other


def pink(n: int, rng: np.random.Generator) -> np.ndarray:
    spec = np.fft.rfft(rng.standard_normal(n))
    spec /= np.sqrt(np.arange(1, len(spec) + 1))
    x = np.fft.irfft(spec, n)
    return (x / (np.abs(x).max() + 1e-9)).astype(np.float32)


def noise(n: int, rng: np.random.Generator, speech: list[np.ndarray]) -> np.ndarray:
    kind = rng.integers(4)
    if kind == 0:
        x = rng.standard_normal(n).astype(np.float32)
    elif kind == 1:
        x = pink(n, rng)
    elif kind == 2:
        x = np.cumsum(rng.standard_normal(n)).astype(np.float32)
        x -= np.linspace(x[0], x[-1], n, dtype=np.float32)
    else:                                                      # babble: three people talking at once
        x = sum(crop(speech[rng.integers(len(speech))], n, rng) for _ in range(3))
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-9)


def crop(x: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if len(x) <= n:
        out = np.zeros(n, dtype=np.float32)
        s = rng.integers(0, n - len(x) + 1)
        out[s:s + len(x)] = x
        return out
    s = rng.integers(0, len(x) - n + 1)
    return x[s:s + n].astype(np.float32)


def reverb(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(int(RATE * rng.uniform(0.1, 0.4))) / RATE
    ir = rng.standard_normal(len(t)) * np.exp(-t * rng.uniform(10, 30))
    ir[0] = 1.0
    y = np.convolve(x, ir)[: len(x)]
    return (y / (np.abs(y).max() + 1e-9) * np.abs(x).max()).astype(np.float32)


def speed(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    f = rng.uniform(0.9, 1.1)
    idx = np.arange(0, len(x) - 1, f)
    return np.interp(idx, np.arange(len(x)), x).astype(np.float32)


def place(clip: np.ndarray, rng: np.random.Generator, end_gap: tuple[float, float]) -> np.ndarray:
    """Put `clip` in a WINDOW so that it ends `end_gap` seconds before the window ends."""
    clip = clip[-WINDOW:]
    out = np.zeros(WINDOW, dtype=np.float32)
    end = WINDOW - int(rng.uniform(*end_gap) * RATE)
    start = max(end - len(clip), 0)
    out[start:end] = clip[len(clip) - (end - start):]
    return out


def colour(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Wake-word v2: change the tone like different voices and microphones do: a random bass/treble tilt,
    and sometimes the narrow band of a phone or a cheap microphone."""
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    gain = (np.maximum(f, 50) / 1000.0) ** rng.uniform(-0.6, 0.6)        # tilt, flat at 1 kHz
    if rng.random() < 0.3:
        low, high = rng.uniform(150, 400), rng.uniform(3000, 7000)
        gain = gain * ((f > low) & (f < high))
    y = np.fft.irfft(spec * gain, len(x)).astype(np.float32)
    return y * (np.abs(x).max() / (np.abs(y).max() + 1e-9))


COLOUR = False                    # set by --colour (wake-word v2)


def mix(fg: np.ndarray, rng: np.random.Generator, speech: list[np.ndarray]) -> np.ndarray:
    if COLOUR and rng.random() < 0.6:
        fg = colour(fg, rng)
    if rng.random() < 0.85:
        n = noise(WINDOW, rng, speech)
        fg_rms = np.sqrt(np.mean(fg ** 2)) + 1e-9
        snr = rng.uniform(0, 30)
        fg = fg + n * fg_rms / (10 ** (snr / 20))
    return (fg * 10 ** (rng.uniform(-35, -3) / 20) / (np.abs(fg).max() + 1e-9)).astype(np.float32)


MY_VOICE = DATA / "datasets" / "my_voice"      # scripts/record_my_voice.py


def my_voice() -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """The user's own recordings, if they made any: (wake, other) for practice and (wake, other) kept for the check."""
    index = MY_VOICE / "index.json"
    out = ([], [], [], [])
    if not index.exists():
        return out
    for c in json.loads(index.read_text(encoding="utf-8"))["clips"]:
        if c.get("leave_out"):                     # doesn't hold the whole phrase (scripts/check_my_voice.py)
            continue
        clip = trim(load(MY_VOICE / c["file"]))
        out[(2 if c["test"] else 0) + (c["kind"] != "wake")].append(clip)
    return out


def batch(rng, wake, other, speech, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    xs, ys = [], []
    for _ in range(size):
        r = rng.random()
        if r < 0.3:                                            # the wake phrase, just finished
            c = wake[rng.integers(len(wake))]
            c = speed(c, rng) if rng.random() < 0.3 else c
            c = reverb(c, rng) if rng.random() < 0.3 else c
            x, y = place(c, rng, (0.02, 0.45)), 1.0
        elif r < 0.38:                                         # the wake phrase cut off: not yet
            c = wake[rng.integers(len(wake))]
            c = c[: int(len(c) * rng.uniform(0.3, 0.7))]
            x, y = place(c, rng, (0.0, 0.3)), 0.0
        elif r < 0.55:                                         # other phrases by the same voices
            c = other[rng.integers(len(other))]
            c = reverb(c, rng) if rng.random() < 0.3 else c
            x, y = place(c, rng, (0.0, 0.6)), 0.0
        elif r < 0.9:                                          # real people talking
            x, y = crop(speech[rng.integers(len(speech))], WINDOW, rng), 0.0
        else:                                                  # only noise
            x, y = noise(WINDOW, rng, speech) * 0.1, 0.0
        xs.append(mix(x, rng, speech))
        ys.append(y)
    return torch.from_numpy(np.stack(xs)), torch.tensor(ys)


def detection(net, threshold, clips, rng, speech) -> float:
    """Each kept "Hey Ultron" in a 3 s stream with noise: woke at most 1 s after it ended?"""
    hit = 0
    for c in clips:
        stream = np.zeros(3 * RATE, dtype=np.float32)
        s = RATE // 2
        stream[s:s + len(c)] = c[: 3 * RATE - s]
        n = noise(len(stream), rng, speech)
        stream = stream + n * np.sqrt(np.mean(c ** 2)) / 10 ** (rng.uniform(10, 25) / 20)
        stream *= 0.3 / (np.abs(stream).max() + 1e-9)
        end = (s + len(c)) / RATE
        hit += any(end - 0.2 <= t <= end + 1.0 for t in stream_wakes(net, threshold, stream))
    return hit / max(len(clips), 1)


def save_part(path: Path, run: dict, step: int, seconds: float, net, opt, sched, rng) -> None:
    """Everything needed to go on after the laptop is shut down. Written beside, then swapped in, so a save cut short
    never spoils the last good one."""
    new = path.with_suffix(".new")
    torch.save({"run": run, "step": step, "seconds": seconds, "net": net.state_dict(), "opt": opt.state_dict(),
                "sched": sched.state_dict(), "rng": json.dumps(rng.bit_generator.state), "torch_rng": torch.get_rng_state()}, new)
    new.replace(path)


def load_part(path: Path, run: dict, net, opt, sched, rng) -> tuple[int, float] | None:
    """-> (steps done, seconds used) if `path` holds the same run half done."""
    if not path.exists():
        return None
    p = torch.load(path, weights_only=True)
    if p["run"] != run:
        raise SystemExit(f"{path} belongs to a run with other settings or recordings. Delete it to start afresh.")
    net.load_state_dict(p["net"])
    opt.load_state_dict(p["opt"])
    sched.load_state_dict(p["sched"])
    rng.bit_generator.state = json.loads(p["rng"])
    torch.set_rng_state(p["torch_rng"])
    return p["step"], p["seconds"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--out", default=str(WAKE_WORD))
    ap.add_argument("--my-voice", action="store_true", help="also practise on the user's own recordings")
    ap.add_argument("--libritts-only", action="store_true", help="practise on v1's voices only, not the extra ones added for v2")
    ap.add_argument("--colour", action="store_true", help="wake-word v2: vary the tone of every practice clip")
    args = ap.parse_args()
    global COLOUR
    COLOUR = args.colour
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(0)

    # libritts_r speakers are numbered files; wake-word v2 adds "<voice>-<speaker>-<speed>" files
    speakers = sorted((f.stem for f in DATASET.glob("*.npz")), key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0, s))
    if args.libritts_only:
        speakers = [s for s in speakers if s.isdigit()]
    random.Random(7).shuffle(speakers)
    keep_ids, train_ids = speakers[:100], speakers[100:]
    wake, other = read_tts(train_ids)
    keep_wake, _ = read_tts(keep_ids)
    mine = my_voice() if args.my_voice else ([], [], [], [])
    if mine[0]:
        wake += mine[0] * 25                       # a few real recordings weigh as much as a few hundred voices
        other += mine[1] * 25
        print(f"your voice: {len(mine[0])} wake and {len(mine[1])} other for practice, "
              f"{len(mine[2])} and {len(mine[3])} kept for the check", flush=True)
    dev = librispeech("dev-clean")
    dev_speakers = sorted({it["id"].split("-")[0] for it in dev})
    random.Random(8).shuffle(dev_speakers)
    kept_dev = set(dev_speakers[:10])
    speech = [load(LIBRISPEECH / it["path"]) for it in dev if it["id"].split("-")[0] not in kept_dev]
    kept_speech = [load(LIBRISPEECH / it["path"]) for it in dev if it["id"].split("-")[0] in kept_dev]
    print(f"practice: {len(wake)} wake, {len(other)} other, {len(speech)} real recordings; "
          f"kept: {len(keep_wake)} wake, {len(kept_speech)} real recordings", flush=True)

    net = WakeNet(args.width)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=args.steps, pct_start=0.1)
    lossf = torch.nn.BCEWithLogitsLoss()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    part, same_run = out.with_suffix(".part"), {k: v for k, v in vars(args).items() if k != "threads"} | {"wake": len(wake), "other": len(other)}
    first, before = load_part(part, same_run, net, opt, sched, rng) or (0, 0.0)
    if first:
        print(f"going on from step {first}", flush=True)
    start = time.time() - before
    for step in range(first + 1, args.steps + 1):
        net.train()
        x, y = batch(rng, wake, other, speech, args.batch)
        loss = lossf(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 250 == 0:
            print(f"step {step}/{args.steps} loss {loss.item():.4f} {time.time() - start:.0f}s", flush=True)
            save_part(part, same_run, step, time.time() - start, net, opt, sched, rng)

    net.eval()
    hours = sum(len(a) for a in kept_speech) / RATE / 3600
    stream = np.concatenate(kept_speech)
    chosen = None
    table = []
    for th in [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995]:
        false = len(stream_wakes(net, th, stream)) / hours
        det = detection(net, th, keep_wake, np.random.default_rng(1), kept_speech)
        table.append({"threshold": th, "false_per_hour": round(false, 2), "detected": round(det, 3)})
        print(table[-1], flush=True)
        if chosen is None and false <= 0.5:
            chosen = th
    chosen = chosen or 0.995
    torch.save({"state": net.state_dict(), "width": args.width, "threshold": chosen}, out)
    (out.parent / "train_report.json").write_text(json.dumps({
        "steps": args.steps, "batch": args.batch, "width": args.width,
        "parameters": sum(p.numel() for p in net.parameters()),
        "practice_speakers": len(train_ids), "kept_speakers": len(keep_ids), "kept_dev_hours": round(hours, 2),
        "thresholds": table, "chosen": chosen, "minutes": round((time.time() - start) / 60, 1)}, indent=1), encoding="utf-8")
    part.unlink(missing_ok=True)
    if mine[2]:
        report_mine = {
            "your_wake_kept": len(mine[2]),
            "woke": int(sum(bool(stream_wakes(net, chosen, np.concatenate([np.zeros(RATE // 2, np.float32), c,
                                                                            np.zeros(RATE, np.float32)])))
                            for c in mine[2])),
            "false_wakes_on_your_sentences": int(sum(len(stream_wakes(net, chosen, c)) for c in mine[3])),
        }
        print("your voice check:", report_mine, flush=True)
        (out.parent / "your_voice_check.json").write_text(json.dumps(report_mine, indent=1), encoding="utf-8")
    print("threshold", chosen, "saved", out)


if __name__ == "__main__":
    main()
