"""Independent check of a pretrained checkpoint.

  python scripts/evaluate_checkpoint.py --checkpoint C:/ULTRON_DATA/checkpoints/micro_v1/best \
      --data C:/ULTRON_DATA/shards/micro_v1_450m --out documentation/training_runs/micro_v1_eval.json

Four measurements, each fixed (no tuning, same result every time):
  1. Validation loss on the whole held-out set of each source (training-time
     evaluation only reads a small sample of it).
  2. Loss on training text from the same source. A large gap to (1) means memorising.
  3. Copying: how much generated text appears word for word in the training data.
  4. Probes: short factual, arithmetic and grammar prompts with known answers.
"""
import argparse
import json
import math
import mmap
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.generate import find_tokenizer  # noqa: E402
from ultron.core.inference import GenerationConfig, generate  # noqa: E402
from ultron.core.language_model import load_model  # noqa: E402

# (category, prompt, accepted answers). An answer counts if the greedy continuation
# starts with it (case-insensitive).
PROBES = [
    ("fact", "The capital of France is", ["paris"]),
    ("fact", "The capital of Japan is", ["tokyo"]),
    ("fact", "The largest planet in the Solar System is", ["jupiter"]),
    ("fact", "Water is made of hydrogen and", ["oxygen"]),
    ("fact", "The Earth orbits around the", ["sun"]),
    ("fact", "The first president of the United States was", ["george washington"]),
    ("fact", "Romeo and Juliet was written by", ["william shakespeare", "shakespeare"]),
    ("fact", "World War II ended in", ["1945"]),
    ("math", "2 + 2 =", ["4"]),
    ("math", "7 + 5 =", ["12"]),
    ("math", "10 - 3 =", ["7"]),
    ("math", "Three plus four equals", ["seven", "7"]),
    ("grammar", "She picked up the ball and threw", ["it", "the ball"]),
    ("grammar", "Yesterday, the children", ["were", "went", "had", "played", "decided", "found", "saw", "wanted"]),
    ("grammar", "The boy was sad because he lost", ["his"]),
    ("grammar", "The dog is big, but the mouse is", ["small", "little", "tiny", "very small", "too small"]),
]
SAMPLE_PROMPTS = ["Once upon a time", "The little girl was sad because", "The history of", "Water is",
                  "In mathematics,", "Photosynthesis is the process"]


@torch.no_grad()
def loss_on(model, tokens, seq_len, batch_size, max_tokens):
    """Mean loss over non-overlapping windows spread evenly across the whole text
    (all of it when it has at most max_tokens)."""
    avail = (len(tokens) - 1) // seq_len
    n = min(avail, max_tokens // seq_len)
    picks = np.linspace(0, avail - 1, n).astype(int)
    total, count = 0.0, 0
    for i in range(0, n, batch_size):
        rows = [np.asarray(tokens[j * seq_len:(j + 1) * seq_len + 1], dtype=np.int64) for j in picks[i:i + batch_size]]
        t = torch.from_numpy(np.stack(rows))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            _, loss = model(t[:, :-1], t[:, 1:])
        total += loss.item() * len(rows)
        count += len(rows)
    mean = total / count
    return {"loss": round(mean, 4), "ppl": round(math.exp(mean), 2), "tokens": count * seq_len}


def appears_in(mm, ids) -> bool:
    """Is this exact token sequence in the (uint16) training file?"""
    pat, pos = np.asarray(ids, dtype=np.uint16).tobytes(), 0
    while True:
        pos = mm.find(pat, pos)
        if pos < 0:
            return False
        if pos % 2 == 0:  # must start on a token boundary
            return True
        pos += 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=2_000_000, help="per source, for validation and training loss")
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    sys.stdout.reconfigure(encoding="utf-8")

    ck, data = Path(args.checkpoint), Path(args.data)
    tok = find_tokenizer(ck, None)
    model, meta = load_model(ck, expected_tokenizer_fingerprint=tok.fingerprint)  # also verifies SHA-256
    model.eval()
    T = model.config.max_seq_len
    res = {"checkpoint": str(ck), "step": meta["step"], "model_sha256": meta["model_sha256"],
           "params": model.num_params(), "evaluated": time.strftime("%Y-%m-%d %H:%M:%S"), "loss": {}}

    # 1 + 2: train.bin holds the sources one after another, in data_report order.
    train = np.memmap(data / "train.bin", dtype=np.uint16, mode="r")
    start = 0
    for name, info in json.loads((data / "data_report.json").read_text())["sources"].items():
        val_path = data / f"fullval_{name}.bin"
        val = np.memmap(val_path if val_path.exists() else data / f"val_{name}.bin", dtype=np.uint16, mode="r")
        v = loss_on(model, val, T, 16, args.max_tokens)
        tr = loss_on(model, train[start:start + info["train_tokens"]], T, 16, v["tokens"])
        start += info["train_tokens"]
        res["loss"][name] = {"val": v, "train": tr, "gap": round(v["loss"] - tr["loss"], 4)}
        print(f"{name}: val {v}  train {tr}", flush=True)
    res["val_mean_loss"] = round(sum(x["val"]["loss"] for x in res["loss"].values()) / len(res["loss"]), 4)
    res["val_mean_ppl"] = round(math.exp(res["val_mean_loss"]), 2)

    # samples + 3
    res["samples"], copying = [], {}
    with (data / "train.bin").open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        for i, p in enumerate(SAMPLE_PROMPTS):
            text = generate(model, tok, p, GenerationConfig(max_new_tokens=120, seed=100 + i))
            res["samples"].append({"prompt": p, "text": text})
            print(f"--- {p}{text}", flush=True)
            ids = tok.encode(text)
            for n in (8, 16, 32):
                wins = [ids[j:j + n] for j in range(0, len(ids) - n + 1, 8)]
                hits = sum(appears_in(mm, w) for w in wins)
                a = copying.setdefault(n, [0, 0])
                a[0] += hits
                a[1] += len(wins)
    res["copying"] = {f"{n}_token_runs": {"found_in_training": h, "checked": c} for n, (h, c) in copying.items()}
    print("copying:", res["copying"])

    # 4
    res["probes"], score = [], {}
    for cat, prompt, answers in PROBES:
        out = generate(model, tok, prompt, GenerationConfig(max_new_tokens=12, temperature=0, repetition_penalty=1.0))
        got = out.strip().lower()
        ok = any(got.startswith(a) and not got[len(a):len(a) + 1].isalnum() for a in answers)
        res["probes"].append({"category": cat, "prompt": prompt, "output": out, "correct": ok})
        s = score.setdefault(cat, [0, 0])
        s[0] += ok
        s[1] += 1
        print(f"{'OK ' if ok else 'BAD'} {cat}: {prompt!r} -> {out!r}")
    res["probe_scores"] = {c: f"{a}/{b}" for c, (a, b) in score.items()}
    print(res["probe_scores"])
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
