"""Validation loss and perplexity.

Loss = average -ln P(correct next token) on text the model never trained on.
Perplexity = e^loss: "the model is as uncertain as if it were choosing
uniformly among this many tokens". A fresh 8k-vocab model has perplexity
~8,192; lower is better.

Each validation source is evaluated separately, so the report shows, for
example, that the model handles simple stories well but encyclopedic text
poorly. A single blended number would hide that.
"""
from __future__ import annotations

import math
from contextlib import nullcontext

import torch


@torch.no_grad()
def evaluate(model, shards: dict, batches: int, batch_size: int, seq_len: int, seed: int = 999,
             bf16: bool = True) -> dict:
    was_training = model.training
    model.eval()
    ctx = torch.autocast(model.device.type, dtype=torch.bfloat16) if bf16 else nullcontext()
    out = {}
    try:
        for name, shard in shards.items():
            T = min(seq_len, len(shard) - 2)
            if T < 8:
                continue
            losses = []
            for i in range(batches):
                x, y = shard.batch(batch_size, T, seed, i)  # same windows every evaluation
                with ctx:
                    _, loss = model(x.to(model.device), y.to(model.device))
                losses.append(loss.item())
            mean = sum(losses) / len(losses)
            out[name] = {"loss": round(mean, 4), "ppl": round(math.exp(mean), 2)}
        if out:
            m = sum(v["loss"] for v in out.values()) / len(out)
            out["mean"] = {"loss": round(m, 4), "ppl": round(math.exp(m), 2)}
    finally:
        model.train(was_training)
    return out
