"""Batches of training windows from token shards.

A batch is B random windows of T+1 consecutive tokens from the shard:
inputs are the first T, targets the last T (each target is the next token).
Windows may cross document boundaries; the <|bos|>/<|eos|> markers tell
the model where one document ends and the next begins.

Which windows are chosen depends only on (seed, step). That makes a resumed
run read exactly the batches an uninterrupted run would have read, without
saving any loader state.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class TokenShard:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.data = np.memmap(self.path, dtype=np.uint16, mode="r")
        meta_path = self.path.with_suffix(".json")
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    def __len__(self):
        return len(self.data)

    def batch(self, batch_size: int, seq_len: int, seed: int, step: int):
        if len(self.data) <= seq_len + 1:
            raise ValueError(f"{self.path.name} has only {len(self.data)} tokens; need > {seq_len + 1}")
        rng = np.random.default_rng([seed, step])
        starts = rng.integers(0, len(self.data) - seq_len - 1, size=batch_size)
        win = np.stack([np.asarray(self.data[s:s + seq_len + 1], dtype=np.int64) for s in starts])
        t = torch.from_numpy(win)
        return t[:, :-1], t[:, 1:]
