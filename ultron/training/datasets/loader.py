"""Batches of training windows from token shards.

A batch is B random windows of T+1 consecutive tokens from the shard:
inputs are the first T, targets the last T (each target is the next token).
Windows may cross document boundaries; the <|bos|>/<|eos|> markers tell
the model where one document ends and the next begins.

`order="random"` draws every window at random. Reading as many tokens as the
shard holds then misses 1/e = 37% of it and reads other parts twice or more.
`order="once"` cuts the shard into blocks of T tokens and reads them in a
shuffled order, so one pass sees everything once (ULTRON-small).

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

    def _blocks(self, batch_size: int, seq_len: int, seed: int, step: int) -> np.ndarray:
        """Start positions for `step` when every block is read once per pass, each pass in a new order."""
        n = (len(self.data) - 1) // seq_len
        starts = []
        for i in range(step * batch_size, (step + 1) * batch_size):
            turn, k = divmod(i, n)
            if getattr(self, "_turn", None) != (n, seed, turn):
                self._turn, self._order = (n, seed, turn), np.random.default_rng([seed, turn]).permutation(n)
            starts.append(int(self._order[k]) * seq_len)
        return np.array(starts)

    def batch(self, batch_size: int, seq_len: int, seed: int, step: int, order: str = "random"):
        if len(self.data) <= seq_len + 1:
            raise ValueError(f"{self.path.name} has only {len(self.data)} tokens; need > {seq_len + 1}")
        if order == "once":
            starts = self._blocks(batch_size, seq_len, seed, step)
        elif order == "random":
            rng = np.random.default_rng([seed, step])
            starts = rng.integers(0, len(self.data) - seq_len - 1, size=batch_size)
        else:
            raise ValueError(f"unknown data order {order!r}")
        win = np.stack([np.asarray(self.data[s:s + seq_len + 1], dtype=np.int64) for s in starts])
        t = torch.from_numpy(win)
        return t[:, :-1], t[:, 1:]
