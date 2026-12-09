"""Storage and batching of tokenized conversations.

A chat file (.npz) holds every conversation end to end:
    ids      uint16  all tokens
    learn    bool    True where the model should learn to produce the token
    offsets  int64   where each conversation starts (plus the total at the end)

Batches group conversations of similar length, because the short ones in a
batch are padded to the longest and padding is wasted work. Padding goes on
the right, so a causal model never sees it from a real token, and its targets
are ignored, so it cannot affect training.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ...core.inference.chat import exchanges, render_chat
from ...core.language_model.model import IGNORE_INDEX


class ChatWriter:
    def __init__(self, tok, max_len: int):
        self.tok, self.max_len = tok, max_len
        self.ids, self.learn, self.offsets = [], [], [0]
        self.too_long = 0

    def add(self, messages: list[dict]) -> bool:
        """Add a conversation. If too long, later exchanges are dropped; if even the first
        exchange does not fit (or nothing is left to learn), it is skipped."""
        msgs = list(messages)
        while msgs:
            ids, learn = render_chat(self.tok, msgs)
            if len(ids) <= self.max_len + 1:             # inputs are ids[:-1]
                if not any(learn):
                    break
                self.ids.append(np.array(ids, dtype=np.uint16))
                self.learn.append(np.array(learn, dtype=bool))
                self.offsets.append(self.offsets[-1] + len(ids))
                return True
            parts = exchanges(msgs)[1]
            if len(parts) < 2:
                break
            msgs = msgs[:-len(parts[-1])]
        self.too_long += 1
        return False

    def __len__(self):
        return len(self.ids)

    def save(self, path: Path, meta: dict | None = None) -> dict:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, ids=np.concatenate(self.ids), learn=np.concatenate(self.learn), offsets=np.array(self.offsets))
        info = {"conversations": len(self), "tokens": int(self.offsets[-1]),
                "learned_tokens": int(sum(x.sum() for x in self.learn)), "skipped": self.too_long,
                "tokenizer_fingerprint": self.tok.fingerprint, **(meta or {})}
        path.with_suffix(".json").write_text(json.dumps(info, indent=2))
        return info


class ChatData:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        z = np.load(self.path)
        self.ids, self.learn, self.offsets = z["ids"], z["learn"], z["offsets"]
        self.lengths = np.diff(self.offsets)
        self.meta = json.loads(self.path.with_suffix(".json").read_text())

    def __len__(self):
        return len(self.lengths)

    def batches(self, max_tokens: int, seed: int, epoch: int) -> list[np.ndarray]:
        """Every conversation exactly once, as batches of at most max_tokens padded
        tokens. The order depends only on (seed, epoch), so a resumed run repeats it."""
        rng = np.random.default_rng([seed, epoch])
        order = rng.permutation(len(self))
        out, pool = [], 2000
        for i in range(0, len(order), pool):
            chunk = order[i:i + pool]
            chunk = chunk[np.argsort(self.lengths[chunk], kind="stable")]
            cur = []
            for j in chunk:                              # ascending, so j is the longest so far
                if cur and (len(cur) + 1) * (self.lengths[j] - 1) > max_tokens:
                    out.append(np.array(cur))
                    cur = []
                cur.append(j)
            out.append(np.array(cur))
        return [out[k] for k in rng.permutation(len(out))]

    def tensors(self, which: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """(inputs, targets) for the given conversations; targets are IGNORE_INDEX where nothing is learned."""
        T = int(self.lengths[which].max()) - 1
        x = np.zeros((len(which), T), dtype=np.int64)
        y = np.full((len(which), T), IGNORE_INDEX, dtype=np.int64)
        for row, j in enumerate(which):
            a, b = self.offsets[j], self.offsets[j + 1]
            ids, learn = self.ids[a:b].astype(np.int64), self.learn[a:b]
            x[row, :b - a - 1] = ids[:-1]
            y[row, :b - a - 1] = np.where(learn[1:], ids[1:], IGNORE_INDEX)
        return torch.from_numpy(x), torch.from_numpy(y)
