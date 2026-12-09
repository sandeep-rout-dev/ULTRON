"""Tokenize documents into binary token shards.

Each document becomes  <|bos|> tokens... <|eos|>  and is appended to a flat
uint16 file (2 bytes per token; vocab must be < 65,536). Training reads these
files through memory mapping, so a multi-GB dataset costs almost no RAM.

Encoding runs in parallel worker processes (one tokenizer per worker); the
main process reads, cleans, deduplicates and writes in order.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
from collections import deque
from pathlib import Path

import numpy as np

_TOK = None


def _init_worker(tokenizer_path: str):
    global _TOK
    from ultron.core.tokenizer import UltronTokenizer
    _TOK = UltronTokenizer.load(tokenizer_path)


def _encode_batch(docs: list[str]) -> list[np.ndarray]:
    bos, eos = _TOK.special_id("<|bos|>"), _TOK.special_id("<|eos|>")
    return [np.array([bos] + _TOK.encode(d) + [eos], dtype=np.uint16) for d in docs]


def split_of(text: str, val_permille: int) -> str:
    """Deterministic train/val assignment from the text's hash (stable across runs)."""
    h = int.from_bytes(hashlib.blake2b(text.encode(), digest_size=4).digest(), "little")
    return "val" if h % 1000 < val_permille else "train"


class ShardWriter:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = self.path.open("wb")
        self.tokens = 0
        self.docs = 0

    def write(self, arr: np.ndarray):
        arr.tofile(self.fh)
        self.tokens += len(arr)
        self.docs += 1

    def close(self, meta: dict):
        self.fh.close()
        self.path.with_suffix(".json").write_text(json.dumps(
            {"tokens": self.tokens, "docs": self.docs, **meta}, indent=2))


class ParallelEncoder:
    def __init__(self, tokenizer_path: str, workers: int = 8, batch_docs: int = 256):
        self.batch_docs = batch_docs
        self.pool = mp.Pool(workers, initializer=_init_worker, initargs=(tokenizer_path,))

    def encode_stream(self, docs_iter, max_pending: int = 32):
        """docs_iter yields (key, text); yields (key, token array) in the same order.

        At most `max_pending` batches are in flight, so memory stays bounded no
        matter how large the source is (Pool.imap would read the whole input ahead).
        """
        def batches():
            keys, texts = [], []
            for k, t in docs_iter:
                keys.append(k)
                texts.append(t)
                if len(texts) == self.batch_docs:
                    yield keys, texts
                    keys, texts = [], []
            if texts:
                yield keys, texts

        inflight = deque()
        for keys, texts in batches():
            inflight.append((keys, self.pool.apply_async(_encode_batch, (texts,))))
            while len(inflight) >= max_pending:
                k0, res = inflight.popleft()
                yield from zip(k0, res.get())
        while inflight:
            k0, res = inflight.popleft()
            yield from zip(k0, res.get())

    def close(self):
        self.pool.close()
        self.pool.join()
