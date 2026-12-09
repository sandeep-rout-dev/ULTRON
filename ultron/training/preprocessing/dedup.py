"""Deduplication: exact and near-duplicate removal.

Duplicated text is harmful in two ways: the model wastes capacity
memorising it, and if a document appears in both training and validation
data, validation loss looks better than the model really is.

* Exact: hash of the text after lower-casing and collapsing whitespace.
* Near-duplicate (MinHash + LSH): catches copies that differ by a few words,
  such as the same article with a different footer.
    1. Split the text into overlapping 5-word "shingles".
    2. MinHash: apply 64 different hash functions to every shingle and keep
       the minimum of each. Two documents agree on a given minimum with
       probability equal to their Jaccard similarity (shared shingles / all
       shingles), so the 64 minima form a compact similarity fingerprint.
    3. LSH banding: split the 64 numbers into 8 bands of 8. Documents sharing
       any identical band are treated as duplicates. With 8x8 bands, pairs
       with ~80%+ shingle overlap are caught with high probability while
       pairs below ~50% almost never collide.
"""
from __future__ import annotations

import hashlib
import re
import zlib

import numpy as np

_WS = re.compile(r"\s+")
_MERSENNE = np.uint64((1 << 61) - 1)


def _norm(text: str) -> str:
    return _WS.sub(" ", text.lower()).strip()


class ExactDeduper:
    def __init__(self):
        self.seen: set[bytes] = set()

    def is_duplicate(self, text: str) -> bool:
        h = hashlib.blake2b(_norm(text).encode(), digest_size=12).digest()
        if h in self.seen:
            return True
        self.seen.add(h)
        return False


class MinHashDeduper:
    def __init__(self, num_perm: int = 64, bands: int = 8, shingle: int = 5, seed: int = 1):
        if num_perm % bands:
            raise ValueError("num_perm must be divisible by bands")
        self.bands, self.rows, self.shingle = bands, num_perm // bands, shingle
        rng = np.random.default_rng(seed)
        self.a = rng.integers(1, (1 << 61) - 1, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, (1 << 61) - 1, size=num_perm, dtype=np.uint64)
        self.buckets: list[set[int]] = [set() for _ in range(bands)]

    def signature(self, text: str) -> np.ndarray | None:
        words = _norm(text).split(" ")
        if len(words) < self.shingle:
            return None
        shingles = {" ".join(words[i:i + self.shingle]) for i in range(len(words) - self.shingle + 1)}
        h = np.fromiter((zlib.crc32(s.encode()) for s in shingles), dtype=np.uint64, count=len(shingles))
        # (a*h + b) mod p for all hash functions at once; uint64 overflow wraps, which still gives a
        # well-mixed hash family for this purpose.
        mixed = (self.a[:, None] * h[None, :] + self.b[:, None]) % _MERSENNE
        return mixed.min(axis=1)

    def is_duplicate(self, text: str) -> bool:
        sig = self.signature(text)
        if sig is None:
            return False
        keys = [hash(sig[i * self.rows:(i + 1) * self.rows].tobytes()) for i in range(self.bands)]
        dup = any(k in bucket for k, bucket in zip(keys, self.buckets))
        if not dup:
            for k, bucket in zip(keys, self.buckets):
                bucket.add(k)
        return dup

    @staticmethod
    def jaccard(a: str, b: str, shingle: int = 5) -> float:
        def sh(t):
            w = _norm(t).split(" ")
            return {" ".join(w[i:i + shingle]) for i in range(len(w) - shingle + 1)}
        sa, sb = sh(a), sh(b)
        return len(sa & sb) / max(1, len(sa | sb))
