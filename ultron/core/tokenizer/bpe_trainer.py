"""Byte-level BPE vocabulary training, written from scratch.

How BPE builds a vocabulary
---------------------------
1. Start with 256 tokens, one per byte value. Any text in any language, any
   emoji and any binary junk can be written with these, so nothing is ever
   "unknown".
2. Count every adjacent pair of tokens across the training corpus.
3. The most frequent pair becomes a new token (a "merge"), e.g. b"t" + b"h"
   -> b"th". Replace that pair everywhere it occurs.
4. Repeat until the vocabulary reaches the target size.

Frequent words end up as single tokens and rare words as a few pieces, so
common text is short and anything can still be written.

Making it fast enough in pure Python
------------------------------------
* Corpus text is pre-tokenized and identical chunks are counted once, so the
  trainer works on (unique chunk, count) pairs instead of the raw text.
* Pair counts are updated incrementally: after a merge, only the chunks that
  contained that pair are re-examined (found through an index from pair to
  chunk ids).
* The most frequent pair comes from a max-heap with lazy deletion. Outdated
  heap entries are skipped when popped, instead of rescanning all pairs.
* Ties are broken by the smaller pair id, so training is deterministic.
"""
from __future__ import annotations

import heapq
import time
from collections import Counter, defaultdict
from typing import Iterable

from .normalize import normalize
from .pretokenize import iter_pretokens


def count_chunks(texts: Iterable[str], apply_normalize: bool = True) -> Counter:
    """Pre-tokenize a stream of documents and count each unique chunk."""
    counts: Counter = Counter()
    for text in texts:
        if apply_normalize:
            text = normalize(text)
        counts.update(iter_pretokens(text))
    return counts


def _merge_word(word: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    a, b = pair
    out, i, n = [], 0, len(word)
    while i < n:
        if i < n - 1 and word[i] == a and word[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return out


def train_bpe(chunk_counts: Counter, num_merges: int, min_frequency: int = 2,
              log_every: int = 1000, log=print) -> list[tuple[int, int]]:
    """Learn up to `num_merges` merges. Returns merges in order: merge i creates id 256 + i."""
    t0 = time.perf_counter()
    words: list[list[int]] = []
    freqs: list[int] = []
    for chunk, c in chunk_counts.items():
        b = list(chunk.encode("utf-8"))
        if len(b) > 1:  # single bytes can never be merged
            words.append(b)
            freqs.append(c)

    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    where: dict[tuple[int, int], set[int]] = defaultdict(set)
    for wi, (w, c) in enumerate(zip(words, freqs)):
        for p in zip(w, w[1:]):
            pair_counts[p] += c
            where[p].add(wi)

    heap = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)

    merges: list[tuple[int, int]] = []
    while len(merges) < num_merges and heap:
        neg, pair = heapq.heappop(heap)
        count = pair_counts.get(pair, 0)
        if count != -neg:
            continue  # stale heap entry; the current count was pushed separately
        if count < min_frequency:
            log(f"stopping: best pair occurs only {count} time(s)")
            break

        new_id = 256 + len(merges)
        merges.append(pair)
        touched: set[tuple[int, int]] = set()
        for wi in where.pop(pair, ()):
            w = words[wi]
            nw = _merge_word(w, pair, new_id)
            if len(nw) == len(w):
                continue  # stale index: this chunk no longer contains the pair
            c = freqs[wi]
            for p in zip(w, w[1:]):
                pair_counts[p] -= c
                touched.add(p)
            for p in zip(nw, nw[1:]):
                pair_counts[p] += c
                where[p].add(wi)
                touched.add(p)
            words[wi] = nw
        pair_counts.pop(pair, None)
        for p in touched:
            c = pair_counts.get(p, 0)
            if c > 0:
                heapq.heappush(heap, (-c, p))
            elif p in pair_counts:
                del pair_counts[p]

        if log_every and len(merges) % log_every == 0:
            log(f"  merges {len(merges):>6}/{num_merges}  last pair count {count:>8}  "
                f"{time.perf_counter() - t0:6.1f}s")
    return merges
