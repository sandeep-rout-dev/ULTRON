"""Readers that turn Dolly, OASST1 and TinyStories into conversations.

A conversation is a list of {"role", "content"} dicts ending with the assistant.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable, Iterator

from ..datasets.registry import REGISTRY, iter_documents, local_path

# ULTRON must not learn that it is some other assistant.
OTHER_IDENTITY = re.compile(r"open[\s-]?assistant|laion|chat\s?gpt|openai|\bgpt-?\d|as an ai\b|language model|"
                            r"databricks|\bdolly\b", re.I)
CITATION = re.compile(r"\[\d+\]")
LINK_OR_CODE = re.compile(r"https?://|```")


def dolly_conversations(root: Path, stats: Counter, skip: tuple[str, ...] = ()) -> Iterator[list[dict]]:
    """Dolly-15k conversations. `skip` leaves out whole categories (chat v8 leaves out open_qa and general_qa:
    facts answered from memory, which a model this small should look up instead)."""
    src = REGISTRY["dolly"]
    with local_path(src, src.files[0], root).open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            stats["seen"] += 1
            q, c, a = (CITATION.sub("", r[k]).strip() for k in ("instruction", "context", "response"))
            if r.get("category") in skip:
                stats["reject_category"] += 1
            elif not q or not a:
                stats["reject_empty"] += 1
            elif OTHER_IDENTITY.search(q + a):
                stats["reject_other_identity"] += 1
            elif LINK_OR_CODE.search(a):
                stats["reject_link_or_code"] += 1
            else:
                yield [{"role": "user", "content": f"{q}\n\n{c}" if c else q}, {"role": "assistant", "content": a}]


def oasst_threads(rows: Iterable[dict], stats: Counter) -> Iterator[list[dict]]:
    """Message rows (a forest of reply trees) -> conversations.

    Only the top-ranked answer to each question is used. Threads of one tree share
    their first turns, so each answer is marked for training in one thread only.
    """
    good = {}
    for r in rows:
        stats["seen"] += 1
        if r["lang"] != "en":
            stats["reject_language"] += 1
        elif r["deleted"] or r["synthetic"] or r["review_result"] is False:
            stats["reject_review"] += 1
        elif r["role"] == "assistant" and r["rank"] not in (0, None):
            stats["reject_lower_ranked"] += 1
        elif OTHER_IDENTITY.search(r["text"]):
            stats["reject_other_identity"] += 1
        elif r["role"] == "assistant" and LINK_OR_CODE.search(r["text"]):
            stats["reject_link_or_code"] += 1
        else:
            good[r["message_id"]] = r
    children = defaultdict(list)
    for r in good.values():
        children[r["parent_id"]].append(r)

    trained = set()

    def walk(node, path):
        path = path + [node]
        kids = children.get(node["message_id"], [])
        if node["role"] == "assistant" and not any(children.get(k["message_id"]) for k in kids):
            msgs = []
            for m in path:
                role = "assistant" if m["role"] == "assistant" else "user"
                msg = {"role": role, "content": m["text"]}
                if role == "assistant":
                    msg["train"] = m["message_id"] not in trained
                    trained.add(m["message_id"])
                msgs.append(msg)
            yield msgs
            return
        for k in kids:
            yield from walk(k, path)

    for root in children.get(None, []):
        yield from walk(root, [])


def oasst_conversations(root: Path, stats: Counter, split: str) -> Iterator[list[dict]]:
    import pyarrow.parquet as pq
    src = REGISTRY["oasst1"]
    path = local_path(src, src.files[0 if split == "train" else 1], root)
    cols = ["message_id", "parent_id", "text", "role", "lang", "review_result", "deleted", "rank", "synthetic"]
    yield from oasst_threads(pq.read_table(path, columns=cols).to_pylist(), stats)


# ---------------------------------------------------------------- "tell me a story about X"
STORY_TOPICS = {
    "train": ["dog", "cat", "rabbit", "bear", "frog", "duck", "lion", "mouse", "fish", "horse", "monkey", "bee",
              "butterfly", "squirrel", "pig", "cow", "dragon", "robot", "princess", "king", "boat", "train", "car",
              "ball", "doll", "kite", "cake", "cookie", "apple", "tree", "flower", "garden", "castle", "river",
              "beach", "park", "snowman", "balloon", "hat", "box", "star", "moon", "rainbow", "bike", "puzzle"],
    "test": ["bird", "elephant", "fox", "turtle", "truck", "farmer", "pumpkin", "spider", "owl", "puppy"],
}
STORY_PROMPTS = {
    "train": ["Tell me a story about a {x}.", "Write a short story about a {x}.", "Can you tell me a story about a {x}?",
              "I want to hear a story about a {x}.", "Write a story with a {x} in it.", "Story about a {x}, please.",
              "Make up a story about a {x}.", "Give me a story about a {x}.", "A story about a {x}",
              "Do you know a story about a {x}?", "Tell me a short story with a {x}.", "I like stories about a {x}. Tell me one.",
              "Can you write a story? It should have a {x}."],
    "test": ["I would love a tale about a {x}.", "Invent a little story for me with a {x}."],
}


def a_or_an(text: str) -> str:
    return re.sub(r"\ba (?=[aeiou])", "an ", text)


def story_conversations(root: Path, rng, limit: int) -> Iterator[list[dict]]:
    """Pair existing TinyStories with a request for the thing they are about."""
    topics = {t: re.compile(rf"\b{t}s?\b", re.I) for t in STORY_TOPICS["train"]}
    per_topic, made = Counter(), 0
    cap = 2 * limit // len(topics)                       # no topic may dominate
    for doc in iter_documents(REGISTRY["tinystories"], root):
        text = doc.strip()
        if not 300 <= len(text) <= 1300:
            continue
        counts = {t: len(rx.findall(text)) for t, rx in topics.items() if per_topic[t] < cap}
        best = max(counts, key=counts.get, default=None)
        if best is None or counts[best] < 3:
            continue
        per_topic[best] += 1
        prompt = a_or_an(rng.choice(STORY_PROMPTS["train"]).format(x=best))
        yield [{"role": "user", "content": prompt}, {"role": "assistant", "content": text}]
        made += 1
        if made >= limit:
            return
