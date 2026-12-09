"""Which memories matter for what the user just said?

Keyword search (BM25) first, then the newest memories fill the remaining places.
The model sees only a handful, because its context window is small.
"""
from __future__ import annotations

import re

from ..long_term.store import Memory, MemoryStore

STOP = set("a an the is are am was were be been do does did can could would will shall should may might must have has had "
           "i me my mine you your yours we us our he she it they them this that these those what which who whom whose when "
           "where why how of to in on at for from with by about and or but not no yes please tell say know remember think "
           "so if then than as up out all any some ultron hey hi hello okay ok now again ever s t m re d ll ve get got "
           "much many give let go there here just like".split())
# Words people use for the same thing. Stemming already joins live/lives/living.
SAME = [{"job", "work", "profession", "occupation", "career", "living"}, {"pet", "animal"},
        {"live", "home", "city", "house", "town", "from", "address", "stay"}, {"old", "age", "years", "birthday"},
        {"food", "eat", "dish", "meal"}, {"color", "colour"}, {"name", "called", "call"}, {"favorite", "favourite", "best", "love"},
        {"friend", "buddy"}, {"mom", "mother"}, {"dad", "father"}, {"car", "vehicle"}]
KEEP = {w for g in SAME for w in g}


def terms(text: str) -> list[str]:
    words = dict.fromkeys(re.findall(r"[a-z0-9]+", text.lower()))
    if {"who", "am", "i"} <= set(words):
        words["name"] = None
    out = {}
    for w in words:
        if w not in STOP or w in KEEP:
            out[w] = None
            for g in SAME:
                if w in g:
                    out.update(dict.fromkeys(sorted(g)))
    return list(out)


def recall(store: MemoryStore, text: str, limit: int = 6) -> list[Memory]:
    found = store.match(terms(text), limit)
    have = {m.id for m in found}
    store.touch(sorted(have))
    return found + [m for m in store.all() if m.id not in have][:limit - len(found)]
