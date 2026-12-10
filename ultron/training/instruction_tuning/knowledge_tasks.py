"""Practice in looking things up (chat v6).

ULTRON learns to send a question it can't answer from memory to the encyclopedia,
`lookup: <the question>`, and to answer with the sentence it gets back. If nothing is
found, it says so instead of making something up.

Every result here is a real lookup, and an example is kept only if the lookup really
returns the sentence it is about. No article that a question of the frozen knowledge
test mentions or answers is used (test_subjects).
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

from .tasks import Example, dress, made_up, user

TESTS = [Path(__file__).resolve().parents[3] / "config" / "eval" / f"knowledge_test_v{v}.json" for v in (1, 2)]

DEFINE = ["What is {t}?", "Tell me about {t}.", "What do you know about {t}?", "Explain {t}.", "Can you tell me what {t} is?",
          "Give me some information about {t}.", "I want to know about {t}.", "{t}?", "Look up {t}.", "Search for {t}.",
          "What's {t}?", "Do you know what {t} is?", "Describe {t}.", "Could you look up {t} for me?", "Find out about {t}."]
WHO = ["Who is {t}?", "Who was {t}?", "Tell me about {t}.", "What do you know about {t}?", "Do you know who {t} is?",
       "Who was {t}, do you know?", "Look up {t}.", "I want to know who {t} was.", "Give me information on {t}."]
FACT = {
    "capital": ["What is the capital of {x}?", "Which city is the capital of {x}?", "What city is {x}'s capital?",
                "Tell me the capital of {x}.", "capital of {x}?", "What's the capital city of {x}?", "Do you know the capital of {x}?",
                "Name the capital of {x}.", "{x}'s capital is which city?"],
    "currency": ["What currency does {x} use?", "What is the currency of {x}?", "What money is used in {x}?",
                 "Which currency do people use in {x}?", "currency of {x}?"],
    "official language": ["What is the official language of {x}?", "What language do people speak in {x}?",
                          "Which language is spoken in {x}?", "What do they speak in {x}?"],
    "language": ["What language do people speak in {x}?", "Which language is spoken in {x}?", "What is the language of {x}?"],
    "largest city": ["What is the largest city in {x}?", "Which is the biggest city in {x}?", "What's the biggest city of {x}?"],
    "author": ["Who wrote {x}?", "Who is the author of {x}?", "Who was {x} written by?", "Tell me who wrote {x}."],
    "founder": ["Who founded {x}?", "Who started {x}?", "Who is the founder of {x}?"],
    "director": ["Who directed {x}?", "Who was the director of {x}?", "Who made the film {x}?"],
    "inventor": ["Who invented {x}?", "Who made the first {x}?", "Who is the inventor of {x}?"],
    "genre": ["What genre is {x}?", "What kind of music does {x} make?", "What type of thing is {x}, which genre?"],
    "continent": ["Which continent is {x} in?", "On what continent is {x}?", "What continent is {x} on?"],
    "country": ["Which country is {x} in?", "In what country is {x}?", "What country is {x} part of?"],
    "location": ["Where is {x}?", "Where is {x} located?", "Where can I find {x}?"],
}
FACT_SENTENCE = re.compile(r"The (" + "|".join(sorted(FACT, key=len, reverse=True)) + r") of (.+?) is (.+?)\.$")
PERSON = re.compile(r"\b(?:was|is) an? [^.]{0,60}?\b(?:singer|actor|actress|writer|politician|player|footballer|musician|painter|"
                    r"scientist|king|queen|poet|author|composer|rapper|president|emperor|philosopher|inventor|engineer|athlete|"
                    r"director|chemist|physicist|mathematician|businessman|businesswoman|leader|general|explorer)\b")
# Chat v8: more question shapes and everyday openings, so any way of asking for a fact leads to a lookup.
DEFINE += ["What does {t} mean?", "Give me a short summary of {t}.", "What is {t} known for?", "Teach me about {t}.",
           "Info on {t}?", "Say something about {t}.", "I've heard of {t}. What is it?", "Explain what {t} is."]
WHO += ["Who's {t}?", "What was {t} famous for?", "Why is {t} famous?", "What is {t} known for?",
        "Tell me who {t} was.", "Who exactly was {t}?"]
FACT["capital"] += ["{x} has which capital?", "And the capital of {x}?", "Capital city of {x}, please."]
FACT["author"] += ["Which writer wrote {x}?", "Whose book is {x}?"]
FACT["location"] += ["In which part of the world is {x}?", "Tell me where {x} is."]
OPENINGS = ["Quick question: ", "I was wondering, ", "Hey ULTRON, ", "Random question: ", "Help me out: ", "I forgot, ",
            "Tell me this: ", "Do you know this one? "]


def everyday(rng, q: str) -> str:
    """Sometimes start the way people do in chat. The lookup is made from the question itself."""
    if rng.random() < 0.25:
        return rng.choice(OPENINGS) + (q if q[:1].isupper() and q.split()[0] in ("I", "ULTRON") else q[:1].lower() + q[1:])
    return q


NOT_FOUND = ["I couldn't find anything about {x}.", "My encyclopedia has nothing about {x}.", "I looked, but I found nothing about {x}."]


def test_subjects() -> tuple[set[str], list[str]]:
    """Words and phrases from the frozen knowledge test, which practice must not use."""
    items = [it for t in TESTS if t.exists() for it in json.loads(t.read_text(encoding="utf-8"))]
    questions = [" ".join(re.findall(r"[a-z0-9]+", it["messages"][-1]["content"].lower())) for it in items]
    answers = {a.lower() for it in items for a in it["expect"]["any"]}
    return answers, questions


ANSWERS, QUESTIONS = test_subjects()


def blocked(title: str) -> bool:
    """Is this article about something the test asks about or answers?"""
    t = " ".join(re.findall(r"[a-z0-9]+", title.lower()))
    if not t or t in ANSWERS or any(a in t.split() for a in ANSWERS if " " not in a and len(a) > 3):
        return True
    return any(re.search(rf"\b{re.escape(t)}\b", q) for q in QUESTIONS)


def restate(result: str) -> str:
    """'Japan: Its capital is Tokyo.' -> "Japan's capital is Tokyo." """
    title, _, sentence = result.partition(": ")
    if not sentence:
        return result
    sentence = re.sub(r"^Its(?= )", f"{title}'s", sentence)
    sentence = re.sub(r"^(It|He|She)(?= )", title, sentence)
    return sentence


def call_for(q: str) -> str:
    return "lookup: " + q.strip().rstrip("?.! ")


def _ask(book, q: str):
    try:
        return book.lookup(call_for(q)[8:])
    except Exception:
        return None


def define(book, rng, title: str, body: str) -> Example | None:
    core = dress(rng, rng.choice(WHO if PERSON.search(body[:300]) else DEFINE).format(t=title))
    q = everyday(rng, core)
    result = _ask(book, core)
    if not result or result.split(": ", 1)[0] != title:
        return None
    return Example("lookup", user(q), restate(result), {}, [call_for(core)], [result])


def fact(book, rng, title: str, body: str) -> Example | None:
    found = [m for m in map(FACT_SENTENCE.match, re.split(r"(?<=\.)\s+", body)) if m and m.group(2) == title]
    if not found:
        return None
    label, x, value = rng.choice(found).groups()
    if blocked(value):
        return None
    core = dress(rng, rng.choice(FACT[label]).format(x=x))
    q = everyday(rng, core)
    result = _ask(book, core)
    if not result or value.lower() not in result.lower():
        return None
    return Example("lookup", user(q), restate(result), {}, [call_for(core)], [result])


def nothing(book, rng) -> Example | None:
    thing = made_up(rng) + (" " + made_up(rng) if rng.random() < 0.3 else "")
    q = dress(rng, rng.choice(DEFINE).format(t=thing))
    try:
        book.lookup(call_for(q)[8:])
        return None
    except Exception as e:
        result = f"error: {e}"
    return Example("lookup", user(q), rng.choice(NOT_FOUND).format(x=thing), {}, [call_for(q)], [result])


EVENT = re.compile(r"\b(War|Battle|Revolution|Treaty|Siege|Earthquake|Disaster|Crisis|Uprising|Rebellion|Massacre|Invasion|Election|Olympics|Flood|Eruption)\b")
WHEN = ["When did {t} happen?", "When was {t}?", "When did {t} start?", "When did {t} end?", "In which year was {t}?",
        "What year was {t}?", "When did {t} take place?"]
YEAR = re.compile(r"\b1?[0-9]{3}\b|\b20[0-9]{2}\b")
SUPERLATIVE = re.compile(r"\bis the ((?:largest|biggest|tallest|longest|smallest|fastest|highest|oldest|deepest|hottest|coldest|"
                         r"most populous|busiest|heaviest) [^,.;()\[]{3,50}?)(?:[,.;(]|$)")
BEST = ["What is the {s}?", "Which is the {s}?", "Tell me the {s}.", "Do you know the {s}?", "What's the {s}?", "Name the {s}."]
# chat v8
WHEN += ["When exactly was {t}?", "Which year did {t} happen in?"]
BEST += ["Which one is the {s}?", "Tell me which is the {s}."]


def when(book, rng, title: str, body: str) -> Example | None:
    core = dress(rng, rng.choice(WHEN).format(t=title))
    q = everyday(rng, core)
    result = _ask(book, core)
    if not result or result.split(": ", 1)[0] != title or not YEAR.search(result.split(": ", 1)[1]):
        return None
    return Example("lookup", user(q), restate(result), {}, [call_for(core)], [result])


def best(book, rng, title: str, body: str) -> Example | None:
    m = SUPERLATIVE.search(body)
    if not m or blocked(m.group(1)):
        return None
    core = dress(rng, rng.choice(BEST).format(s=m.group(1).strip()))
    q = everyday(rng, core)
    result = _ask(book, core)
    if not result or result.split(": ", 1)[0] != title:
        return None
    return Example("lookup", user(q), restate(result), {}, [call_for(core)], [result])


def pools(book) -> dict[str, list[int]]:
    """Articles that can give each kind of question."""
    rows = book.con.execute("SELECT id, title, lead FROM articles").fetchall()
    return {
        "fact": [i for i, t, b in rows if f" of {t} is " in b and any(f"The {k} of {t} is " in b for k in FACT)],
        "when": [i for i, t, b in rows if EVENT.search(t) and YEAR.search(b[:400])],
        "best": [i for i, t, b in rows if SUPERLATIVE.search(b)],
        "define": [i for i, t, b in rows],
    }


KINDS = [("define", define, 0.35), ("fact", fact, 0.30), ("best", best, 0.15), ("when", when, 0.12)]


def train_examples(book, n: int = 20000, seed: int = 0):
    """n practice conversations. book is an Encyclopedia. 8% are about things it can't find."""
    rng = random.Random(f"knowledge-{seed}")
    pool = pools(book)
    made = tries = 0
    while made < n and tries < 40 * n:
        tries += 1
        k = rng.random()
        if k < 0.08:
            ex = nothing(book, rng)
        else:
            kind, make = rng.choices([(a, f) for a, f, _ in KINDS], [w for *_, w in KINDS])[0]
            row = book.con.execute("SELECT title, lead FROM articles WHERE id = ?", (rng.choice(pool[kind]),)).fetchone()
            if not row or blocked(row[0]):
                continue
            ex = make(book, rng, *row)
        if ex:
            made += 1
            yield ex


def saved_examples(path):
    """Practice made earlier by scripts/make_knowledge_practice.py."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            yield Example(**json.loads(line))
