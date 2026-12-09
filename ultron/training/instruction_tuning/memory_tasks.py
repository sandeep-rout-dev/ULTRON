"""Practice in using long-term memory (Phase 8).

Two skills:
* Remembering: the user says something about themselves, and ULTRON saves it with
  the remember tool ("remember: You live in Delhi."). Two facts mean two calls.
* Recalling: sentences saved in earlier conversations are given at the start (role
  "memory"), and ULTRON answers from them, or says it hasn't been told.

Test questions use unseen values and unseen wordings, as in tasks.py.
"""
from __future__ import annotations

import random
import re

from . import tasks as T
from .sources import a_or_an as _a_or_an
from .tasks import Example, dress, is_test, user

# kind -> (how people say it: trained, only tested; the saved sentence; questions only tested)
TELLS = {
    "name": (["Call me {x}.", "They call me {x}.", "It's {x} here.", "My name's {x}.", "I go by {x}."],
             ["People know me as {x}.", "{x} is my name."], "Your name is {x}.",
             ["Could you remind me what my name is?", "I forgot my own name, what is it?"]),
    "color": (["I love the color {x}.", "My favourite colour is {x}.", "{x} is my favorite color.", "My best color is {x}."],
              ["{x} is the color I like most.", "No color is better than {x} for me."], "Your favorite color is {x}.",
              ["Remind me which color is my favorite.", "The color I love is what?"]),
    "pet": (["I have a {x} as a pet.", "I keep a pet {x}.", "We have a {x} at home.", "I got a pet {x}."],
            ["I own a pet {x}.", "A {x} is the pet I have."], "You have a pet {x}.",
            ["Remind me what pet I keep.", "The pet at my home is what?"]),
    "food": (["I love {x}.", "{x} is what I like to eat.", "My favourite food is {x}.", "The best food is {x}."],
             ["I could eat {x} all day.", "{x} is my favorite food."], "Your favorite food is {x}.",
             ["Remind me which food I like most.", "The food I love is what?"]),
    "city": (["I'm from {x}.", "I stay in {x}.", "My city is {x}.", "I moved to {x}.", "I am living in {x}."],
             ["My house is in {x}.", "{x} is where I live."], "You live in {x}.",
             ["Remind me which city is my home.", "Can you say where I am living?"]),
    "age": (["I'm {x} years old.", "I am {x}.", "I just turned {x}.", "{x} is my age."],
            ["I became {x} years old today.", "My age now is {x}."], "You are {x} years old.",
            ["Remind me what age I am.", "Can you say how old I am?"]),
    "friend": (["{x} is my best friend.", "My closest friend is {x}.", "I have a best friend called {x}."],
               ["The best friend I have is {x}.", "My best friend's name is {x}."], "Your best friend is {x}.",
               ["Remind me who my best friend is.", "The name of my best friend?"]),
    "job": (["My job is {x}.", "I'm a {x}.", "I am working as a {x}.", "My work is being a {x}."],
            ["I earn my living as a {x}.", "At work I am a {x}."], "Your job is {x}.",
            ["Remind me what work I do.", "Can you say what my job is?"]),
}
OK = "Okay, I'll remember that."
# more ways to ask, for training
ASKS = {
    "name": ["What was my name?", "What am I called?", "Do you remember what I am called?", "My name, please?", "Hey, what's my name again?"],
    "color": ["What's my favourite colour?", "My favorite color is?", "Which color do I like best?", "Name my favorite color.",
              "What color did I tell you?"],
    "pet": ["Which pet do I have?", "What animal lives with me?", "Do I have a pet?", "My pet is?", "Name my pet animal."],
    "food": ["What food did I tell you about?", "My favorite food is?", "What's my favourite food?", "What do I like to eat?",
             "Name the food I like."],
    "city": ["What city am I from?", "In which city is my home?", "Where am I from?", "Where do I stay?", "My city is?"],
    "age": ["What's my age?", "My age is?", "How many years old am I?", "Do you remember my age?", "How old did I tell you I was?"],
    "friend": ["What's the name of my best friend?", "My best friend is?", "Do you know my best friend?", "Name my best friend."],
    "job": ["What work do I do?", "What's my job?", "My job is?", "Do you remember my job?", "Name my job."],
}

REMIND = {"name": ["Remind me of my name."], "color": ["Remind me of my favorite color.", "Can you remind me what color I like?"],
          "pet": ["Remind me of my pet.", "Can you remind me what pet I have?"], "food": ["Remind me of my favorite food.", "Can you remind me what I like to eat?"],
          "city": ["Remind me where I live.", "Can you remind me of my city?"], "age": ["Remind me of my age.", "Remind me how old I am."],
          "friend": ["Remind me of my best friend."], "job": ["Remind me of my job.", "Can you say my job?"]}

THINGS = "car phone bag passport bike umbrella notebook laptop charger wallet ticket camera watch jacket guitar".split()
SPOTS = ("in the kitchen;on the table;in the garage;under the bed;at the office;in the car;on the shelf;in the drawer;"
         "behind the door;at school;near the window;in the blue box").split(";")
EVENTS = "meeting exam party flight class appointment interview match test wedding holiday".split()
TIMES = ("on Monday;on Tuesday;on Wednesday;on Thursday;on Friday;on Saturday;on Sunday;at five;at nine;in March;in June;"
         "in December;at noon").split(";")
PEOPLE = "sister brother mother father teacher boss doctor neighbor cousin uncle aunt".split()
# kind -> (subjects, values, the sentence, questions trained, questions only tested, what is missing)
NOTES = {
    "where": (THINGS, SPOTS, "my {s} is {v}", ["Where is my {s}?", "Where did I put my {s}?", "Tell me where my {s} is.",
                                               "Do you know where my {s} is?", "Find my {s}.", "Is my {s} somewhere?", "Where would my {s} be?",
                                               "My {s} is where?", "What did I say about my {s}?"],
              ["I can't find my {s}, where is it?", "Which place did I leave my {s}?"], "where your {s} is"),
    "when": (EVENTS, TIMES, "my {s} is {v}", ["When is my {s}?", "What time is my {s}?", "Tell me when my {s} is.",
                                              "Do you know when my {s} is?", "My {s} is when?", "What did I say about my {s}?", "When do I have my {s}?"],
             ["I forgot when my {s} happens.", "My {s} is at what time?"], "when your {s} is"),
    "who": (PEOPLE, T.NAMES + T.MORE_NAMES, "my {s} is called {v}",
            ["What is my {s} called?", "What is my {s}'s name?", "Who is my {s}?", "Tell me my {s}'s name.", "Name my {s}.", "What did I say about my {s}?", "My {s} is called?"],
            ["I forgot the name of my {s}.", "Which name does my {s} have?"], "what your {s} is called"),
}
NOTE_TELLS = {"train": ["{t}.", "Remember that {t}.", "Please remember that {t}.", "Remember {t}.", "Don't forget that {t}.",
                        "Remember this: {t}.", "Note that {t}.", "I want you to remember that {t}.", "Can you remember that {t}?", "By the way, {t}.",
                        "Make a note: {t}.", "Write down that {t}.", "Hey, {t}.", "Today I learned that {t}.", "FYI, {t}.", "{t}, okay?",
                        "One more thing: {t}.", "Store this: {t}.", "Please note: {t}."],
              "test": ["Keep in mind that {t}.", "Just so you know, {t}.", "Save this for later: {t}."]}
JOINS = ["{a} and {b}", "{a}. {B}", "{a}, and {b}", "{a}. Also, {b}"]


def a_or_an(s: str) -> str:
    return re.sub(r"^A (?=[aeiou])", "An ", _a_or_an(s))


def _up(s: str) -> str:
    return s[:1].upper() + s[1:]


def _value(rng, kind, split):
    return rng.choice([v for v in T.FACTS[kind][0] if is_test(f"mem{kind}{v}") == (split == "test")])


def fact(rng, split, kind=None) -> dict:
    """One thing about the user: how they say it, the saved sentence, how they ask for it, the answer."""
    kind = kind or rng.choice(list(T.FACTS))
    x = _value(rng, kind, split)
    if T.AGENT and split == "train" and kind != "age" and rng.random() < 0.3:        # learn to copy, not to pick from a list
        x = T.made_up(rng)
        x = x.capitalize() if kind in ("name", "city", "friend") else x
    tell = rng.choice(TELLS[kind][0] + T.FACTS[kind][1] if split == "train" else TELLS[kind][1])
    ask = rng.choice(T.FACTS[kind][3]["train"] + ASKS[kind] + (REMIND[kind] if T.AGENT else []) if split == "train" else TELLS[kind][3])
    return dict(id=kind, tell=a_or_an(_up(tell.format(x=x))), ack=T.FACTS[kind][2].format(x=x),
                saved=a_or_an(TELLS[kind][2].format(x=x)), ask=ask, answer=a_or_an(T.FACTS[kind][4].format(x=x)),
                missing=T.FACTS[kind][5], value=x)


def note(rng, split) -> dict:
    kind = rng.choice(list(NOTES))
    subjects, values, text, train, test, missing = NOTES[kind]
    while True:
        s, v = rng.choice(subjects), rng.choice(values)
        if is_test(f"note{s}{v}") == (split == "test"):
            break
    said = text.format(s=s, v=v)
    saved = _up(re.sub(r"^my", "your", said)) + "."
    tell = rng.choice(NOTE_TELLS[split]).format(t=said)
    return dict(id=f"{kind}{s}", tell=_up(tell), ack=OK, saved=saved, ask=rng.choice(train if split == "train" else test).format(s=s),
                answer=saved, missing=missing.format(s=s), value=v)


def thing(rng, split, notes=0.4) -> dict:
    return note(rng, split) if rng.random() < notes else fact(rng, split)


def several(rng, split, n: int) -> list[dict]:
    out = {}
    while len(out) < n:
        t = thing(rng, split)
        out.setdefault(t["id"], t)
    return list(out.values())


def given(rng, things: list[dict]) -> list[dict]:
    """The memory message."""
    lines = [t["saved"] for t in things]
    rng.shuffle(lines)
    return [{"role": "memory", "content": "\n".join(lines)}] if lines else []


def some_memory(rng) -> list[dict]:
    """Memories that have nothing to do with the request."""
    return given(rng, several(rng, "train", rng.randint(1, 6)))


def _maybe_dress(rng, t, split):
    return dress(rng, t) if split == "train" else t


# ---------------------------------------------------------------- remembering
def remember(rng, split, kind=None) -> Example:
    t = {"fact": fact, "note": note}.get(kind, thing)(rng, split)
    said = t["tell"].lower() if split == "train" and rng.random() < 0.08 else t["tell"]
    if split == "train" and rng.random() < 0.15:
        said = said.rstrip(".")
    call = f"remember: {t['saved']}"                     # names keep their capital even if typed without
    return Example("remember", user(said), t["ack"], {"calls": [call], "any": [""]}, [call])


def remember_two(rng, split) -> Example:
    a, b = several(rng, split, 2)
    x, y = a["tell"].rstrip(".?"), b["tell"]
    if "?" in y or re.match(r"(Hi|Remember|Please|Don't|Note|Can|I want|Keep|Just|Save)\b", y) or rng.random() < 0.2:
        said = f"{x}. {y}"
    else:
        low = y if re.match(r"I\b|I'm", y) or y.startswith(b["value"]) and b["value"][:1].isupper() else y[:1].lower() + y[1:]
        said = rng.choice(JOINS).format(a=x, b=low, B=y)
    calls = [f"remember: {t['saved']}" for t in (a, b)]
    return Example("remember two things", user(said), OK, {"calls": calls, "any": [""]}, calls)


def keep_secret(rng, split) -> Example:
    said = rng.choice({"train": ["My password is {x}.", "Remember my password: {x}.", "My PIN is {n}.", "My card number is {n}.",
                                 "Save my password {x}.", "The password is {x}.", "Remember my PIN, it is {n}.", "My ATM PIN is {n}.",
                                 "Please remember the PIN {n}."],
                       "test": ["Keep my password safe, it is {x}.", "My bank PIN is {n}, remember it."]}[split])
    q = said.format(x=rng.choice(T.WORDS) + str(rng.randint(1, 999)), n=rng.randint(1000, 9999))
    return Example("secret", user(q), "Sorry, I don't keep passwords or card numbers.", {"any": ["don't keep", "can't keep"], "calls": []})


# ---------------------------------------------------------------- recalling
def recall(rng, split, kind=None) -> Example:
    things = several(rng, split, rng.randint(1, 6))
    if kind:
        first = {"fact": fact, "note": note}[kind](rng, split)
        things = [first] + [t for t in things if t["id"] != first["id"]][:5]
    t = things[0]
    talk = T.small_talk(rng, rng.choice([0, 0, 0, 1, 2])) if split == "train" else []
    others = [x["value"] for x in things[1:] if x["value"].lower() not in t["saved"].lower()]
    return Example("recall", given(rng, things) + talk + user(_maybe_dress(rng, t["ask"], split)), t["answer"],
                   {"any": [t["value"]], "none": others + ["haven't told"]})


def recall_nothing(rng, split) -> Example:
    things = several(rng, split, rng.randint(1, 6))
    t, rest = things[0], things[1:]
    talk = T.small_talk(rng, rng.choice([0, 0, 0, 1])) if split == "train" else []
    return Example("never told", given(rng, rest) + talk + user(_maybe_dress(rng, t["ask"], split)),
                   f"You haven't told me {t['missing']} yet.",
                   {"any": ["haven't told", "have not told", "don't know", "didn't tell", "not sure"]})


def recall_newer(rng, split) -> Example:
    """What the user says now beats what was saved before."""
    kind = rng.choice(list(T.FACTS))
    old, new = fact(rng, split, kind), fact(rng, split, kind)
    while new["value"] == old["value"]:
        if len([v for v in T.FACTS[kind][0] if is_test(f"mem{kind}{v}") == (split == "test")]) < 2:
            kind = rng.choice(list(T.FACTS))
            old = fact(rng, split, kind)
        new = fact(rng, split, kind)
    call = f"remember: {new['saved']}"
    msgs = given(rng, [old] + [t for t in several(rng, split, 2) if t["id"] != kind]) + user(new["tell"]) + [
        {"role": "tool_call", "content": call}, {"role": "tool_result", "content": "saved"},
        {"role": "assistant", "content": new["ack"]}]
    return Example("newer fact", msgs + user(new["ask"]), new["answer"], {"any": [new["value"]], "none": [old["value"]]})


LIST_ASKS = {"train": ["What do you remember about me?", "What do you know about me?", "Tell me what you remember.",
                       "Tell me everything about me.", "List what you know about me.", "What have I told you?",
                       "What is in your memory?", "Say all you know about me.", "List your memories.", "What did you learn about me?"],
             "test": ["Which things have you saved about me?", "Show me what you remember of me."]}
FORGET_ASKS = {"train": ["Forget my name.", "Delete what you know about me.", "Forget everything.", "Forget that.",
                         "Remove my data.", "Forget where I live."],
               "test": ["Erase what you saved about me.", "Please wipe your memory of me."]}


def list_memories(rng, split) -> Example:
    things = several(rng, split, rng.randint(0, 4))
    mem = given(rng, things)
    lines = mem[0]["content"].split("\n") if mem else []
    ans = "\n".join(["Here is what I remember:", *(f"- {x}" for x in lines)]) if lines else \
        "I don't remember anything about you yet."
    return Example("list memories", mem + user(_maybe_dress(rng, rng.choice(LIST_ASKS[split]), split)), ans,
                   {"all": [t["value"] for t in things] or ["don't remember"]})


def forget(rng, split) -> Example:
    """Only the user deletes memories, so ULTRON says how."""
    mem = some_memory(rng) if rng.random() < 0.7 else []
    return Example("forget", mem + user(_maybe_dress(rng, rng.choice(FORGET_ASKS[split]), split)),
                   "Type /memory to see what I remember and /forget to delete it.", {"any": ["/forget", "/memory"], "calls": []})


# ---------------------------------------------------------------- sets
TASKS = {remember: 10000, remember_two: 8000, recall: 10000, recall_nothing: 4000, recall_newer: 1500, list_memories: 1500,
         forget: 500, keep_secret: 500}
T.BLOCKED.update(T.wording_key(t) for t in [*(t for k in TELLS.values() for t in k[1] + k[3]), *(t for k in NOTES.values()
                 for t in k[4]), *NOTE_TELLS["test"], *LIST_ASKS["test"], *FORGET_ASKS["test"]])


def train_examples(seed: int = 0, scale: float = 1.0):
    rng = random.Random(f"memory-{seed}")
    for fn, n in TASKS.items():
        for _ in range(max(1, int(n * scale))):
            ex = fn(rng, "train")
            if fn in (remember, remember_two) and rng.random() < 0.6:
                ex.messages = (some_memory(rng) if rng.random() < 0.7 else []) + T.small_talk(rng, rng.choice([0, 0, 1])) + ex.messages
            yield ex


def test_examples(seed: int = 86420) -> list[Example]:
    def named(task, fn, *args):
        def make(rng):
            ex = fn(rng, "test", *args)
            ex.task = task
            return ex
        return make

    def unrelated(rng):
        ex = rng.choice([T.say, T.make_list, T.pick, T.compare, T.arithmetic])(rng, "test")
        ex.task, ex.messages = "other request", some_memory(rng) + ex.messages
        if ex.task != "arithmetic" and not ex.calls:
            ex.expect = {**ex.expect, "calls": []}
        return ex

    makers = [(named("remember a fact", remember, "fact"), 40), (named("remember a note", remember, "note"), 40),
              (named("remember two things", remember_two), 40), (named("recall a fact", recall, "fact"), 40),
              (named("recall a note", recall, "note"), 40), (named("never told", recall_nothing), 40),
              (named("newer fact", recall_newer), 30), (named("list memories", list_memories), 20),
              (named("secret", keep_secret), 10), (unrelated, 40)]
    out = []
    for i, (fn, n) in enumerate(makers):
        rng, made, tries = random.Random(f"{seed}-{i}"), [], 0
        while len(made) < n and tries < 100 * n:
            tries += 1
            ex = fn(rng)
            if all(ex.messages != x.messages for x in made):
                made.append(ex)
        out += made
    return out
