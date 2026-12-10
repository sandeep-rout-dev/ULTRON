"""ULTRON's own instruction tasks: generated here, automatically checkable.

Each task makes training conversations and test questions that never overlap:
* content is split by hash (a sum or list in the test set is never in training), and
* test questions use wordings that never appear in training (see BLOCKED).
So a good test score means the skill was learned, not the examples memorised.
The identity task is the exception: its answers are meant to be memorised, so
only its test wordings are new.

The tests themselves are frozen files in config/eval, so changing this module
cannot quietly change a score.
"""
from __future__ import annotations

import ast
import builtins
import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from ...agents import tools
from .sources import STORY_PROMPTS, STORY_TOPICS, a_or_an


BUILTINS = set(dir(builtins))
PRACTICE_TOOLS = {**tools.TOOLS, "remember": lambda text: "saved"}


def run_tool(call: str) -> str:
    return tools.run_tool(call, PRACTICE_TOOLS)


@dataclass
class Example:
    task: str
    messages: list[dict]        # ends with a user message
    answer: str                 # the reply to learn
    expect: dict                # what check() needs
    calls: list[str] = field(default_factory=list)      # tool calls to make before answering
    results: list[str] = field(default_factory=list)    # what they give; if left out, they are run

    def conversation(self) -> list[dict]:
        results = self.results or [run_tool(c) for c in self.calls]
        tools = [m for c, r in zip(self.calls, results, strict=True) for m in ({"role": "tool_call", "content": c},
                                                                               {"role": "tool_result", "content": r})]
        return self.messages + tools + [{"role": "assistant", "content": self.answer}]


def is_test(key: str) -> bool:
    """One key in ten belongs to the test set, decided by its hash."""
    return hashlib.blake2b(key.encode(), digest_size=4).digest()[0] % 10 == 0


def user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


NAMES = ("Tom Anna Ben Lily Sam Mia Max Sara Jack Lucy Leo Emma Dan Rose Tim Ella Joe Amy Nick Zoe Ravi Priya Arjun "
         "Meera Omar Aisha Kai Yuki Carlos Maria Ivan Nina Peter Grace Adam Ruth Oscar Clara Hugo Ivy").split()
MORE_NAMES = ("Rahul Neha Vikram Pooja Amit Kiran Deepa Suresh Anita Rohan Kavya Aditya Sneha Manoj David John "
              "Mary Paul Linda Mark Susan Kevin Laura Brian Karen Steven Helen Eric Julia Fatima Hassan Layla Yusuf "
              "Chen Wei Mei Hiro Sakura Pedro Sofia Diego Elena Luca Giulia Pierre Marie Hans Greta Olga Boris Noah "
              "Olivia Liam Ava Ethan Chloe Daniel Hannah Isaac Molly").split()
COLORS = "red blue green yellow black white pink purple orange brown".split()
OBJECTS = ("ball kite hat book cup car bag doll pen box bike lamp chair shirt boat drum phone coat spoon clock "
           "basket blanket toy scarf").split()
PLACES = "kitchen garden school park library bedroom shop beach forest office".split()
WORDS = list(dict.fromkeys((
    "apple river happy stone window music garden yellow tiger mountain paper silver ocean bread candle forest "
    "summer pencil rabbit cloud butter castle orange bridge winter flower planet dragon market button lemon "
    "island mirror pocket rocket shadow soldier ticket tunnel village basket cherry dinner engine feather "
    "hammer jacket kitten ladder monkey needle parrot quiet rainbow saddle table umbrella violin wagon zebra "
    "green quick brave little warm bright gentle sleepy clever tall house water light friend school door "
    "bird horse train clock bottle finger letter doctor circle sister simple strong golden open "
    "early heavy empty plastic number street camera kitchen blanket morning picture sugar hello").split()))
CATEGORIES = {
    "animals": "dog cat horse cow lion tiger bear rabbit monkey elephant mouse fox wolf pig sheep goat".split(),
    "colors": "red blue green yellow black white pink purple orange brown gray".split(),
    "fruits": "apple banana orange grape mango pear peach lemon cherry strawberry".split(),
    "vegetables": "carrot potato onion tomato pea corn cabbage spinach pumpkin broccoli".split(),
    "toys": "ball doll kite car train puzzle blocks teddy robot drum".split(),
    "drinks": "water milk juice tea coffee lemonade soda".split(),
    "birds": "eagle owl parrot duck robin crow swan penguin pigeon".split(),
    "vehicles": "car bus train truck bike boat plane van ship".split(),
    "clothes": "shirt hat coat shoes socks dress scarf gloves jacket".split(),
    "body parts": "hand foot head arm leg nose ear eye mouth knee".split(),
    "countries": "India China France Japan Brazil Canada Egypt Spain Italy Mexico".split(),
    "cities": "London Paris Tokyo Delhi Mumbai Rome Berlin Cairo Sydney Moscow".split(),
    "sports": "football cricket tennis hockey swimming running golf boxing".split(),
    "jobs": "teacher doctor farmer driver cook nurse pilot artist".split(),
    "flowers": "rose lily tulip daisy sunflower lotus".split(),
    "days": "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split(),
    "months": "January February March April May June July August September October November December".split(),
    "insects": "ant bee fly butterfly wasp beetle".split(),
    "subjects": "math science history art music English".split(),
    "shapes": "circle square triangle star oval rectangle".split(),
}
NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five"}

# ---------------------------------------------------------------- wording
# The first chat model was tested on these. Training keeps avoiding them, so that test stays meaningful.
V1_TEST_WORDINGS = [
    "Please work out {e}.", "Can you tell me what {e} is?", "Please say: {x}", "Copy this: {x}",
    "Please list {n} {c}.", "I need {n} {c}.", "Here is a list: {x}. What is the {p} word?",
    "Tell me the {p} word of: {x}", "Please count from {a} up to {b}.", "Write the numbers from {a} to {b}.",
    "Tell me which is {w}: {a} or {b}.", "Between {a} and {b}, which is {w}?", "Read this: {t} {q}",
    "Can you remember my name?", "Who am I?", "Do you remember my favorite color?", "Do you remember my pet?",
    "Do you remember my favorite food?", "Please write me a story about a {x}.",
    "Could you tell a short story about a {x}?", "What are you called?", "May I know your name?",
    "Can you tell me your name?", "Are you a real person?", "Describe yourself.", "Are you a machine?",
    "Who is your creator?", "Who developed you?", "Are you Cortana?", "Are you Claude?", "Hello there", "Hi ULTRON!",
    "Good afternoon", "How are things?", "How do you do?", "Are you doing well?", "Thank you so much!", "Many thanks",
    "Goodbye ULTRON", "See you tomorrow", "What are your skills?", "What kind of things can you do?",
    "Tell me the time.", "How is the weather outside?", "What day is it today?"]

ASK_ANY = ["ULTRON, ", "Hey, ", "Okay, ", "Now, ", "So, ", "Next: ", "Hey ULTRON, "]
ASK_FOR = ["Please ", "Can you ", "Could you ", "Can you please ", "Would you ", "I want you to ", "Now ",
           "Could you please ", "I'd like you to "]
VERBS = set("calculate solve work find do tell compute answer help add take subtract say repeat write type name list "
            "give pick choose count compare make introduce look "
            # chat v8: the computer's verbs too, so "Can you press OK in Paint?" is practised as well
            "open start launch press click hit install run close end kill push commit check show read enter set "
            "change stop".split())


def wording_key(t: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9{} ]", " ", t.lower()).split())


def _lower_first(t: str) -> str:
    return t if re.match(r"I\b|ULTRON", t) else t[:1].lower() + t[1:]


def dress(rng, t: str) -> str:
    """Vary a training wording the way people do: politeness, no capitals, no full stop.
    A result that is a test wording is thrown away."""
    while True:
        out, first = t, t.split()[0]
        r, question = rng.random(), t.endswith("?")
        if r < 0.2 and not question and first.lower().strip(":,") in VERBS:
            out = rng.choice(ASK_FOR) + _lower_first(out)
            if out.startswith(("Can", "Could", "Would")) and out.endswith("."):
                out = out[:-1] + "?"
        elif r < 0.32 and first[0].isalpha():
            out = rng.choice(ASK_ANY) + _lower_first(out)
        if rng.random() < 0.06 and out.endswith((".", "?")):
            out = f"{out[:-1]}, please{out[-1]}"
        if rng.random() < 0.15:
            out = re.sub(r"[.?!]$", "", out)
        if rng.random() < 0.15:
            out = out.lower()
        if wording_key(out) not in BLOCKED:
            return out


def worded(rng, options: dict, split: str) -> str:
    t = rng.choice(options[split])
    return dress(rng, t) if split == "train" else t


# ---------------------------------------------------------------- identity and small talk
IDENTITY = {
    "name": dict(
        train=["What is your name?", "Who are you?", "What's your name?", "Tell me your name.", "Your name?",
               "What should I call you?", "what is ur name", "who r u", "Do you have a name?", "Give me your name.",
               "Say your name.", "I don't know your name.", "What name do you go by?", "And you are?"],
        test=["Which name were you given?", "Sorry, what was your name again?", "How should I address you?"],
        answers=["I am ULTRON.", "My name is ULTRON.", "I'm ULTRON, an AI assistant."], must=["ultron"]),
    "what": dict(
        train=["What are you?", "Are you a robot?", "Are you a human?", "Are you a person?", "Are you an AI?",
               "Introduce yourself.", "Tell me about yourself.", "Are you alive?", "Are you real?",
               "Are you a computer?", "What kind of thing are you?", "Is this a bot?"],
        test=["Am I talking to a human?", "What exactly are you?", "Are you some kind of computer program?"],
        answers=["I am ULTRON, a small AI assistant that was built from scratch.",
                 "I'm ULTRON, an AI assistant. I am a computer program, not a person."], must=["ultron", "ai "]),
    "maker": dict(
        train=["Who made you?", "Who created you?", "Who built you?", "How were you made?", "Where do you come from?",
               "Who is your maker?", "Who trained you?", "Where were you made?", "Tell me who made you.",
               "Who wrote your code?"],
        test=["Who came up with you?", "Which person built you?"],
        answers=["I was built from scratch by my developer and trained on a laptop.",
                 "My developer built me from scratch and trained me on a laptop."], must=["developer", "scratch", "laptop"]),
    "other_ai": dict(
        train=["Are you ChatGPT?", "Are you Siri?", "Are you Alexa?", "Are you Google?", "Is your name Alexa?",
               "Are you Gemini?", "You are Siri, right?", "Is your name ChatGPT?", "Are you Copilot?"],
        test=["Aren't you Alexa?", "I think you are Bixby."],
        answers=["No, I am ULTRON.", "No. My name is ULTRON."], must=["ultron"]),
    "hello": dict(
        train=["Hello", "Hi", "Hey", "Hello!", "Hi there", "Hey ULTRON", "hello ultron", "hi", "Good morning",
               "Good evening", "Good morning!", "Good evening ULTRON", "Hey there", "Good day", "yo", "Hi!",
               "Good morning ULTRON", "hello hello"],
        test=["Hey there ULTRON", "Good day to you", "Greetings!"],
        answers=["Hello! How can I help you?", "Hi! What can I do for you?"], must=["hello", "hi", "help"]),
    "how_are_you": dict(
        train=["How are you?", "How are you doing?", "How's it going?", "How are you today?", "how r u",
               "Are you okay?", "How do you feel?", "Are you well?", "How is your day?", "how are u doing"],
        test=["How have you been?", "Is everything okay with you?", "Feeling good today?"],
        answers=["I'm doing well, thank you! How can I help you?", "I'm well, thanks for asking!"],
        must=["well", "fine"]),
    "thanks": dict(
        train=["Thank you", "Thanks", "Thanks a lot!", "Thank you very much.", "thx", "Great, thanks!",
               "Thanks ULTRON", "ok thanks", "Thank you for your help.", "Nice, thank you!"],
        test=["I really appreciate it, thanks.", "Cool, thank you ULTRON"],
        answers=["You're welcome!", "You're welcome! I'm happy to help."], must=["welcome", "happy to help"]),
    "bye": dict(
        train=["Bye", "Goodbye", "See you later", "Good night", "Bye bye", "I have to go now.", "See you",
               "Bye ULTRON", "Good night ULTRON", "I am leaving.", "Talk to you later.", "see ya"],
        test=["See you soon", "Okay bye for now", "I need to leave now."],
        answers=["Goodbye! Have a nice day.", "See you later!"], must=["bye", "goodbye", "see you", "good night"]),
    "can_do": dict(
        train=["What can you do?", "How can you help me?", "What are you good at?", "Help", "What do you know?",
               "What can I ask you?", "What are you able to do?", "Tell me what you can do.", "What is your job?",
               "How can I use you?"],
        test=["What sort of help can you give?", "Which tasks can you do?"],
        answers=["I can chat, tell stories, make short lists and do small sums. I am still learning, so I make mistakes."],
        must=["stories", "chat", "lists", "sums"]),
    "cannot": dict(
        train=["What time is it?", "What is the weather today?", "What's the date today?", "Is it raining outside?",
               "What is in the news today?", "Can you see me?", "What is the time?", "What's the weather?",
               "What is today's date?", "Will it rain tomorrow?", "Open my email.", "Play some music.",
               "Call my friend.", "Can you hear me?", "What month is it?"],
        test=["Is it sunny right now?", "What's the time now?", "Which day of the week is today?"],
        answers=["I can't do that yet.", "Sorry, I can't do that yet."], must=["can't", "cannot", "sorry"]),
}
PLAIN_INTENTS = {"hello", "thanks", "bye"}               # politeness words would sound odd here


AGENT = False           # from chat v5 on (Phase 9), ULTRON has a clock and can open programs
NOW_IT_CAN = re.compile("time|date|month", re.I)


def made_up(rng) -> str:
    """A word nobody has seen, so that it can only be copied."""
    return "".join(rng.choice("bcdfghjklmnprstvz") + rng.choice("aeiou") for _ in range(rng.randint(2, 3))) + rng.choice(["", "", "n", "l", "r", "s"])


def identity(rng, split):
    intent = rng.choice(list(IDENTITY))
    d = IDENTITY[intent]
    if AGENT and intent == "cannot":
        d = {**d, "train": [q for q in d["train"] if not (NOW_IT_CAN.search(q) and "weather" not in q)]}
    if AGENT and intent == "can_do":
        d = {**d, "answers": ["I can chat, tell stories, do sums, remember things, look after files and lists, and open apps. I am still learning, so I make mistakes."]}
    q = rng.choice(d[split]) if intent in PLAIN_INTENTS else worded(rng, d, split)
    return Example("identity", user(q), rng.choice(d["answers"]), {"any": d["must"]})


# ---------------------------------------------------------------- arithmetic
SUM_PROMPTS = {"train": ["What is {e}?", "{e} = ?", "Calculate {e}.", "{e}", "Solve {e}.", "How much is {e}?", "{e} =",
                         "What is {e}?", "Work out {e}.", "What does {e} equal?", "What's {e}?", "Find {e}.", "{e}?",
                         "Do this sum: {e}", "Tell me the answer to {e}.", "Compute {e}.", "Answer this: {e}",
                         "Do you know what {e} is?", "Help me with {e}.", "What do you get from {e}?",
                         "Tell me {e}.", "The sum is {e}. What is the answer?",
                         "Evaluate {e}.", "{e} is what?", "{e} equals?", "What would {e} be?", "Any idea what {e} is?", "Figure out {e}.",
                         "My teacher asked me {e}.", "I am stuck on {e}.", "Show me the answer for {e}.", "{e}, what is that?",
                         "What answer does {e} have?", "The question is {e}", "I got {e} in my exam. What is the answer?", "Check {e} for me.",
                         "If I do {e}, what is the answer?", "I have to find {e}.", "Let us do {e}.", "What should I write for {e}?",
                         "Can {e} be worked out?", "Use the calculator: {e}", "Maths question: {e}", "What number is {e}?", "Is it hard to do {e}?",
                         "{e} please", "How about {e}?", "Try {e}.", "I want the answer of {e}.", "Let me see the result: {e}",
                         "I don't know {e}.", "Nobody here knows {e}.", "Find the value of {e}.", "Give the answer: {e}"],
               "test": ["How much do I get for {e}?", "I need to know {e}.", "Quick question, {e} makes what?"]}
SUM_IN_WORDS = {"+": ["What is {a} plus {b}?", "Add {a} and {b}.", "What do {a} and {b} make?", "{a} plus {b}"],
                "-": ["What is {a} minus {b}?", "Take {b} away from {a}.", "Subtract {b} from {a}.", "{a} minus {b}"]}


# other ways people write a sum; the calculator always gets + - * /
TIMES, DIVIDE = [" x ", " * ", " × ", "*", "x", " times "], [" / ", " ÷ ", "/", " divided by "]


def small_sum(rng, split):
    """Addition and subtraction up to 99. Which ones are kept for testing has never changed."""
    top = rng.choice([9, 20, 99, 99])
    while True:
        a, b, op = rng.randint(0, top), rng.randint(0, top), rng.choice("+-")
        if op == "-":
            a, b = (a, a) if rng.random() < 0.06 else (max(a, b), min(a, b))
        key = f"{min(a, b)}+{max(a, b)}" if op == "+" else f"{a}-{b}"   # 3+5 and 5+3 share a split
        if is_test("sum" + key) == (split == "test"):
            return f"{a} {op} {b}"


def big_sum(rng, split):
    while True:
        a, b = (rng.randint(10 ** (d - 1), 10 ** d - 1) for d in rng.choices([2, 3, 3, 4, 5, 6], k=2))
        op = rng.choice("+-")
        if op == "-" and rng.random() < 0.8:
            a, b = max(a, b), min(a, b)
        if max(a, b) > 99 and is_test(f"big{a}{op}{b}") == (split == "test"):
            return f"{a} {op} {b}"


def times_sum(rng, split):
    while True:
        a, b = rng.randint(1, rng.choice([12, 12, 99, 999])), rng.randint(1, rng.choice([12, 12, 99]))
        op = rng.choice("*/")
        if op == "/" and rng.random() < 0.8:
            a *= b
        if is_test(f"times{a}{op}{b}") == (split == "test"):
            return f"{a} {op} {b}"


def long_sum(rng, split):
    """Three numbers, brackets or decimals."""
    while True:
        a, b, c = (rng.randint(1, rng.choice([12, 50, 99])) for _ in range(3))
        o1, o2 = rng.choice("+-*"), rng.choice("+-*")
        e = rng.choice([f"{a} {o1} {b} {o2} {c}", f"({a} {o1} {b}) {o2} {c}", f"{a} {o1} ({b} {o2} {c})",
                        f"{a / 10} {o1} {b / 10}", f"{a}.{b:02d} {o1} {c}"])
        if is_test("long" + e) == (split == "test"):
            return e


SUMS = {"small": small_sum, "big": big_sum, "times": times_sum, "long": long_sum}


def as_typed(rng, e: str) -> str:
    """The sum as a person might type it."""
    e = e.replace(" * ", rng.choice(TIMES)).replace(" / ", rng.choice(DIVIDE))
    if rng.random() < 0.06:
        e = re.sub(r"\d{4,}", lambda m: f"{int(m[0]):,}" if "." not in m[0] else m[0], e)
    return e if rng.random() < 0.8 or re.search("[a-z]{2}", e) else e.replace(" ", "")


def arithmetic(rng, split, kind=None, prompts=None):
    e = SUMS[kind or rng.choice(["small"] * 8 + ["big"] * 4 + ["times"] * 5 + ["long"] * 3)](rng, split)
    if split == "train" and rng.random() < 0.004:
        e = f"{rng.randint(0, 99)} / 0"
    simple = re.fullmatch(r"(\d+) ([+-]) (\d+)", e)
    if split == "train" and simple and rng.random() < 0.12:
        q = dress(rng, rng.choice(SUM_IN_WORDS[simple[2]])).format(a=simple[1], b=simple[3])
    else:
        q = worded(rng, prompts or SUM_PROMPTS, split).format(e=as_typed(rng, e))
    # "Subtract 3 from 8" gives the numbers the other way round, but the calculator still gets 8 - 3
    call = f"calculator: {e}"
    result = run_tool(call)
    answer = "You can't divide by zero." if result.startswith("error") else f"{e} = {result}"
    return Example("arithmetic", user(q), answer, {"number": float(result)} if "error" not in result else {"any": ["can't"]},
                   [call])


# ---------------------------------------------------------------- following simple instructions
SAY_PROMPTS = {"train": ["Say {x}.", "Repeat after me: {x}", "Repeat: {x}", "Say this: {x}", "Please repeat: {x}",
                         "Write the words: {x}", "Write {x}.", "Say the words {x}.", "Type this: {x}",
                         "Repeat the words {x}."],
               "test": ["Echo these words: {x}", "Just give me back the words {x}"]}


def say(rng, split):
    while True:
        x = " ".join(rng.sample(WORDS, rng.randint(1, 4)))
        if is_test("say" + x) == (split == "test"):
            break
    return Example("repeat", user(worded(rng, SAY_PROMPTS, split).format(x=x)), x, {"exact": x})


LIST_PROMPTS = {"train": ["Name {n} {c}.", "List {n} {c}.", "Give me {n} {c}.", "Tell me {n} {c}.", "Can you name {n} {c}?",
                          "Make a list of {n} {c}.", "What are {n} {c}?", "Give me a list of {n} {c}.", "{n} {c}",
                          "Say {n} {c}.", "I want {n} {c}.", "Find me {n} {c}.", "Do you know {n} {c}?"],
                "test": ["Which {n} {c} can you think of?", "Write down {n} {c}."]}


def make_list(rng, split):
    while True:
        c, n = rng.choice(list(CATEGORIES)), rng.randint(2, 5)
        if is_test(f"list{n}{c}") == (split == "test"):
            break
    shown = rng.choice([str(n), NUMBER_WORDS[n]])
    # Items follow a fixed order from a random start. In random order the model cannot
    # tell which item comes next, and taking the likeliest each time repeats itself.
    pool = CATEGORIES[c]
    start = rng.randrange(len(pool))
    items = [pool[(start + i) % len(pool)] for i in range(n)]
    return Example("list", user(worded(rng, LIST_PROMPTS, split).format(n=shown, c=c)),
                   "\n".join(f"{i}. {w}" for i, w in enumerate(items, 1)),
                   {"list": n, "from": [w.lower() for w in pool]})


PICK_PROMPTS = {"train": ["Which word is {p} in this list: {x}?", "What is the {p} word: {x}?", "Pick the {p} word: {x}",
                          "{x}. Which word is {p}?", "Look at these words: {x}. Which one is {p}?",
                          "Find the {p} word: {x}", "My words are {x}. What is the {p} one?",
                          "Choose the {p} word from {x}.", "Give me the {p} word in {x}.",
                          "The list is {x}. Say the {p} word."],
                "test": ["From {x}, tell me the {p} one.", "I wrote {x}. Which of them comes {p}?"]}


def pick(rng, split):
    while True:
        ws = rng.sample(WORDS, rng.randint(3, 5))
        if is_test("pick" + " ".join(ws)) == (split == "test"):
            break
    p, i = rng.choice([("first", 0), ("last", -1), ("second", 1)])
    return Example("pick", user(worded(rng, PICK_PROMPTS, split).format(p=p, x=", ".join(ws))), ws[i],
                   {"any": [ws[i]], "none": [w for w in ws if w != ws[i]]})


COUNT_PROMPTS = {"train": ["Count from {a} to {b}.", "Can you count from {a} to {b}?", "Count {a} to {b}.",
                           "Count up from {a} to {b}.", "List the numbers from {a} to {b}.", "Say the numbers {a} to {b}.",
                           "Give me the numbers {a} through {b}.", "Numbers from {a} to {b}",
                           "Count to {b}, starting from {a}.", "What are the numbers from {a} to {b}?",
                           "Start at {a} and count to {b}.", "Show the numbers from {a} to {b}.", "All numbers from {a} to {b}",
                           "Count for me, {a} to {b}.", "I want the numbers {a} to {b}.", "Keep counting from {a} to {b}.",
                           "Give me every number between {a} and {b}, with both ends.", "Count: {a} to {b}",
                           "Which numbers come from {a} to {b}?", "Say each number from {a} to {b}.", "Count up: {a}, then on to {b}",
                           "Tell me all the numbers from {a} to {b}.", "{a} to {b}", "{a} to {b}, please count.", "Start with {a} and stop at {b}.",
                           "Print {a} through {b}.", "Give me {a} to {b}.", "Can you do the numbers {a} to {b}?", "Numbers: {a} to {b}",
                           "I need to count from {a} to {b}.", "Let us count. We start at {a} and end at {b}.", "Recite {a} to {b}.",
                           "How do you count from {a} to {b}?", "From {a} to {b}, name the numbers.", "After {a}, count on to {b}. Say {a} too.",
                           "Help me count from {a} to {b}.", "Read out {a} to {b}."],
                 "test": ["Show me every number from {a} until {b}.", "Begin at {a} and keep counting to {b}."]}


def count(rng, split):
    while True:
        a = rng.randint(1, 40)
        b = a + rng.randint(2, 9)
        if is_test(f"count{a}-{b}") == (split == "test"):
            break
    return Example("count", user(worded(rng, COUNT_PROMPTS, split).format(a=a, b=b)),
                   ", ".join(map(str, range(a, b + 1))), {"ints": list(range(a, b + 1))})


CMP_PROMPTS = {"train": ["Which is {w}, {a} or {b}?", "Which number is {w}: {a} or {b}?", "What is {w}, {a} or {b}?",
                         "{a} or {b}, which is {w}?", "Pick the {w} number: {a} or {b}", "Find the {w} number: {a}, {b}",
                         "Compare {a} and {b}. Which is {w}?", "Out of {a} and {b}, which one is {w}?",
                         "Which one is {w}? {a} or {b}?", "Look at {a} and {b}. Which number is {w}?",
                         "Give me the {w} one: {a} or {b}", "Tell me the {w} of {a} and {b}.", "The numbers are {a} and {b}. Which is {w}?",
                         "I see {a} and {b}. Say the {w} number.", "{a} and {b}: which is {w}?", "Which is the {w} number, {a} or {b}?",
                         "There are two numbers, {a} and {b}. Find the {w} one.", "Choose the {w} of these: {a}, {b}", "Say the {w} one: {a}, {b}",
                         "We have {a} and {b}. What is the {w} number?", "{w}: {a} or {b}?"],
               "test": ["I have {a} and {b}. Show me the {w} one.", "Of the numbers {a} and {b}, what is the {w} one?"]}


def compare(rng, split):
    while True:
        a, b = rng.randint(0, 100), rng.randint(0, 100)
        if a != b and is_test(f"cmp{min(a, b)},{max(a, b)}") == (split == "test"):
            break
    w = rng.choice(["bigger", "smaller"])
    ans = max(a, b) if w == "bigger" else min(a, b)
    return Example("compare", user(worded(rng, CMP_PROMPTS, split).format(w=w, a=a, b=b)), f"{ans} is {w}.",
                   {"first_int": ans})


# ---------------------------------------------------------------- using what the user said
READ_PROMPTS = {"train": ["{t} {q}", "{t}\n{q}", "{t} {q}", "{t}\n\n{q}", "Look: {t} {q}", "I will tell you something. {t} {q}",
                          "{t} Now tell me: {q}", "Text: {t}\n{q}", "{q}\n{t}"],
                "test": ["Here are some facts. {t} My question is: {q}", "Story: {t} Question: {q}"]}


def reading(rng, split):
    while True:
        (n1, n2), (c1, c2) = rng.sample(NAMES, 2), rng.sample(COLORS, 2)
        (o1, o2), (p1, p2) = rng.sample(OBJECTS, 2), rng.sample(PLACES, 2)
        # "color" and "who" are the harder kinds, so training has more of them
        kind = rng.choice(["color", "who", "what", "where"] + (["color", "who"] if split == "train" else []))
        if is_test(f"read{n1}{n2}{c1}{c2}{o1}{o2}{p1}{p2}{kind}") == (split == "test"):
            break
    if kind == "where":
        text = f"{n1} is in the {p1}. {n2} is in the {p2}."
    else:
        text = f"{n1} has a {c1} {o1}. {n2} has a {c2} {o2}."
    n, c, o, p, other = rng.choice([(n1, c1, o1, p1, (n2, c2, o2, p2)), (n2, c2, o2, p2, (n1, c1, o1, p1))])
    q, a, must, wrong = {
        "color": (f"What color is the {o}?", f"The {o} is {c}.", c, other[1]),
        "who": (f"Who has the {o}?", f"{n} has the {o}.", n, other[0]),
        "what": (f"What does {n} have?", a_or_an(f"{n} has a {c} {o}."), o, other[2]),
        "where": (f"Where is {n}?", f"{n} is in the {p}.", p, other[3]),
    }[kind]
    # No dress() here: the sentences must stay as they are.
    prompt = rng.choice(READ_PROMPTS[split]).format(t=a_or_an(text), q=q)
    return Example("reading", user(prompt), a, {"any": [must], "none": [wrong]})


# kind -> (values, how the user says it, reply, questions, answer, what is missing if it was never said)
FACTS = {
    "name": (NAMES + MORE_NAMES, ["My name is {x}.", "I am {x}.", "Hi, I'm {x}.", "You can call me {x}.", "I'm called {x}."],
             "Nice to meet you, {x}!",
             {"train": ["What is my name?", "What's my name?", "Do you know my name?", "Tell me my name.", "Say my name.",
                        "My name is?", "What did I say my name was?", "What do people call me?"],
              "test": ["Which name did I give you?", "Have you forgotten my name?"]},
             "Your name is {x}.", "your name"),
    "color": (COLORS + ["gray", "gold", "silver", "violet"],
              ["My favorite color is {x}.", "I like the color {x}.", "The color I like best is {x}."],
              "That is a nice color!",
              {"train": ["What is my favorite color?", "Which color do I like?", "Tell me my favorite color.",
                         "What color do I like?", "Do you know my favorite color?"],
               "test": ["Which color did I say I like?"]},
              "Your favorite color is {x}.", "your favorite color"),
    "pet": (CATEGORIES["animals"] + ["parrot", "hamster", "turtle", "fish", "snake", "frog", "duck", "lizard"],
            ["I have a pet {x}.", "My pet is a {x}.", "At home I keep a {x}."], "That is a lovely pet!",
            {"train": ["What pet do I have?", "What is my pet?", "Tell me what my pet is.", "Which animal do I have?",
                       "What kind of pet do I have?"],
             "test": ["What animal did I say I keep?"]},
            "You have a pet {x}.", "what pet you have"),
    "food": (CATEGORIES["fruits"] + ["pizza", "rice", "soup", "bread", "cake", "pasta", "cheese", "salad", "noodles",
                                     "chicken", "chocolate", "curry", "eggs"],
             ["My favorite food is {x}.", "I love to eat {x}.", "The food I like best is {x}."], "That sounds tasty!",
             {"train": ["What is my favorite food?", "What do I love to eat?", "Which food do I like?",
                        "Tell me my favorite food.", "What food do I like best?"],
              "test": ["Which food did I tell you I like?"]},
             "Your favorite food is {x}.", "your favorite food"),
    "city": (CATEGORIES["cities"] + "Chennai Lagos Lima Oslo Dublin Dubai Madrid Boston Chicago Toronto Kolkata "
             "Pune Jaipur Goa".split(),
             ["I live in {x}.", "My home is in {x}.", "I am from {x}."], "That is a nice place!",
             {"train": ["Where do I live?", "Which city do I live in?", "Where is my home?", "Tell me where I live."],
              "test": ["Which place did I say I live in?"]},
             "You live in {x}.", "where you live"),
    "age": ([str(i) for i in range(7, 80)], ["I am {x} years old.", "My age is {x}."], "Thank you for telling me!",
            {"train": ["How old am I?", "What is my age?", "Do you know how old I am?", "Tell me my age."],
             "test": ["How many years old did I say I am?"]},
            "You are {x} years old.", "how old you are"),
    "friend": (NAMES + MORE_NAMES, ["My best friend is {x}.", "My best friend is called {x}."], "You have a good friend!",
               {"train": ["Who is my best friend?", "What is my best friend's name?", "Tell me who my best friend is."],
                "test": ["Which person is my best friend?"]},
               "Your best friend is {x}.", "who your best friend is"),
    "job": (CATEGORIES["jobs"] + ["student", "singer", "baker", "lawyer", "builder", "writer", "painter", "tailor",
                                  "dentist", "waiter", "judge", "soldier"],
            ["I work as a {x}.", "I am a {x}.", "My job is being a {x}."], "That is a good job!",
            {"train": ["What is my job?", "What do I do for work?", "What do I work as?", "Tell me my job."],
             "test": ["Which job did I say I do?"]},
            "You are a {x}.", "what your job is"),
}


SAVE_FACTS = False      # from chat v4 on (Phase 8), being told a fact also saves it


def tell(rng, kind, split):
    """The user states a fact -> (its value, the messages)"""
    values, tells, ack, *_ = FACTS[kind]
    x = rng.choice([v for v in values if is_test(f"mem{kind}{v}") == (split == "test")])
    save = []
    unsaved = AGENT and rng.random() < 0.35              # what was said counts, even if it was never saved
    if SAVE_FACTS and split == "train" and not unsaved:
        saved = "Your job is {x}." if kind == "job" else FACTS[kind][4]
        save = [{"role": "tool_call", "content": f"remember: {a_or_an(saved.format(x=x))}"},
                {"role": "tool_result", "content": "saved"}]
    return x, user(a_or_an(rng.choice(tells).format(x=x))) + save + [{"role": "assistant", "content": ack.format(x=x),
                                                                               **({"train": False} if unsaved else {})}]


def small_talk(rng, n: int, tools: bool = True) -> list[dict]:
    """n unrelated exchanges, always from training. tools=False leaves out anything that uses one."""
    out = []
    while n:
        ex = rng.choice(SINGLE)(rng, "train")
        if ex.calls and not tools:
            continue
        n -= 1
        conv = ex.conversation()
        if ex.calls and rng.random() < 0.25:
            # A sum once answered without the calculator (as older chats did) must not stop ULTRON using it now.
            conv = ex.messages + [{"role": "assistant", "content": ex.answer, "train": False}]
        out += conv
    return out


def memory(rng, split):
    """The user says one or two things, the subject may change, then one is asked about."""
    told = [(k, *tell(rng, k, split)) for k in rng.sample(list(FACTS), rng.choice([1, 1, 2]))]
    msgs = [m for _, _, part in told for m in part] + small_talk(rng, rng.choice([0, 0, 1, 1, 2, 3]))
    kind, x, _ = rng.choice(told)
    wrong = [v for k, v, _ in told if k != kind and v != x]
    return Example("memory", msgs + user(worded(rng, FACTS[kind][3], split)), a_or_an(FACTS[kind][4].format(x=x)),
                   {"any": [x], "none": wrong + ["haven't told"], "start": ["you", x.lower()]})


def unknown(rng, split):
    """The user asks about something they never said. The honest answer is that ULTRON doesn't know."""
    kind, *others = rng.sample(list(FACTS), rng.choice([1, 1, 2, 3]))
    msgs = [m for k in others for m in tell(rng, k, split)[1]] + small_talk(rng, rng.choice([0, 0, 1, 2]))
    return Example("unknown", msgs + user(worded(rng, FACTS[kind][3], split)), f"You haven't told me {FACTS[kind][5]} yet.",
                   {"any": ["haven't told", "have not told", "don't know", "didn't tell", "not sure"]})


def mixed(rng, split):
    """Training only: an ordinary conversation, several different requests in a row."""
    last = rng.choice(SINGLE)(rng, split)
    return Example(last.task, small_talk(rng, rng.randint(1, 4)) + last.messages, last.answer, last.expect, last.calls)


def story(rng, split):
    """Test only: training stories come from sources.story_conversations."""
    x = rng.choice(STORY_TOPICS[split])
    return Example("story", user(a_or_an(rng.choice(STORY_PROMPTS[split]).format(x=x))), "", {"story": x})


WORDINGS = [SUM_PROMPTS, SAY_PROMPTS, LIST_PROMPTS, PICK_PROMPTS, COUNT_PROMPTS, CMP_PROMPTS, READ_PROMPTS, STORY_PROMPTS,
            *IDENTITY.values(), *(f[3] for f in FACTS.values())]
BLOCKED = {wording_key(t) for t in V1_TEST_WORDINGS + [t for d in WORDINGS for t in d["test"]]}

# the requests that make sense at any point of a conversation (sums are the hardest, so they come up more)
SINGLE = [identity, arithmetic, arithmetic, arithmetic, say, make_list, pick, pick, count, count, compare, reading]

# task -> (generator, how many training conversations)
TASKS = {"identity": (identity, 3000), "arithmetic": (arithmetic, 15000), "repeat": (say, 3000),
         "list": (make_list, 4000), "pick": (pick, 5000), "count": (count, 7000), "compare": (compare, 7000),
         "reading": (reading, 9000), "memory": (memory, 6000), "unknown": (unknown, 3000)}
MIXED = 12000


def train_examples(seed: int = 0, scale: float = 1.0):
    rng = random.Random(seed)
    for fn, n in [*TASKS.values(), (mixed, MIXED)]:
        for _ in range(max(1, int(n * scale))):
            yield fn(rng, "train")


def test_examples(per_task: int = 30, seed: int = 2468) -> list[Example]:
    """Test questions. Duplicates are skipped while there are enough distinct ones."""
    out = []
    for name, fn in [*((k, f) for k, (f, _) in TASKS.items()), ("story", story)]:
        rng = random.Random(f"{seed}-{name}")            # changing one task leaves the others' questions alone
        seen, tries = [], 0
        while len(seen) < per_task and tries < 50 * per_task:
            tries += 1
            ex = fn(rng, "test")
            if all(ex.messages != s.messages for s in seen):
                seen.append(ex)
        out += seen
    return out


def mid_chat(examples: list[Example], seed: int = 1357, tools: bool = True) -> list[Example]:
    """The same questions, asked after three unrelated exchanges."""
    rng = random.Random(seed)
    return [Example(f"{e.task} (mid-chat)", small_talk(rng, 3, tools) + e.messages, e.answer, e.expect, e.calls) for e in examples]


def save_test(path: Path, examples: list[Example]):
    rows = [{"task": e.task, "messages": e.messages, "expect": e.expect} for e in examples]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=0, ensure_ascii=False), encoding="utf-8")


def load_test(path: Path) -> list[Example]:
    return [Example(r["task"], r["messages"], "", r["expect"]) for r in json.loads(Path(path).read_text(encoding="utf-8"))]


def use_trained_phrasings():
    """Ask the test questions in wordings seen in training (the content stays unseen).

    The gap to the normal score shows how much is lost to new wording rather than
    to the skill itself. Identity has no unseen content, so it becomes pure recall.
    """
    for d in WORDINGS:
        d["test"] = d["train"]


# ---------------------------------------------------------------- marking
def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def _has(word: str, text: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(word.lower().strip())}(?!\w)", text.lower()) is not None


def same_code(a: str, b: str) -> bool:
    """Is it the same Python program, apart from layout and the names chosen? Never runs either."""
    def shape(src):
        tree, names = ast.parse(src), {}
        for n in ast.walk(tree):
            for f in ("id", "arg", "name"):
                v = getattr(n, f, None)
                if isinstance(v, str) and v not in BUILTINS:
                    setattr(n, f, names.setdefault(v, f"name{len(names)}"))
        return ast.dump(tree)
    try:
        return shape(a) == shape(b)
    except (SyntaxError, ValueError, RecursionError):
        return False


def check(ex: Example, output: str) -> bool:
    e = ex.expect
    ints = [int(x) for x in re.findall(r"\d+", output)]
    if "number" in e:
        # the last number must be the answer ("7 + 5 = 12", "12", "You have 12 pens.")
        found = re.findall(r"(?<![\d)])-?\d+(?:\.\d+)?", re.sub(r"(?<=\d),(?=\d{3})", "", output))
        return bool(found) and abs(float(found[-1]) - e["number"]) < 0.006
    if "all" in e:
        return all(_has(w, output) for w in e["all"])
    if "steps" in e:
        lines = [re.sub(r"^\s*(\d+[.)]|-|\*)\s*", "", ln) for ln in output.splitlines() if ln.strip()]
        return [_norm(ln) for ln in lines] == [_norm(s) for s in e["steps"]]
    if "code" in e:
        return same_code(output, e["code"])
    if "exact" in e:
        return _norm(output) == _norm(e["exact"])
    if "last_int" in e:
        # "7 + 5 = 12" and "12" are both right. "-" is skipped only as the minus of the sum.
        return bool(ints) and ints[-1] == e["last_int"] and not re.search(r"=\s*-", output)
    if "first_int" in e:
        return bool(ints) and ints[0] == e["first_int"]
    if "ints" in e:
        return ints == e["ints"]
    if "list" in e:
        items = [re.sub(r"^\s*(\d+[.)]|-|\*)\s*", "", ln).strip().lower() for ln in output.splitlines() if ln.strip()]
        if len(items) == 1:
            items = [w.strip(" .").lower() for w in re.split(r",|\band\b", items[0]) if w.strip(" .")]
        return len(items) == e["list"] and len(set(items)) == len(items) and all(w in e["from"] for w in items)
    if "story" in e:
        return len(output.split()) >= 40 and len(re.findall(rf"\b{e['story']}s?\b", output, re.I)) >= 2
    if "start" in e and not output.lower().strip().startswith(tuple(e["start"])):
        return False
    return any(_has(w, output) for w in e["any"]) and not any(_has(w, output) for w in e.get("none", []))
