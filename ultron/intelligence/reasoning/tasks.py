"""Reasoning tasks: word problems, number patterns, logic, planning and simple code.

As in instruction_tuning/tasks.py, test questions never overlap with training:
their content is split by hash and their wordings are never trained on. (The
code task has little content to vary, so there mostly the wording is new.)

Word problems and patterns are solved with the calculator. Two-step problems use
it twice, so ULTRON works one step at a time. Logic and planning use no tool.
"""
from __future__ import annotations

import random
import re

from . import word_problems
from ...agents.tools import calculate
from ...training.instruction_tuning import tasks as T
from ...training.instruction_tuning.sources import a_or_an
from ...training.instruction_tuning.tasks import Example, dress, is_test, user, worded

# ---------------------------------------------------------------- word problems
THINGS = ("apples pens books balls coins stickers marbles cards eggs cookies shells stamps pencils oranges toys beads "
          "stones flowers cups candies mangoes buttons bananas keys").split()
NUMBERS = ("zero one two three four five six seven eight nine ten eleven twelve").split()

# (problem, calculator steps, answer). {_} is the result of the step before, {r} the last result.
# {n} and {m} are names, {o} things, {p}/{P} he, she or they.
ADD = {"train": [
    ("{n} has {a} {o}. {P} gets {b} more. How many {o} does {n} have now?", "{n} has {r} {o}."),
    ("{n} has {a} {o} and {m} has {b} {o}. How many {o} do they have together?", "They have {r} {o}."),
    ("There are {a} {o} in the box. {n} puts in {b} more. How many {o} are in the box now?", "There are {r} {o} in the box."),
    ("{n} found {a} {o} in the morning and {b} in the evening. How many {o} did {p} find in all?", "{n} found {r} {o}."),
    ("{n} buys {a} {o}. Then {p} buys {b} more. How many {o} did {n} buy?", "{n} bought {r} {o}."),
    ("I have {a} {o}. My friend gives me {b} more. How many {o} do I have?", "You have {r} {o}."),
    ("A shop sold {a} {o} on Monday and {b} on Tuesday. How many {o} did it sell in total?", "It sold {r} {o}."),
    ("{n} had {a} {o}. {m} gave {n} {b} {o}. How many {o} does {n} have?", "{n} has {r} {o}."),
    ("If I have {a} {o} and buy {b} more, how many {o} do I have?", "You have {r} {o}."),
    ("{a} birds are in a tree. {b} more birds come. How many birds are there now?", "There are {r} birds."),
    ("{n} is {a} years old. How old will {p} be in {b} years?", "{n} will be {r} years old."),
    ("I spent {a} dollars on food and {b} dollars on a book. How much did I spend?", "You spent {r} dollars."),
], "test": [
    ("{n} picked {a} {o}. After lunch {p} picked another {b}. What is the total number of {o}?", ""),
    ("One bag holds {a} {o} and another bag holds {b}. How many {o} are in both bags?", ""),
    ("I collected {a} {o} last week and {b} this week. How many {o} is that altogether?", ""),
    ("{n} already owns {a} {o}, and {m} hands over {b} extra. How many {o} does {n} own now?", ""),
]}
SUB = {"train": [
    ("{n} has {a} {o}. {P} loses {b}. How many {o} are left?", "There are {r} {o} left."),
    ("{n} has {a} {o} and gives {b} to {m}. How many {o} does {n} have left?", "{n} has {r} {o} left."),
    ("There are {a} {o} on the table. {n} takes {b}. How many {o} are left on the table?", "There are {r} {o} left."),
    ("I had {a} {o} and lost {b}. How many {o} do I have left?", "You have {r} {o} left."),
    ("A shop has {a} {o}. It sells {b}. How many {o} remain?", "There are {r} {o} left."),
    ("{n} has {a} {o} and {m} has {b} {o}. How many more {o} does {n} have than {m}?", "{n} has {r} more {o}."),
    ("{n} wants {a} {o}. {P} has {b}. How many more {o} does {n} need?", "{n} needs {r} more {o}."),
    ("{a} birds sit in a tree. {b} fly away. How many birds stay?", "{r} birds stay."),
    ("If I have {a} {o} and give away {b}, how many {o} are left?", "There are {r} {o} left."),
    ("There were {a} children on a bus. {b} got off. How many children are still on the bus?", "There are {r} children."),
    ("{n} has {a} {o} and eats {b}. How many are left?", "There are {r} {o} left."),
    ("I have {a} dollars. I spend {b} dollars. How much money is left?", "You have {r} dollars left."),
    ("{n} had {a} {o}. {P} sold {b} of them. How many {o} does {p} still have?", "{n} has {r} {o}."),
], "test": [
    ("{n} made {a} {o}, but {b} of them broke. How many good {o} are there?", ""),
    ("Out of {a} {o}, {n} threw away {b}. How many {o} did {n} keep?", ""),
    ("I need {a} {o} but only have {b}. How many am I missing?", ""),
    ("{n} started with {a} {o} and handed {b} to {m}. What is left for {n}?", ""),
]}
MUL = {"train": [
    ("{n} has {a} boxes. Each box has {b} {o}. How many {o} are there in all?", "There are {r} {o}."),
    ("There are {a} bags with {b} {o} in each bag. How many {o} are there?", "There are {r} {o}."),
    ("{n} buys {a} packs of {b} {o}. How many {o} does {n} have?", "{n} has {r} {o}."),
    ("One toy costs {a} dollars. How much do {b} toys cost?", "They cost {r} dollars."),
    ("{n} reads {a} pages every day. How many pages does {n} read in {b} days?", "{n} reads {r} pages."),
    ("There are {a} rows of {b} chairs. How many chairs are there?", "There are {r} chairs."),
    ("{a} children have {b} {o} each. How many {o} do they have together?", "They have {r} {o}."),
    ("I save {a} dollars a week. How much do I save in {b} weeks?", "You save {r} dollars."),
    ("If each bag holds {a} {o}, how many {o} are in {b} bags?", "There are {r} {o}."),
    ("A box has {a} {o}. How many {o} are in {b} boxes?", "There are {r} {o}."),
    ("{n} gives {a} friends {b} {o} each. How many {o} does {n} give away?", "{n} gives away {r} {o}."),
], "test": [
    ("{n} fills {a} baskets and puts {b} {o} in every one. What is the total number of {o}?", ""),
    ("A ticket is {a} dollars. What will {b} tickets cost?", ""),
    ("{n} walks {a} km each morning. How far is that after {b} mornings?", ""),
    ("Every one of my {a} friends brought {b} {o}. How many {o} did they bring?", ""),
]}
DIV = {"train": [
    ("{n} has {a} {o}. {P} shares them equally among {b} friends. How many does each friend get?", "Each friend gets {r} {o}."),
    ("{a} {o} are put into {b} boxes equally. How many {o} are in each box?", "There are {r} {o} in each box."),
    ("{n} has {a} {o} and puts {b} in each bag. How many bags does {n} need?", "{n} needs {r} bags."),
    ("There are {a} children in {b} equal teams. How many children are in each team?", "There are {r} children in each team."),
    ("{n} pays {a} dollars for {b} {o}. How much does each one cost?", "Each one costs {r} dollars."),
    ("I have {a} {o} to share between {b} people. How many does each person get?", "Each person gets {r} {o}."),
    ("{n} reads {a} pages in {b} days, the same number each day. How many pages is that a day?", "That is {r} pages a day."),
    ("If {a} {o} are shared by {b} children, how many does each child get?", "Each child gets {r} {o}."),
    ("We have {a} {o}. Each box holds {b}. How many boxes do we need?", "You need {r} boxes."),
    ("{n} divides {a} {o} into {b} equal groups. How many {o} are in one group?", "There are {r} {o} in one group."),
], "test": [
    ("{n} splits {a} {o} evenly between {b} kids. How many go to each kid?", ""),
    ("{a} dollars is shared fairly by {b} people. What does each person get?", ""),
    ("A farmer packs {a} {o} with {b} in every crate. How many crates are filled?", ""),
    ("I cut a rope of {a} meters into {b} equal parts. How long is each part?", ""),
]}
ONE_STEP = {"+": ADD, "-": SUB, "*": MUL, "/": DIV}
TWO_STEP = {"train": [
    ("{n} has {a} {o}. {P} buys {b} more and then gives away {c}. How many {o} does {n} have now?",
     ["{a} + {b}", "{_} - {c}"], "{n} has {r} {o}."),
    ("{n} had {a} {o}. {P} lost {b} and then found {c}. How many {o} does {n} have now?",
     ["{a} - {b}", "{_} + {c}"], "{n} has {r} {o}."),
    ("{n} has {a} boxes with {b} {o} in each. {P} gives away {c} {o}. How many {o} are left?",
     ["{a} * {b}", "{_} - {c}"], "There are {r} {o} left."),
    ("{n} buys {a} packs of {b} {o}. {P} already had {c} {o}. How many {o} does {n} have now?",
     ["{a} * {b}", "{_} + {c}"], "{n} has {r} {o}."),
    ("{n} has {a} {o}. {P} loses {b} and shares the rest equally among {c} friends. How many does each friend get?",
     ["{a} - {b}", "{_} / {c}"], "Each friend gets {r} {o}."),
    ("{n} has {a} {o} and {m} has {b}. They share them all equally among {c} children. How many does each child get?",
     ["{a} + {b}", "{_} / {c}"], "Each child gets {r} {o}."),
    ("One pen costs {a} dollars. {n} buys {b} pens and pays with {c} dollars. How much money does {p} get back?",
     ["{a} * {b}", "{c} - {_}"], "{n} gets back {r} dollars."),
    ("There are {a} people on a bus. {b} get off and {c} get on. How many people are on the bus now?",
     ["{a} - {b}", "{_} + {c}"], "There are {r} people."),
    ("{n} has {a} red {o}, {b} blue {o} and {c} green {o}. How many {o} does {n} have in all?",
     ["{a} + {b}", "{_} + {c}"], "{n} has {r} {o}."),
    ("I earn {a} dollars a day for {b} days and spend {c} dollars. How much do I have left?",
     ["{a} * {b}", "{_} - {c}"], "You have {r} dollars left."),
    ("I have {a} {o}. I give {b} to {n} and {c} to {m}. How many {o} do I have left?",
     ["{a} - {b}", "{_} - {c}"], "You have {r} {o} left."),
    ("{n} has {a} {o} and buys {b} more. {P} puts them in bags of {c}. How many bags does {n} need?",
     ["{a} + {b}", "{_} / {c}"], "{n} needs {r} bags."),
    ("There are {a} tables with {b} chairs each. {c} more chairs are brought in. How many chairs are there?",
     ["{a} * {b}", "{_} + {c}"], "There are {r} chairs."),
    ("{n} had {a} {o}. {P} ate {b} on Monday and {c} on Tuesday. How many {o} are left?",
     ["{a} - {b}", "{_} - {c}"], "There are {r} {o} left."),
], "test": [
    ("{n} collected {a} {o}, gave {b} to {m} and then collected {c} more. How many {o} does {n} have in the end?",
     ["{a} - {b}", "{_} + {c}"], ""),
    ("{n} fills {a} bags with {b} {o} each, then eats {c} of them. How many {o} remain?", ["{a} * {b}", "{_} - {c}"], ""),
    ("A farmer had {a} {o}, sold {b} of them and packed the others into {c} equal crates. How many {o} went in each crate?",
     ["{a} - {b}", "{_} / {c}"], ""),
    ("I got {a} {o} from my aunt and {b} from my uncle, but then dropped {c}. How many {o} do I have?",
     ["{a} + {b}", "{_} - {c}"], ""),
    ("Tickets are {a} dollars each. {n} buys {b} and hands over {c} dollars. How much comes back?",
     ["{a} * {b}", "{c} - {_}"], ""),
]}


def _solve(steps: list[str], nums: dict) -> list[tuple[str, int]] | None:
    """-> [(sum, result)], or None unless every result is a positive whole number."""
    out, last = [], ""
    for s in steps:
        e = s.format(**nums, _=last)
        last = calculate(e)
        if not last.isdigit() or int(last) == 0:
            return None
        out.append((e, int(last)))
    return out


def word_problem(rng, split, kind: str | None = None) -> Example:
    """kind: + - * / for one step, "2" for two steps."""
    if split == "train" and rng.random() < 0.75:          # stories that are never the same twice
        two = kind == "2" if kind else rng.random() < 0.45
        q, sums, ans, r = word_problems.make(rng, two)
        return Example("word problem (2 steps)" if two else "word problem (1 step)", user(q.lower() if rng.random() < 0.1 else q),
                       ans, {"number": float(r)}, [f"calculator: {e}" for e in sums])
    kind = kind or rng.choice("+-*/2")
    if kind == "2":
        text, steps, answer = rng.choice(TWO_STEP[split])
    else:
        (text, answer), steps = rng.choice(ONE_STEP[kind][split]), [f"{{a}} {kind} {{b}}"]
    while True:
        small = "*" in steps[0] or "/" in steps[0]
        a, b, c = (rng.randint(2, rng.choice([12, 30, 99, 99])) for _ in range(3))
        if "/" in steps[-1]:
            c = rng.randint(2, 10)
        if "years old" in text:
            a, b = rng.randint(3, 60), rng.randint(2, 30)
        elif small:
            a, b = rng.randint(2, rng.choice([12, 12, 30])), rng.randint(2, 12)
            a = a * b if "/" in steps[0] else a
        elif rng.random() < 0.1 and kind in "+-":
            a, b = rng.randint(100, 999), rng.randint(2, 999)
        done = _solve(steps, dict(a=a, b=b, c=c))
        if done and is_test(f"word{steps}{a},{b},{c}") == (split == "test"):
            break
    n, m = rng.sample(T.NAMES, 2)
    p = rng.choice(["he", "she", "they"])
    shown = {k: NUMBERS[v] if v <= 12 and rng.random() < 0.12 else str(v) for k, v in dict(a=a, b=b, c=c).items()}
    fill = dict(n=n, m=m, p=p, P=p.capitalize(), o=rng.choice(THINGS))
    q = text.format(**shown, **fill)
    if p == "they":
        q = re.sub(r"\b(They|they) (get|buy|lose|share|give|ha|eat|put)(s|es)\b",
                   lambda x: f"{x[1]} {'have' if x[2] == 'ha' else x[2]}", q).replace("does they", "do they")
    q = q[:1].upper() + q[1:]
    if split == "train" and rng.random() < 0.12:
        q = q.lower()
    r = done[-1][1]
    ans = answer.format(r=r, **fill)
    return Example("word problem (2 steps)" if kind == "2" else "word problem (1 step)", user(q), ans[:1].upper() + ans[1:],
                   {"number": float(r)}, [f"calculator: {e}" for e, _ in done])


# ---------------------------------------------------------------- number patterns
PATTERN_PROMPTS = {"train": ["What comes next: {x}?", "What number comes next? {x}", "{x}. What is next?",
                             "Continue the pattern: {x}", "Find the next number: {x}", "{x}, what is the next number?",
                             "Complete the pattern: {x}", "The numbers are {x}. What comes next?", "Next number: {x}",
                             "{x} and then?", "{x}, ... Fill in the next one.", "Can you continue {x}?", "{x} ... what would be next?",
                             "I have the numbers {x}. Tell me the next number.", "Keep going: {x}", "What is the missing number at the end? {x}, ?",
                             "In the sequence {x}, what number is next?", "{x}, ?", "The series is {x}. Find the next term."],
                   "test": ["Here is a pattern: {x}. Which number follows?", "Guess the number after these: {x}",
                            "Look at {x}. What should come after?", "My list goes {x}. Say the one that follows."]}


def pattern(rng, split) -> Example:
    while True:
        step, start = rng.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 20]), rng.randint(0, 60)
        n, down = rng.randint(3, 5), rng.random() < 0.35
        xs = [start + step * i for i in range(n + 1)]
        if down:
            xs.reverse()
        if is_test(f"pattern{xs[0]},{xs[1]}") == (split == "test"):
            break
    calls = [f"{xs[0]} - {xs[1]}", f"{xs[-2]} - {step}"] if down else [f"{xs[1]} - {xs[0]}", f"{xs[-2]} + {step}"]
    q = worded(rng, PATTERN_PROMPTS, split).format(x=", ".join(map(str, xs[:-1])))
    return Example("pattern", user(q), f"{xs[-1]} comes next.", {"number": float(xs[-1])}, [f"calculator: {c}" for c in calls])


# ---------------------------------------------------------------- logic: who is the tallest?
SCALES = [("taller", "shorter", "tallest", "shortest"), ("older", "younger", "oldest", "youngest"),
          ("faster", "slower", "fastest", "slowest"), ("heavier", "lighter", "heaviest", "lightest"),
          ("richer", "poorer", "richest", "poorest"), ("stronger", "weaker", "strongest", "weakest")]
ORDER_PROMPTS = {"train": ["{t} Who is the {s}?", "{t}\nWho is the {s}?", "{t} Who is the {s} of all?", "{t} So who is the {s}?",
                           "{t} Now tell me who is the {s}.", "{t} Find the {s} person.", "Read: {t} Who is the {s}?",
                           "Who is the {s}? {t}", "{t} Tell me the {s}.", "{t} Can you say who is {s}?", "{t} The {s} is?",
                           "{t} Which person is the {s}?", "I have a question. {t} Who is the {s}?", "{t} Pick the {s}."],
                 "test": ["Here is what I know. {t} Which one of them is the {s}?", "{t} Out of the three, name the {s}.",
                          "Listen carefully. {t} The {s} person is who?", "{t} I want to know the {s} one."]}


def order(rng, split) -> Example:
    while True:
        people, scale = rng.sample(T.NAMES, 3), rng.choice(SCALES)
        if is_test(f"order{people}{scale[0]}") == (split == "test"):
            break
    more, less, most, least = scale                      # people run from most to least
    lines = [f"{x} is {more} than {y}." if rng.random() < 0.6 else f"{y} is {less} than {x}."
             for x, y in zip(people, people[1:])]
    rng.shuffle(lines)
    top = rng.random() < 0.5
    who, s = (people[0], most) if top else (people[2], least)
    q = rng.choice(ORDER_PROMPTS[split]).format(t=" ".join(lines), s=s)
    return Example("who is the most", user(q), f"{who} is the {s}.", {"any": [who], "none": [x for x in people if x != who]})


# ---------------------------------------------------------------- logic: rules
GROUPS = ("cats dogs birds horses robots farmers doctors teachers dragons wugs blickets zorps kings pirates lions bears "
          "singers clowns").split()
QUALITIES = "tall kind fast blue hungry happy brave quiet strong funny green small clever lazy old friendly".split()
RULE_PROMPTS = {"train": ["{t} {q}", "{t}\n{q}", "Read this. {t} {q}", "{t} Now, {q}", "{q} {t}", "{t} Tell me: {q}"],
                "test": ["Here are the rules: {t} So, {q}", "Suppose this is true. {t} {q}", "{t} My question is this. {q}",
                         "Think about it. {t} What do you say? {q}"]}


def rules(rng, split) -> Example:
    while True:
        (g, h), k, n = rng.sample(GROUPS, 2), rng.choice(QUALITIES), rng.choice(T.NAMES)
        if is_test(f"rules{g}{k}{n}") == (split == "test"):
            break
    result = rng.choice(["yes", "no", "unsure"])
    is_a = f"{n} is a {g[:-1]}."
    if result == "yes":
        facts, q, ans = [f"All {g} are {k}.", is_a], f"Is {n} {k}?", f"Yes. {n} is {k}."
    elif result == "no":
        facts, q, ans = [f"No {g} are {k}.", is_a], f"Is {n} {k}?", f"No. {n} is not {k}."
    else:
        ans = "I can't tell from that."
        facts, q = rng.choice([([f"All {g} are {k}.", f"{n} is a {h[:-1]}."], f"Is {n} {k}?"),
                               ([f"Some {g} are {k}.", is_a], f"Is {n} {k}?"),
                               ([f"All {g} are {k}.", f"{n} is {k}."], f"Is {n} a {g[:-1]}?")])
    if rng.random() < 0.3:
        facts.reverse()
    text = rng.choice(RULE_PROMPTS[split]).format(t=" ".join(facts), q=q)
    expect = {"any": ["can't tell", "cannot tell", "don't know", "not sure"]} if result == "unsure" else \
        {"any": [result], "none": ["can't tell"], "start": [result]}
    return Example("rules", user(text), ans, expect)


# ---------------------------------------------------------------- planning
JOBS = ("wash the car;buy milk;call my mom;feed the dog;do my homework;clean my room;cook dinner;pay the bill;water the plants;"
        "send the letter;fix the bike;read the book;pack my bag;charge my phone;take a bath;write the report;visit the bank;"
        "bake a cake;paint the door;sweep the floor;find my keys;open the shop;book a ticket;iron my shirt;meet my friend;"
        "learn the song;cut the grass;return the book").split(";")
PLAN_PROMPTS = {"train": ["{t} What order should I do them in?", "{t} Make a plan.", "{t} Give me the right order.",
                          "{t}\nPut them in order.", "{t} What should I do first, and then what?", "Help me plan. {t}",
                          "Make a plan for me. {t}", "{t} Plan my day.", "{t} In what order?", "{t} List the steps.",
                          "{t} What is the correct order?", "Order these tasks. {t}", "{t} Arrange them.", "Today is busy. {t} Make a list.",
                          "{t} Tell me what comes first, second and last."],
                "test": ["{t} How should I go about it, step by step?", "I have some things to do. {t} Sort them for me.",
                         "{t} Which way round do I do these?", "Can you organise this for me? {t}"]}


def plan(rng, split) -> Example:
    while True:
        jobs = rng.sample(JOBS, rng.choice([3, 3, 3, 4]))
        if is_test(f"plan{jobs}") == (split == "test"):
            break
    lines = []
    for x, y in zip(jobs, jobs[1:]):
        lines.append(rng.choice([f"I must {x} before I {y}.", f"I can only {y} after I {x}.", f"First {x}, later {y}."]))
    rng.shuffle(lines)
    q = rng.choice(PLAN_PROMPTS[split]).format(t=" ".join(lines))
    return Example("plan", user(q), "\n".join(f"{i}. {j}" for i, j in enumerate(jobs, 1)), {"steps": jobs})


# ---------------------------------------------------------------- simple code
CODE = [   # (the task in words: trained, only tested, the code)
    (["prints {w}", "shows the word {w}", "writes {w} on the screen"], ["displays {w}", "outputs the word {w}"],
     'print("{w}")'),
    (["prints the numbers from {a} to {b}", "counts from {a} to {b}", "shows the numbers {a} to {b}"],
     ["outputs every number from {a} to {b}", "displays {a} up to {b}"], "for i in range({a}, {b} + 1):\n    print(i)"),
    (["prints {w} {a} times", "says {w} {a} times", "repeats {w} {a} times"], ["displays {w} {a} times"],
     'for i in range({a}):\n    print("{w}")'),
    (["adds two numbers", "gives the sum of two numbers", "does a + b"], ["calculates the sum of two values"],
     "def add(a, b):\n    return a + b"),
    (["subtracts two numbers", "takes one number from another", "does a - b"], ["calculates the difference of two values"],
     "def subtract(a, b):\n    return a - b"),
    (["multiplies two numbers", "gives the product of two numbers", "does a * b"], ["calculates the product of two values"],
     "def multiply(a, b):\n    return a * b"),
    (["squares a number", "gives the square of a number", "multiplies a number by itself"], ["calculates n squared"],
     "def square(n):\n    return n * n"),
    (["finds the bigger of two numbers", "gives the larger number", "returns the maximum of two numbers"],
     ["tells which of two values is bigger"], "def bigger(a, b):\n    return max(a, b)"),
    (["finds the smaller of two numbers", "gives the smallest of two numbers", "returns the minimum of two numbers"],
     ["tells which of two values is smaller"], "def smaller(a, b):\n    return min(a, b)"),
    (["checks if a number is even", "tells if a number is even", "tests for even numbers"], ["decides whether n is even"],
     "def is_even(n):\n    return n % 2 == 0"),
    (["adds up a list", "gives the total of a list", "sums a list of numbers"], ["calculates the total of some numbers in a list"],
     "def total(items):\n    return sum(items)"),
    (["reverses a word", "turns text backwards", "reverses a string"], ["flips a word around"],
     "def reverse(text):\n    return text[::-1]"),
    (["finds the length of a word", "counts the letters in a word", "gives the length of a string"], ["says how long a word is"],
     "def length(text):\n    return len(text)"),
    (["sets x to {a} and prints it", "stores {a} in x and shows it"], ["puts {a} into x and displays it"], "x = {a}\nprint(x)"),
]
CODE_PROMPTS = {"train": ["Write Python code that {x}.", "Write a Python program that {x}.", "Give me Python code that {x}.",
                          "Make Python code that {x}.", "I need Python code that {x}.", "Python code that {x}", "Show me Python that {x}.", "Can you write Python that {x}?",
                          "How do I write Python that {x}?", "Write a script that {x}.", "Create a Python function or program that {x}.",
                          "In Python, write something that {x}.", "Code that {x}", "Help me write Python code that {x}."],
                "test": ["Could I have some Python which {x}?", "Please code something in Python that {x}."]}


def code(rng, split) -> Example:
    train, test, src = rng.choice(CODE)
    while True:
        w, a = rng.choice(T.WORDS), rng.randint(1, 9)
        b = a + rng.randint(2, 9)
        if "{" not in src or is_test(f"code{w}{a}{b}") == (split == "test"):
            break
    fill = dict(w=w, a=a, b=b)
    task = rng.choice(train if split == "train" else test).format(**fill)
    answer = src.format(**fill).replace(f"{b} + 1", str(b + 1))
    return Example("code", user(worded(rng, CODE_PROMPTS, split).format(x=task)), answer, {"code": answer})


# ---------------------------------------------------------------- training and test sets
# New test wordings for skills that instruction_tuning/tasks.py trains.
SUM_TEST = {"test": ["Give me the result of {e}.", "{e} comes to what?", "My homework says {e}.", "I can't do {e} by myself.",
                     "So if I type {e}, what should I see?"]}
COUNT_TEST = {"test": ["Go from {a} to {b} one number at a time.", "What numbers do I get going from {a} up to {b}?",
                       "I want to hear {a} to {b} in order.", "Run through the numbers {a} to {b} for me."]}
WORDINGS = [PATTERN_PROMPTS, ORDER_PROMPTS, RULE_PROMPTS, PLAN_PROMPTS, CODE_PROMPTS]
T.BLOCKED.update(T.wording_key(t) for d in [*WORDINGS, SUM_TEST, COUNT_TEST] for t in d["test"])

TASKS = {word_problem: 36000, pattern: 4000, order: 6000, rules: 5000, plan: 5000, code: 4000}
MIXED = 6000
SINGLE = [word_problem, word_problem, pattern, order, rules, plan, code]


def mixed(rng, split) -> Example:
    """Training only: a reasoning question in the middle of an ordinary conversation."""
    last = rng.choice(SINGLE)(rng, split)
    talk = []
    for _ in range(rng.randint(1, 3)):
        talk += T.small_talk(rng, 1) if rng.random() < 0.6 else rng.choice(SINGLE)(rng, "train").conversation()
    return Example(last.task, talk + last.messages, last.answer, last.expect, last.calls)


def train_examples(seed: int = 0, scale: float = 1.0):
    rng = random.Random(f"reasoning-{seed}")
    for fn, n in [*TASKS.items(), (mixed, MIXED)]:
        for _ in range(max(1, int(n * scale))):
            yield fn(rng, "train")


def test_examples(seed: int = 97531) -> list[Example]:
    def sums(kind):
        def make(rng, split):
            ex = T.arithmetic(rng, split, kind, SUM_TEST)
            ex.task = {"small": "sums (small)", "big": "sums (big)", "times": "sums (times, divide)",
                       "long": "sums (long)"}[kind]
            return ex
        return make

    def counting(rng, split):
        ex = T.count(rng, split)
        a, *_, b = ex.expect["ints"]
        return Example("count", user(rng.choice(COUNT_TEST["test"]).format(a=a, b=b)), ex.answer, ex.expect)

    makers = [(sums(k), 30) for k in T.SUMS]
    makers += [(lambda rng, split, k=k: word_problem(rng, split, k), 20) for k in "+-*/"]
    makers += [(lambda rng, split: word_problem(rng, split, "2"), 50), (pattern, 40), (order, 40), (rules, 45), (plan, 40),
               (code, 30), (counting, 40)]
    out = []
    for i, (fn, n) in enumerate(makers):
        rng, made, tries = random.Random(f"{seed}-{i}"), [], 0
        while len(made) < n and tries < 100 * n:
            tries += 1
            ex = fn(rng, "test")
            if all(ex.messages != x.messages for x in made):
                made.append(ex)
        out += made
    return out
