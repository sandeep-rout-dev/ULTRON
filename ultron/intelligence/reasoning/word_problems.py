"""Word problems built from parts, for training only.

Chat v3 learned about 60 fixed sentences by heart and then guessed the sum for any
other wording. Here people, things, verbs and questions are combined freely, and
the same story can end in different questions, so the sum has to come from the meaning.

Verbs used by the frozen test's stories are left out on purpose.
"""
from __future__ import annotations

import re

from ...agents.tools import calculate
from ...training.instruction_tuning import tasks as T

THINGS = ("apples pens books balls coins stickers marbles cards eggs cookies shells stamps pencils oranges toys stones flowers "
          "cups candies mangoes bananas keys tomatoes lemons pears potatoes onions carrots bottles boxes plates spoons chairs "
          "bricks nails rings ribbons socks shirts hats balloons kites photos magazines muffins cupcakes sandwiches pies "
          "peaches nuts seeds feathers leaves crayons erasers rulers tickets badges dolls puzzles games letters postcards").split()
PLACES = ("box basket jar bag drawer cupboard garden shop room bowl tray truck library fridge").split()
FOLK = ("teacher baker boy girl man woman student gardener child painter shopkeeper nurse".split())
PAIRS = ["red/blue", "big/small", "old/new", "green/yellow", "sweet/sour", "clean/dirty", "black/white", "round/square"]

# {n} the person, {m} someone else, {b} how many
GAIN = ["{n} buys {b} more.", "Then {n} gets {b} more.", "{m} gives {n} {b} more.", "{n} finds {b} more.", "{n} wins {b} more.",
        "{n} receives {b} from {m}.", "{n} makes another {b}.", "{n} borrows {b} from {m}.", "{m} brings {n} {b} more.",
        "{n} orders {b} more.", "Later {n} earns {b} extra ones.", "{m} sends {b} to {n}.", "{n} is given {b} by {m}.",
        "{n} bought {b} more.", "{n} got {b} more from {m}.", "{n} then found {b} of them.", "{m} gave {b} to {n}."]
LOSE = ["{n} loses {b}.", "{n} gives {b} to {m}.", "{n} sells {b} of them.", "{n} uses {b}.", "{m} takes {b} of them.",
        "{n} lends {b} to {m}.", "{n} donates {b}.", "{b} of them are stolen.", "{n} returns {b} of them.", "{b} get lost.",
        "{n} sends {b} to {m}.", "{n} gives away {b}.", "{n} trades away {b}.", "{n} leaves {b} at school.", "{n} lost {b}.",
        "{n} sold {b}.", "{n} gave {m} {b} of them.", "{m} borrows {b} from {n}."]
HAS = ["{n} has {a} {o}.", "{n} had {a} {o}.", "{n} owns {a} {o}.", "{n} bought {a} {o}.", "{n} has got {a} {o}.",
       "At first {n} has {a} {o}.", "In the morning {n} had {a} {o}.", "{n} keeps {a} {o} in a {w}.", "{n} made {a} {o} yesterday."]
NOW = ["How many {o} does {n} have now?", "How many does {n} have now?", "How many {o} has {n} got now?", "So how many {o} is that now?",
       "Find how many {o} {n} has now.", "What number of {o} does {n} have now?"]
LEFT = NOW + ["How many {o} are left?", "How many {o} does {n} still have?", "How many are left?", "How many {o} does {n} have left?"]
TOTAL = ["How many {o} do they have in all?", "How many {o} do they have together?", "What is the total?", "How many {o} is that in total?",
         "How many {o} do {n} and {m} have?", "Find the total number of {o}."]
MORE = ["How many more {o} does {x} have than {y}?", "How many more does {x} have?", "By how many is {x} ahead of {y}?",
        "What is the difference?", "How many fewer {o} does {y} have than {x}?"]


def _num(rng, lo=2):
    return rng.randint(lo, rng.choice([12, 30, 99, 99, 400]))


def _who(rng):
    """Two different people. Sometimes "the teacher" rather than a name."""
    n, m = rng.sample(T.NAMES + T.MORE_NAMES, 2)
    if rng.random() < 0.15:
        n = f"the {rng.choice(FOLK)}"
    return n, m


# Each maker returns (sentences, question, calculator steps, answer); {_} is the step before, {r} the result.
def change(rng, f):
    a, b = _num(rng), _num(rng)
    if rng.random() < 0.5:
        return [rng.choice(HAS), rng.choice(GAIN)], rng.choice(NOW), [f"{a} + {b}"], "{n} has {r} {o}.", dict(a=a, b=b)
    a, b = max(a, b) + 1, min(a, b)
    return [rng.choice(HAS), rng.choice(LOSE)], rng.choice(LEFT), [f"{a} - {b}"], "{n} has {r} {o} left.", dict(a=a, b=b)


def two_people(rng, f):
    """The question alone decides between adding and taking away."""
    a, b = _num(rng), _num(rng)
    if a == b:
        a += 1
    s = [rng.choice(["{n} has {a} {o}.", "{n} owns {a} {o}.", "{n} found {a} {o}."]),
         rng.choice(["{m} has {b} {o}.", "{m} has {b}.", "{m} has got {b}."])]
    if rng.random() < 0.3:
        s = ["{n} has {a} {o} and {m} has {b}."]
    if rng.random() < 0.5:
        return s, rng.choice(TOTAL), [f"{a} + {b}"], "They have {r} {o}.", dict(a=a, b=b)
    x, y = ("{n}", "{m}") if a > b else ("{m}", "{n}")
    q = rng.choice(MORE).replace("{x}", x).replace("{y}", y)
    return s, q, [f"{max(a, b)} - {min(a, b)}"], "The difference is {r}." if "difference" in q else x + " has {r} more.", dict(a=a, b=b)


def more_than(rng, f):
    a, b = _num(rng), _num(rng)
    if rng.random() < 0.5:
        return ["{n} has {a} {o}.", "{m} has {b} more {o} than {n}."], "How many {o} does {m} have?", [f"{a} + {b}"], \
            "{m} has {r} {o}.", dict(a=a, b=b)
    a, b = max(a, b) + 1, min(a, b)
    return ["{n} has {a} {o}.", "{m} has {b} fewer {o} than {n}."], "How many {o} does {m} have?", [f"{a} - {b}"], \
        "{m} has {r} {o}.", dict(a=a, b=b)


def two_kinds(rng, f):
    a, b = _num(rng), _num(rng)
    if a == b:
        a += 1
    x, y = rng.choice(PAIRS).split("/")
    where = rng.choice(["There are {a} X {o} and {b} Y {o} in the {w}.", "{n} has {a} X {o} and {b} Y {o}.",
                        "A {w} holds {a} X {o} and {b} Y ones."])
    k = rng.random()
    if k < 0.4:
        s, q, st, ans = [where], rng.choice(["How many {o} are there in all?", "How many {o} is that?", "What is the total number?"]), \
            [f"{a} + {b}"], "There are {r} {o}."
    elif k < 0.7:
        big, small = ("X", "Y") if a > b else ("Y", "X")
        s, q, st, ans = [where], f"How many more {big} {{o}} than {small} {{o}} are there?", [f"{max(a, b)} - {min(a, b)}"], \
            f"There are {{r}} more {big} {{o}}."
    else:
        a, b = a + b, b
        s = [rng.choice(["There are {a} {o} in the {w}.", "{n} has {a} {o}."]),
             rng.choice(["{b} of them are X and the rest are Y.", "{b} are X. The others are Y."])]
        q, st, ans = "How many are Y?", [f"{a} - {b}"], "{r} are Y."
    sub = lambda t: re.sub(r"\bY\b", y, re.sub(r"\bX\b", x, t))     # noqa: E731
    return [sub(t) for t in s], sub(q), st, sub(ans), dict(a=a, b=b)


def missing(rng, f):
    """What happened in between, or at the start?"""
    b, c = _num(rng), _num(rng)
    k = rng.random()
    if k < 0.35:
        return [rng.choice(["{n} has {a} {o}.", "{n} had {a} {o}."]), rng.choice(["{n} buys some more.", "{m} gives {n} some more.",
                "{n} finds some more."]), "Now {n} has {c}."], "How many more {o} did {n} get?", [f"{b + c} - {b}"], \
            "{n} got {r} more.", dict(a=b, c=b + c)
    if k < 0.7:
        return [rng.choice(["{n} had {a} {o}.", "{n} has {a} {o}."]), rng.choice(["{n} loses some of them.", "{n} sells some.",
                "{m} takes some."]), "Now there are {c} left."], "How many {o} are gone?", [f"{b + c} - {c}"], \
            "{r} {o} are gone.", dict(a=b + c, c=c)
    if k < 0.85:
        return ["{n} had some {o}.", "{n} gave {b} to {m}.", "Now {n} has {c} left."], "How many {o} did {n} have before?", \
            [f"{c} + {b}"], "{n} had {r} {o}.", dict(b=b, c=c)
    return ["{n} had some {o}.", "{m} gave {n} {b} more.", "Now {n} has {c}."], "How many {o} did {n} have before?", \
        [f"{b + c} - {b}"], "{n} had {r} {o}.", dict(b=b, c=b + c)


def groups(rng, f):
    """The same three numbers: the question says which one is missing."""
    a, b = rng.randint(2, rng.choice([9, 12, 20])), rng.randint(2, 12)
    t = a * b
    g = rng.choice(["bags", "boxes", "shelves", "tables", "teams", "jars", "trays", "rows", "rooms", "pages", "packets", "plates"])
    one = {"boxes": "box", "shelves": "shelf"}.get(g, g[:-1])
    k = rng.random()
    if k < 0.4:
        s = rng.choice([["{n} has {a} G.", "Each ONE has {b} {o}."], ["There are {a} G.", "There are {b} {o} on each ONE."],
                        ["{n} has {a} G with {b} {o} in each."], ["Each ONE holds {b} {o}.", "{n} has {a} G."],
                        ["There are {b} {o} in every ONE and there are {a} G."]])
        q, st, ans = rng.choice(["How many {o} are there in all?", "How many {o} is that?", "How many {o} are there altogether?"]), \
            [f"{a} * {b}"], "There are {r} {o}."
        nums = dict(a=a, b=b)
    elif k < 0.7:
        s = rng.choice([["{n} has {a} {o}.", "{n} puts them into {b} G equally."], ["{a} {o} go into {b} G.", "Each ONE gets the same number."],
                        ["{n} shares {a} {o} equally over {b} G."], ["There are {b} G for {a} {o}.", "All the G get the same."]])
        q, st, ans = rng.choice(["How many {o} are in each ONE?", "How many {o} does one ONE get?", "How many {o} per ONE is that?"]), \
            [f"{t} / {b}"], "There are {r} {o} in each ONE."
        nums = dict(a=t, b=b)
    else:
        s = rng.choice([["{n} has {a} {o}.", "{n} puts {b} in each ONE."], ["A ONE holds {b} {o}.", "{n} has {a} {o}."],
                        ["Each ONE gets {b} {o} and there are {a} {o}."]])
        q, st, ans = rng.choice(["How many G are needed?", "How many G does {n} need?", "How many G is that?"]), [f"{t} / {b}"], "{r} G."
        nums = dict(a=t, b=b)
    sub = lambda x: re.sub(r"\bG\b", g, re.sub(r"\bONE\b", one, x))  # noqa: E731
    return [sub(x) for x in s], sub(q), st, sub(ans), nums


def friends(rng, f):
    b = rng.randint(2, 12)
    r = rng.randint(2, 30)
    who = rng.choice(["friends", "children", "cousins", "people", "students"])
    if rng.random() < 0.5:
        return [rng.choice([f"{{n}} gives {{b}} {who} {{r0}} {{o}} each.", f"{{b}} {who} get {{r0}} {{o}} each.",
                            f"There are {{b}} {who}.|Each of them has {{r0}} {{o}}."])], \
            rng.choice(["How many {o} is that in all?", "How many {o} are there together?"]), [f"{b} * {r}"], "That is {r} {o}.", \
            dict(b=b, r0=r)
    return [rng.choice([f"{{n}} shares {{a}} {{o}} equally among {{b}} {who}.", f"{{b}} {who} share {{a}} {{o}} equally."])], \
        rng.choice(["How many does each one get?", "How many {o} does each of them get?"]), [f"{b * r} / {b}"], "Each one gets {r} {o}.", \
        dict(a=b * r, b=b)


def price(rng, f):
    a, b = rng.randint(2, rng.choice([12, 30, 60])), rng.randint(2, 12)
    coin = rng.choice(["dollars", "rupees", "coins", "euros"])
    thing = rng.choice("toy pen book hat cake ball lamp shirt plant cup kite".split())
    k, nums = rng.random(), dict(a=a, b=b)
    if k < 0.35:
        s, q, st, ans = [f"One {thing} costs {{a}} {coin}.", f"{{n}} buys {{b}} {thing}s."], "How much does {n} pay?", [f"{a} * {b}"], \
            f"{{n}} pays {{r}} {coin}."
    elif k < 0.6:
        s, q, st, ans = [f"{{n}} pays {{a}} {coin} for {{b}} {thing}s."], f"How much does one {thing} cost?", [f"{a * b} / {b}"], \
            f"One {thing} costs {{r}} {coin}."
        nums = dict(a=a * b, b=b)
    elif k < 0.8:
        s, q, st, ans = [f"{{n}} has {{a}} {coin}.", f"The {thing} costs {{b}} {coin}."], \
            rng.choice(["How much does {n} have after buying it?", "How much money is left if {n} buys it?"]), [f"{a + b} - {b}"], \
            f"{{n}} has {{r}} {coin} left."
        nums = dict(a=a + b, b=b)
    else:
        other = rng.choice(["bag", "game", "chair", "clock"])
        s, q, st, ans = [f"A {thing} costs {{a}} {coin} and a {other} costs {{b}} {coin}."], \
            rng.choice(["How much do both cost?", "How much is it for the two?"]), [f"{a} + {b}"], f"They cost {{r}} {coin}."
    return s, q, st, ans, nums


def rate(rng, f):
    a, b = rng.randint(2, rng.choice([12, 30, 60])), rng.randint(2, 12)
    verb, thing = rng.choice([("reads", "pages"), ("runs", "laps"), ("bakes", "pies"), ("writes", "letters"), ("drives", "miles"),
                              ("paints", "walls"), ("earns", "dollars"), ("washes", "cars"), ("solves", "puzzles"), ("plants", "trees")])
    unit = rng.choice(["day", "hour", "week", "month"])
    base = verb[:-2] if verb == "washes" else verb[:-1]
    k = rng.random()
    if k < 0.45:
        return [f"{{n}} {verb} {{a}} {thing} every {unit}."], rng.choice([f"How many {thing} is that in {{b}} {unit}s?",
               f"How many {thing} does {{n}} {base} in {{b}} {unit}s?"]), [f"{a} * {b}"], f"That is {{r}} {thing}.", dict(a=a, b=b)
    if k < 0.75:
        return [f"{{n}} {verb} {{a}} {thing} in {{b}} {unit}s."], f"How many {thing} is that each {unit}?", [f"{a * b} / {b}"], \
            f"That is {{r}} {thing} each {unit}.", dict(a=a * b, b=b)
    return [f"{{n}} {verb} {{b}} {thing} a {unit}."], f"How many {unit}s does {{n}} need for {{a}} {thing}?", [f"{a * b} / {b}"], \
        f"{{n}} needs {{r}} {unit}s.", dict(a=a * b, b=b)


def two_changes(rng, f):
    a, b, c = (_num(rng) for _ in range(3))
    up1, up2 = rng.random() < 0.5, rng.random() < 0.5
    s2 = rng.choice(GAIN if up1 else LOSE)
    s3 = rng.choice(GAIN if up2 else LOSE).replace("{b}", "{c}")
    return [rng.choice(HAS), s2, rng.choice(["", "", "Later, "]) + s3], rng.choice(NOW if up2 else LEFT), \
        [f"{a} {'+' if up1 else '-'} {b}", f"{{_}} {'+' if up2 else '-'} {c}"], "{n} has {r} {o}.", dict(a=a, b=b, c=c)


def groups_then(rng, f):
    a, b, c = rng.randint(2, 12), rng.randint(2, 12), _num(rng)
    up = rng.random() < 0.5
    s = rng.choice([["{n} has {a} boxes with {b} {o} in each."], ["{n} buys {a} bags.", "Each bag has {b} {o}."],
                    ["{n} gets {a} packets of {b} {o}."]])
    return s + [rng.choice(GAIN if up else LOSE).replace("{b}", "{c}")], "How many {o} does {n} have now?", \
        [f"{a} * {b}", f"{{_}} {'+' if up else '-'} {c}"], "{n} has {r} {o}.", dict(a=a, b=b, c=c)


def change_then_share(rng, f):
    a, b, c = _num(rng), _num(rng), rng.randint(2, 10)
    up = rng.random() < 0.5
    s = [rng.choice(HAS), rng.choice(GAIN if up else LOSE), rng.choice(
        ["Then {n} shares them equally among {c} friends.", "{n} puts them all into {c} bags equally.",
         "{c} children share what is left equally." if not up else "{c} children share them all equally."])]
    q = "How many {o} are in each bag?" if "bags" in s[2] else "How many {o} does each one get?"
    return s, q, [f"{a} {'+' if up else '-'} {b}", f"{{_}} / {c}"], "Each one gets {r} {o}." if "bags" not in s[2] else \
        "There are {r} {o} in each bag.", dict(a=a, b=b, c=c)


def pay_and_change(rng, f):
    a, b = rng.randint(2, 12), rng.randint(2, 9)
    c = a * b + rng.randint(1, 60)
    thing, coin = rng.choice("toy pen book hat cake ball cup".split()), rng.choice(["dollars", "rupees", "euros"])
    k = rng.random()
    if k < 0.6:
        s = rng.choice([[f"A {thing} costs {{a}} {coin}.", f"{{n}} has {{c}} {coin} and buys {{b}}."],
                        [f"{{n}} has {{c}} {coin}.", f"{{n}} buys {{b}} {thing}s for {{a}} {coin} each."],
                        [f"{{n}} pays {{c}} {coin} for {{b}} {thing}s.", f"Each {thing} costs {{a}} {coin}."]])
        q = "How much change does {n} get?" if "pays" in s[0] else "How much money does {n} have left?"
        return s, q, [f"{a} * {b}", f"{c} - {{_}}"], f"{{n}} gets {{r}} {coin} back." if "pays" in s[0] else f"{{n}} has {{r}} {coin} left.", \
            dict(a=a, b=b, c=c)
    return [f"{{n}} buys {{b}} {thing}s for {{a}} {coin} each and a bag for {{c}} {coin}."], "How much does {n} pay in all?", \
        [f"{a} * {b}", f"{{_}} + {c}"], f"{{n}} pays {{r}} {coin}.", dict(a=a, b=b, c=c)


def three_parts(rng, f):
    a, b, c = (_num(rng) for _ in range(3))
    s = rng.choice([["{n} has {a} {o}, {m} has {b} and their friend has {c}."], ["There are {a} {o} in the {w}, {b} on the table and {c} on the floor."],
                    ["On Monday {n} sold {a} {o}.", "On Tuesday it was {b}, and on Wednesday {c}."]])
    return s, rng.choice(["How many {o} is that in all?", "What is the total?"]), [f"{a} + {b}", f"{{_}} + {c}"], "That is {r} {o}.", \
        dict(a=a, b=b, c=c)


# Several things in one sentence, also with "I".
GOT = ["got {x} more", "bought {x} more", "found {x} more", "won {x} more", "received {x} more", "made {x} more", "was given {x} more", "borrowed {x}"]
LOST = ["lost {x}", "sold {x}", "gave {x} to {m}", "used {x}", "gave away {x}", "lent {x} to {m}", "donated {x}"]
LINKS = [", {p} and then {q}.", ", {p}, then {q}.", ". After that {n} {p} and {q}.", " but {p} and later {q}.", ". {n} {p}, but then {q}.", ". First {n} {p}. Then {n} {q}."]


def _verb(rng, up, x):
    return rng.choice(GOT if up else LOST).replace("{x}", x)


def _person(rng, text, q, ans):
    """Sometimes the user's own story."""
    if rng.random() < 0.35:
        swap = [("{n} was ", "I was "), ("{n} ", "I ")]
        for a, b in swap:
            text = text.replace(a, b)
        q = q.replace("does {n}", "do I").replace("has {n}", "have I")
        ans = ans.replace("{n} has", "You have")
    return text, q, ans


def one_sentence(rng, f):
    a, b, up = _num(rng), _num(rng), rng.random() < 0.5
    if not up:
        a, b = max(a, b) + 1, min(a, b)
    s = "{n} had {a} {o} and " + _verb(rng, up, "{b}") + "."
    s, q, ans = _person(rng, s, rng.choice(["How many {o} does {n} have now?", "How many {o} does {n} have in the end?", "How many {o} is that now?",
                                            "How many does {n} have now?"]), "{n} has {r} {o}.")
    return [s], q, [f"{a} {'+' if up else '-'} {b}"], ans, dict(a=a, b=b)


def two_times(rng, f):
    """Two lots, to be added up."""
    a, b = _num(rng), _num(rng)
    x, y = rng.choice([("on Monday", "on Tuesday"), ("in the morning", "in the evening"), ("yesterday", "today"), ("last month", "this month"),
                       ("at school", "at home"), ("from {m}", "from a friend")])
    verb = rng.choice(["found", "bought", "made", "got", "sold", "counted", "read about"])
    s, q, ans = _person(rng, f"{{n}} {verb} {{a}} {{o}} {x} and {{b}} {y}.", rng.choice(["How many {o} is that in total?", "How many {o} is that?", "What is the total?",
                                                                                      "How many {o} is that in all?"]), "That is {r} {o}.")
    return [s], q, [f"{a} + {b}"], ans, dict(a=a, b=b)


def each(rng, f):
    a, b = rng.randint(2, rng.choice([9, 12, 30])), rng.randint(2, 12)
    who = rng.choice(["children", "cousins", "students", "players", "neighbors"])
    s = rng.choice(["{n} puts {b} {o} in each of {a} bags.", "{n} has {a} boxes and puts {b} {o} in each box.", "Each of the {a} WHO has {b} {o}.", "All {a} WHO have {b} {o} each.",
                    "{a} WHO bring {b} {o} each.", "{n} packs {a} bags. Every bag gets {b} {o}.", "Every WHOONE has {b} {o}. There are {a} WHO.",
                    "{n} makes {a} rows with {b} {o} in every row."]).replace("WHOONE", {"children": "child"}.get(who, who[:-1])).replace("WHO", who)
    return [s], rng.choice(["How many {o} is that?", "How many {o} are there?", "How many {o} is that in all?", "What is the total number of {o} now?"]), \
        [f"{a} * {b}"], "That is {r} {o}.", dict(a=a, b=b)


def two_in_one(rng, f):
    a, b, c = (_num(rng) for _ in range(3))
    up1, up2 = rng.random() < 0.5, rng.random() < 0.5
    link = rng.choice(LINKS)
    s = "{n} had {a} {o}" + link.replace("{p}", _verb(rng, up1, "{b}")).replace("{q}", _verb(rng, up2, "{c}"))
    s, q, ans = _person(rng, s, rng.choice(["How many {o} does {n} have now?", "How many {o} does {n} have in the end?", "How many {o} is that now?"]), "{n} has {r} {o}.")
    return [s], q, [f"{a} {'+' if up1 else '-'} {b}", f"{{_}} {'+' if up2 else '-'} {c}"], ans, dict(a=a, b=b, c=c)


def rest_shared(rng, f):
    c, r, b = rng.randint(2, 10), rng.randint(2, 20), _num(rng)
    a = c * r + b
    g = rng.choice(["bags", "jars", "bowls", "baskets", "rows", "piles"])
    s = "{n} had {a} {o}, " + _verb(rng, False, "{b}") + rng.choice([" and put the rest into {c} equal G.", " and shared the rest into {c} G equally.", " and made {c} equal G of the rest."])
    return [s.replace(" G", " " + g)], rng.choice([f"How many {{o}} are in each {g[:-1]}?", f"How many {{o}} are in one {g[:-1]}?"]), [f"{a} - {b}", f"{{_}} / {c}"], \
        f"There are {{r}} {{o}} in each {g[:-1]}.", dict(a=a, b=b, c=c)


def two_lots_less(rng, f):
    """Two lots added, then some taken."""
    a, b = _num(rng), _num(rng)
    c = rng.randint(1, a + b - 1)
    s, q, ans = _person(rng, rng.choice(["{n} got {a} {o} from {m} and {b} from a friend, but ", "{n} bought {a} {o} on Monday and {b} on Friday, then ",
                                         "{n} made {a} {o} and later {b} more, and then "]) + _verb(rng, False, "{c}") + ".",
                        rng.choice(["How many {o} does {n} have now?", "How many {o} are left?"]), "{n} has {r} {o}.")
    return [s], q, [f"{a} + {b}", f"{{_}} - {c}"], ans, dict(a=a, b=b, c=c)


def bags_less(rng, f):
    a, b = rng.randint(2, 12), rng.randint(2, 12)
    c = rng.randint(1, a * b - 1)
    s, q, ans = _person(rng, rng.choice(["{n} had {a} bags with {b} {o} each and ", "{n} made {a} bags of {b} {o} and then ", "{n} bought {a} boxes of {b} {o} but "]) + _verb(rng, False, "{c}") + ".",
                        rng.choice(["How many {o} does {n} have now?", "How many {o} are left?", "How many {o} remain with {n}?"]).replace("remain with {n}", "are left"), "{n} has {r} {o}.")
    return [s], q, [f"{a} * {b}", f"{{_}} - {c}"], ans, dict(a=a, b=b, c=c)


ONE = [one_sentence, one_sentence, two_times, two_times, each, each, change, change, change, two_people, two_people, more_than, two_kinds, two_kinds, missing, groups, groups, groups, friends, price, rate]
TWO = [two_in_one, two_in_one, rest_shared, two_lots_less, bags_less, two_changes, two_changes, groups_then, change_then_share, pay_and_change, three_parts]
EXTRA = ["{m} has {d} {p}.", "The {w} is {d} years old.", "{n} also has {d} {p}.", "{n} is {d} years old."]
NUMBERS = "zero one two three four five six seven eight nine ten eleven twelve".split()


def solve(steps: list[str]) -> list[tuple[str, int]] | None:
    """-> [(sum, result)], or None unless every result is a positive whole number."""
    out, last = [], ""
    for s in steps:
        e = s.replace("{_}", last)
        last = calculate(e)
        if not last.isdigit() or int(last) == 0:
            return None
        out.append((e, int(last)))
    return out


def make(rng, two_steps: bool):
    """-> (question, calculator sums, answer, result)"""
    while True:
        sents, q, steps, ans, nums = rng.choice(TWO if two_steps else ONE)(rng, None)
        done = solve(steps)
        if done:
            break
    n, m = _who(rng)
    o, p = rng.sample(THINGS, 2)
    fill = dict(n=n, m=m, o=o, p=p, w=rng.choice(PLACES), r=done[-1][1])
    words = {k: NUMBERS[v] if v <= 12 and rng.random() < 0.12 else str(v) for k, v in nums.items()}
    sents = [t for s in sents for t in s.split("|")]
    if rng.random() < 0.15 and "{o}" in q:                # a number that has nothing to do with it
        sents.insert(rng.randint(1, len(sents)), rng.choice(EXTRA).replace("{d}", str(rng.randint(2, 60))))
    one = [s[:1].upper() + s[1:] for s in (t.format(**fill, **words) for t in [*sents, q])]
    if rng.random() < 0.4 and n in T.NAMES + T.MORE_NAMES:
        he = rng.choice(["He", "She"])
        one = [one[0]] + [re.sub(rf"^{n} ", he + " ", s) if i + 2 < len(one) and m not in one[i] else s
                          for i, s in enumerate(one[1:])]
    if rng.random() < 0.12 and len(one) == 3 and not one[1].startswith(("Then", "Later", "Now", "He ", "She ")) \
            and "." not in one[1][:-1]:
        one = [f"If {one[0][:-1] if one[0].startswith(n[:3]) or one[0].split()[0] in T.NAMES else one[0][0].lower() + one[0][1:-1]} and "
               f"{one[1][0].lower() + one[1][1:-1] if one[1].startswith(('The ', 'Each ', 'There ', 'A ')) else one[1][:-1]}, {one[2][0].lower() + one[2][1:]}"]
    text = rng.choice([" ", " ", " ", "\n"]).join(one)
    text = text.replace(" a hour", " an hour")
    answer = ans.format(**fill)
    return text, [e for e, _ in done], answer[:1].upper() + answer[1:], done[-1][1]
