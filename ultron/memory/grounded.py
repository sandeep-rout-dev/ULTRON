"""Did the user really say this?

A language model can make things up, and an invented memory would replace a true one.
So ULTRON may only save a sentence whose every telling word the user has used.
"""
import re

# words a saved sentence adds by itself ("Pune is where I live." -> "You live in Pune.")
FRAME = set("you your yours is are was were a an the in on at of and have has had name live called favorite color colour favourite "
            "food pet job years old best friend to for with from my i".split())
NUMBERS = dict(zip("zero one two three four five six seven eight nine ten eleven twelve".split(), map(str, range(13))))


def words(text: str) -> set[str]:
    found = re.findall(r"[^\W_]+(?:'[^\W_]+)?", text.lower().replace("’", "'"))
    return {NUMBERS.get(w, w) for w in found}


def grounded(memory: str, said: str) -> bool:
    heard = words(said)
    heard |= {h.removesuffix("'s") for h in heard}       # "my sister's name" -> "Your sister is called"
    new = words(memory) - FRAME
    return bool(new) and all(w in heard or w.removesuffix("'s") in heard or any(
        w in (h + "s", h + "es", h.removesuffix("s")) for h in heard) for w in new)
