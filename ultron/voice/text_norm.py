"""Make two transcripts comparable, and count word errors.

LibriSpeech writes "EIGHTEEN SIXTY" and "MISTER"; Whisper writes "1860" and "Mr.". Both sides go through the
same steps: lower case, numbers as words, a few abbreviations spelled out, punctuation dropped.
Tuned on LibriSpeech dev-clean only."""
from __future__ import annotations

import re

ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
       "seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
ORDINAL = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
           "twelve": "twelfth"}
ABBREVIATIONS = {"mr": "mister", "mrs": "missus", "dr": "doctor", "st": "saint", "vs": "versus", "ok": "okay",
                 "etc": "et cetera", "&": "and"}
FILLERS = {"uh", "um", "hmm", "mm", "ah", "er"}
NUMBER_WORDS = set(ONES) | set(TENS[2:]) | {"hundred", "thousand", "million", "billion", "oh"}


def say(n: int) -> str:
    """321 -> 'three hundred twenty one' (no 'and'; 'and' between number words is dropped on both sides)."""
    if n < 0:
        return "minus " + say(-n)
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("" if n % 10 == 0 else " " + ONES[n % 10])
    for size, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand"), (100, "hundred")):
        if n >= size:
            rest = n % size
            return f"{say(n // size)} {name}" + ("" if rest == 0 else " " + say(rest))
    raise AssertionError(n)


def say_year(n: int) -> str:
    """1860 -> 'eighteen sixty', 1905 -> 'nineteen oh five', 1900 -> 'nineteen hundred'."""
    hi, lo = divmod(n, 100)
    if lo == 0:
        return f"{say(hi)} hundred"
    return f"{say(hi)} {'oh ' + ONES[lo] if lo < 10 else say(lo)}"


def say_ordinal(n: int) -> str:
    words = say(n).split()
    last = words[-1]
    if last in ORDINAL:
        words[-1] = ORDINAL[last]
    elif last.endswith("y"):
        words[-1] = last[:-1] + "ieth"
    else:
        words[-1] = last + "th"
    return " ".join(words)


def _number(m: re.Match) -> str:
    text = m.group(0).replace(",", "")
    if "." in text:
        whole, frac = text.split(".", 1)
        return f"{say(int(whole or 0))} point {' '.join(ONES[int(d)] for d in frac)}"
    n = int(text)
    if len(text) == 4 and (1100 <= n <= 1999 or 2010 <= n <= 2099):
        return say_year(n)
    return say(n)


def _clock(hour: str, minute: str | None) -> str:
    """('10', '45') -> 'ten forty five'; ('9', '05') -> 'nine oh five'; ('7', '00') or ('7', None) -> 'seven'."""
    h = say(int(hour))
    if not minute or minute == "00":
        return h
    return f"{h} {'oh ' + ONES[int(minute)] if minute[0] == '0' else say(int(minute))}"


def normalize(text: str) -> str:
    t = text.lower().replace("’", "'").replace("‘", "'")
    t = re.sub(r"\$(\d[\d,]*(?:\.\d+)?)", r"\1 dollars", t)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 percent", t)
    t = re.sub(r"\b(\d{1,2})(?::(\d{2}))?\s*([ap])\.?\s?m\b\.?", lambda m: _clock(m.group(1), m.group(2)) + f" {m.group(3)} m", t)
    t = re.sub(r"\b(\d{1,2}):(\d{2})\b", lambda m: _clock(m.group(1), m.group(2)), t)
    t = re.sub(r"\b(\d+)(st|nd|rd|th)\b", lambda m: say_ordinal(int(m.group(1))), t)
    t = re.sub(r"\d[\d,]*(?:\.\d+)?", _number, t)
    t = re.sub(r"[\-–—/]", " ", t)
    words = []
    for w in re.findall(r"[a-z0-9&]+(?:'[a-z]+)*", t):
        w = ABBREVIATIONS.get(w, w)
        words.extend(w.split())
    words = [w for w in words if w not in FILLERS]
    # 'and' between number words ("one hundred and twenty") is dropped, on both sides alike
    out = [w for i, w in enumerate(words)
           if not (w == "and" and 0 < i < len(words) - 1 and words[i - 1] in NUMBER_WORDS and words[i + 1] in NUMBER_WORDS)]
    return " ".join(out)


def word_errors(reference: str, heard: str) -> tuple[int, int]:
    """-> (substitutions + deletions + insertions, words in the reference), after normalising both."""
    ref, hyp = normalize(reference).split(), normalize(heard).split()
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1], len(ref)


def wer(pairs) -> float:
    """Word error rate over many (reference, heard) pairs, as a percentage."""
    errors = total = 0
    for ref, hyp in pairs:
        e, n = word_errors(ref, hyp)
        errors, total = errors + e, total + n
    return 100.0 * errors / max(total, 1)
