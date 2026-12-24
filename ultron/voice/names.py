"""Names that exist on this computer, to help the speech model write them down: the files and folders in ULTRON's own
folder, its projects, the open to-dos and the programs it knows. A made-up name such as "zakozol.txt" can't be guessed
from sound alone, but it can be found when it is there.

Two ways, used together: the names are offered to Whisper as hints (hotwords), and afterwards a word that sounds
nearly like a name, but is not an ordinary word, is replaced by it. Only names that are really there are used."""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

WORD = re.compile(r"[A-Za-z0-9][\w\-]*(?:\.[A-Za-z0-9]+)?")
PHRASE = 0.85                                             # how close a heard run must be to a name of several words
MOST_HINTS = 60                                           # Whisper's prompt holds about 220 tokens


def hints(names: list[str]) -> str:
    """The names as Whisper hints, made-up file names first, written as a sentence: Whisper copies the style of what it is
    given, and a bare list makes it drop capitals and full stops."""
    seen, out = set(), []
    for n in sorted(names, key=lambda n: ("." not in n, len(n))):
        if n.lower() not in seen:
            seen.add(n.lower())
            out.append(n)
    return ("Names on this computer: " + ", ".join(out[:MOST_HINTS]) + ".") if out else ""


def _close(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()


def fit(text: str, names: list[str], ordinary: set[str]) -> str:
    """Words that are nearly a name on this computer, and are not ordinary words, become that name. A file name only
    becomes a file name and anything else only another name without an ending, and an ordinary word is never changed:
    'Show me zackazoll.txt' with zakozol.txt there -> 'Show me zakozol.txt', but 'camera.txt' stays even with a
    program called Camera. A word run into a file name that is there is split off: 'trashsummer.md' -> 'trash summer.md'."""
    files = {n.lower(): n for n in names if "." in n}
    other = {n.lower(): n for n in names if "." not in n}

    def stem(w: str) -> str:
        return w.rsplit(".", 1)[0]

    def better(m: re.Match) -> str:
        w = m.group(0)
        low = w.lower()
        pool = files if "." in low else other
        if low in pool:
            return pool[low]
        for name in sorted(files, key=len, reverse=True):              # 'trashsummer.md'
            if "." in low and len(name) >= 5 and low.endswith(name) and low[:-len(name)] in ordinary:
                return f"{w[:len(w) - len(name)]} {files[name]}"
        if stem(low) in ordinary or len(stem(low)) < 4:
            return w
        best, score = None, 0.0
        for name in pool:
            if "." in low and low.rsplit(".", 1)[1] != name.rsplit(".", 1)[1]:
                continue                                              # another ending: another file
            s = _close(stem(low), stem(name))
            if s > score:
                best, score = pool[name], s
        return best if best is not None and score >= 0.72 else w
    text = WORD.sub(better, text)
    for name in files.values():                           # 'today txt' or 'today. Txt' for today.txt, when that file is there
        st, end = name.rsplit(".", 1)
        text = re.sub(rf"\b{re.escape(st)}[\s.]+{re.escape(end)}\b", name, text, flags=re.IGNORECASE)
    return _phrases(text, [n for n in other.values() if " " in n.strip()])


def _letters(words: list[str]) -> str:
    return "".join(c for w in words for c in w.lower() if c.isalnum())


def _phrases(text: str, names: list[str]) -> str:
    """A run of words that sounds nearly like a to-do or a program of more than one word that is there becomes it:
    'tick off right about zebra' with 'write about zebra' on the list -> 'tick off write about zebra'. The run must have as
    many words, and be close letter for letter, so 'read about zebra' stays."""
    for name in sorted(names, key=len, reverse=True):
        want = name.split()
        spans = list(re.finditer(r"[A-Za-z0-9']+", text))           # 'tick-paint' is two words here
        for i in range(len(spans) - len(want) + 1):
            run = spans[i:i + len(want)]
            words = [m.group(0) for m in run]
            if [w.lower() for w in words] == [w.lower() for w in want]:
                if words != want:
                    text = text[:run[0].start()] + name + text[run[-1].end():]
                break
            if (_close(_letters(words), _letters(want)) >= PHRASE and _close(words[0].lower(), want[0].lower()) >= 0.6
                    and _close(words[-1].lower(), want[-1].lower()) >= 0.8):
                text = text[:run[0].start()] + name + text[run[-1].end():]
                break
    return text


@lru_cache(1)
def ordinary() -> frozenset[str]:
    """The 40,000 most common words of the Simple English Wikipedia practice articles: never replaced by a name."""
    return frozenset((Path(__file__).parent / "ordinary_words.txt").read_text(encoding="utf-8").split())


def names_here(workspace: Path, todo: Path) -> list[str]:
    """What is on this computer now: files and folders in ULTRON's folder and its projects, open to-dos, programs it knows."""
    from ..agents.tools.computer import APPS
    out = list(APPS)
    for folder in (workspace, workspace / "projects"):
        try:
            out += [p.name for p in sorted(folder.iterdir())[:200]]
        except OSError:
            pass
    try:
        from ..agents.tools.todo import ToDo
        out += ToDo(todo).open()[:50]
    except Exception:                                     # the to-do list is a help here, never a reason to fail
        pass
    return out
