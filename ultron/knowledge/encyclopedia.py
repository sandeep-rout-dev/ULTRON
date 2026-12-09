"""ULTRON's encyclopedia: Simple English Wikipedia, searched offline.

A model with 13.8M parameters can't hold much world knowledge, but it is good at
copying the right words from a tool's result. So instead of knowing that Tokyo is
the capital of Japan, ULTRON looks it up:

    lookup: capital of Japan   ->   Japan: Tokyo is the capital of Japan.

Only the opening part of each article is kept. Search is SQLite's built-in full-text
index plus a few rules here; there is no AI model in it.

Text: Simple English Wikipedia contributors, CC BY-SA 4.0.
"""
from __future__ import annotations

import bz2
import math
import re
import sqlite3
import xml.etree.ElementTree as ET
from pathlib import Path

from ..agents.tools.base import ToolError
from ..security.policy import Action
from .wikitext import infobox, lead, sentences

LONGEST = 240
STOP = set("what whats is are was were the of a an who whom whose where when which how many much did does do in on at for to "
           "and or tell me about please can you know i want find look up lookup search wikipedia called named name it its "
           "there their this that".split())
EDGE = set("what whats is are was were the of a an who where when which how did does do in on at for to and or me about tell "
            "please can you".split())   # words a title never starts or ends with
UNCLEAR = re.compile(r"\b(may|can|might) (mean|refer to)\b", re.I)


def _words(text: str) -> list[str]:
    return [w.removesuffix("'s") for w in re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower().replace("’", "'"))]


def _stem(w: str) -> str:
    for end in ("ies", "es", "s"):
        if len(w) > 4 and w.endswith(end):
            return w[: -len(end)] + ("y" if end == "ies" else "")
    return w


def _content(words) -> set[str]:
    return {_stem(w) for w in words if w not in STOP}


# ------------------------------------------------------------------ building
def pages(dump: Path):
    """(title, wikitext) for every article in a pages-articles dump, redirects as (title, '#REDIRECT target')."""
    with bz2.open(dump, "rb") as f:
        title, ns, text = None, None, None
        for _, el in ET.iterparse(f, events=("end",)):
            tag = el.tag.rsplit("}", 1)[-1]
            if tag == "title":
                title = el.text
            elif tag == "ns":
                ns = el.text
            elif tag == "redirect":
                text = "#REDIRECT " + (el.get("title") or "")
            elif tag == "text" and text is None:
                text = el.text or ""
            elif tag == "page":
                if ns == "0" and title:
                    yield title, text or ""
                title, ns, text = None, None, None
                el.clear()


def build(dump: Path, db: Path, report=print) -> dict:
    """Make the encyclopedia file from a dump. Returns counts."""
    db.parent.mkdir(parents=True, exist_ok=True)
    tmp = db.with_suffix(".building")
    tmp.unlink(missing_ok=True)
    con = sqlite3.connect(tmp)
    con.executescript("""
        CREATE TABLE articles(id INTEGER PRIMARY KEY, title TEXT UNIQUE COLLATE NOCASE, lead TEXT);
        CREATE TABLE redirects(alias TEXT PRIMARY KEY COLLATE NOCASE, title TEXT);
    """)
    counts = {"articles": 0, "redirects": 0, "skipped": 0}
    for n, (title, text) in enumerate(pages(dump), 1):
        if text.upper().startswith("#REDIRECT"):
            target = re.sub(r"^#REDIRECT\s*:?\s*(\[\[)?", "", text, flags=re.I).split("]]")[0].split("#")[0].strip()
            if target:
                con.execute("INSERT OR IGNORE INTO redirects VALUES (?, ?)", (title, target))
                counts["redirects"] += 1
            continue
        body = lead(text)
        if len(body) < 40 or UNCLEAR.search(body[:300]):
            counts["skipped"] += 1
            continue
        facts = infobox(text, title)
        if facts:                                        # after the first sentence, so they are read early
            said = sentences(body)
            body = " ".join(said[:1] + facts + said[1:])
        con.execute("INSERT OR IGNORE INTO articles(title, lead) VALUES (?, ?)", (title, body[:2000]))
        counts["articles"] += 1
        if n % 50000 == 0:
            report(f"{n:,} pages read, {counts['articles']:,} articles kept")
    con.executescript("""
        CREATE VIRTUAL TABLE search USING fts5(title, lead, content='articles', content_rowid='id');
        INSERT INTO search(search) VALUES ('rebuild');
    """)
    con.commit()
    con.close()
    tmp.replace(db)
    return counts


# ------------------------------------------------------------------ looking up
class Encyclopedia:
    def __init__(self, db: Path | str):
        self.con = sqlite3.connect(f"file:{Path(db).as_posix()}?mode=ro", uri=True, check_same_thread=False)
        self.con.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp.vocab USING fts5vocab(main, search, 'row')")
        self.size = self.con.execute("SELECT count(*) FROM articles").fetchone()[0]
        self._idf: dict[str, float] = {}

    def idf(self, word: str) -> float:
        """How rare a word is: 'ireland' counts for much more than 'capital'."""
        if word not in self._idf:
            row = self.con.execute("SELECT doc FROM vocab WHERE term = ?", (word,)).fetchone()
            self._idf[word] = math.log((self.size + 1) / ((row[0] if row else 0) + 1))
        return self._idf[word]

    def _exact(self, phrase: str) -> tuple[str, str] | None:
        row = self.con.execute("SELECT title, lead FROM articles WHERE title = ?", (phrase,)).fetchone()
        if row is None:
            alias = self.con.execute("SELECT title FROM redirects WHERE alias = ?", (phrase,)).fetchone()
            if alias:
                row = self.con.execute("SELECT title, lead FROM articles WHERE title = ?", (alias[0],)).fetchone()
        return row

    def _search(self, terms: list[str], joiner: str, limit: int):
        match = f" {joiner} ".join(f'"{t}"' for t in terms)
        return self.con.execute(
            "SELECT articles.title, articles.lead FROM search JOIN articles ON articles.id = search.rowid "
            "WHERE search MATCH ? ORDER BY bm25(search, 10.0, 1.0) LIMIT ?", (match, limit)).fetchall()

    def candidates(self, query: str) -> dict[str, tuple[str, bool]]:
        """title -> (opening text, whether the query names it exactly)"""
        words = _words(query)
        found = {}
        for n in range(min(len(words), 6), 0, -1):       # every run of words that could be a title
            for i in range(len(words) - n + 1):
                run = words[i:i + n]
                if run[0] in EDGE or run[-1] in EDGE or all(w in STOP for w in run):
                    continue
                row = self._exact(" ".join(run))
                if row:
                    found.setdefault(row[0], (row[1], True))
        terms = sorted({w for w in words if w not in STOP})
        if terms:
            for title, body in self._search(terms, "AND", 15) + self._search(terms, "OR", 15):
                found.setdefault(title, (body, False))
        return found

    def lookup(self, query: str) -> str:
        """'capital of Japan' -> 'Capital of Japan: The capital of Japan is Tokyo.'"""
        want = {w for w in _words(query) if w not in STOP}
        if not want:
            raise ToolError("I need to know what to look up")
        weight = {w: self.idf(w) for w in want}
        stems = {_stem(w): w for w in want}

        def has(text: str) -> set[str]:
            return {stems[s] for s in map(_stem, _words(text)) if s in stems}
        best, best_score = None, 0.0
        for rank, (title, (body, named)) in enumerate(self.candidates(query).items()):
            in_title = has(title)
            # the article the question names, and main articles (long opening text), come first
            prior = (sum(weight[w] for w in in_title) if named else 0) + math.log10(max(len(body), 100)) - 0.02 * rank
            for i, sentence in enumerate((sentences(body) or [body])[:12]):
                in_sentence = has(sentence)
                score = (sum(weight[w] for w in in_title | in_sentence) + 0.5 * sum(weight[w] for w in in_sentence)
                         + prior - 0.05 * i)
                if score > best_score:
                    best, best_score = (title, sentence), score
        total = sum(weight.values())
        if best is None or best_score - 3.3 < 0.4 * total:
            raise ToolError(f"I found nothing about {query.strip()}")
        text = f"{best[0]}: {best[1]}"
        if len(text) > LONGEST:
            text = text[:LONGEST].rsplit(" ", 1)[0] + "…"
        return text


def lookup_tool(book: Encyclopedia):
    """The `lookup` tool: reading the encyclopedia changes nothing, so it never needs a yes."""
    return lambda text: Action(f"Look up {text.strip()}", lambda: book.lookup(text))
