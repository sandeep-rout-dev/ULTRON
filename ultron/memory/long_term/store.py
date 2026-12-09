"""ULTRON's long-term memory: a SQLite file.

Memories are short sentences in ULTRON's words to the user ("Your name is Sam.").
Being plain sentences, they can be read, searched, shown and deleted by anyone.

* A newer fact about the same thing replaces the old one ("You live in Pune." ->
  "You live in Delhi."). The old one is kept, hidden, until the new one is deleted.
* Deleting really deletes: the text, what it replaced, and its search entry.
* Passwords, card numbers and the like are refused.
"""
from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from ...paths import MEMORY

KINDS = ("fact", "preference", "note")
MAX_CHARS = 300

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (id INTEGER PRIMARY KEY, started_at REAL NOT NULL, title TEXT NOT NULL DEFAULT '');
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY, conv_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL, text TEXT NOT NULL, ts REAL NOT NULL);
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY, kind TEXT NOT NULL, text TEXT NOT NULL, subject TEXT, created REAL NOT NULL,
    last_used REAL, conv_id INTEGER REFERENCES conversations(id) ON DELETE SET NULL,
    replaced_by INTEGER REFERENCES memories(id) ON DELETE CASCADE);
CREATE INDEX IF NOT EXISTS messages_conv ON messages(conv_id);
CREATE INDEX IF NOT EXISTS memories_replaced ON memories(replaced_by);
CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(text, content='memories', content_rowid='id',
    tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS memories_ai AFTER INSERT ON memories BEGIN
    INSERT INTO memories_fts(rowid, text) VALUES (new.id, new.text); END;
CREATE TRIGGER IF NOT EXISTS memories_ad AFTER DELETE ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, text) VALUES ('delete', old.id, old.text); END;
CREATE TRIGGER IF NOT EXISTS memories_au AFTER UPDATE OF text ON memories BEGIN
    INSERT INTO memories_fts(memories_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO memories_fts(rowid, text) VALUES (new.id, new.text); END;
"""

SECRET = re.compile(r"\b(pass\s?(word|code|phrase)s?|pin( code| number)?|cvv|otp|api key|secret key|aadhaar|social security|"
                    r"(credit|debit) card)\b|(?:\d[ -]?){12,}", re.I)
# "Your favorite color is red." and "Your favorite color is blue." are about the same thing.
SUBJECT = re.compile(r"^(your .+?) (?:is|are)\b|^(you live) in\b|^(you have a pet)\b|^(you are) \d+ (years old)", re.I)


class MemoryRefused(ValueError):
    pass


@dataclass(frozen=True)
class Memory:
    id: int
    kind: str
    text: str
    created: float
    last_used: float | None = None


def subject_of(text: str) -> str | None:
    m = SUBJECT.match(text)
    return " ".join(g for g in m.groups() if g).lower() if m else None


class MemoryStore:
    def __init__(self, path: str | Path = MEMORY):
        self.path = path
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.execute("PRAGMA secure_delete = ON")     # deleted text is overwritten, not just unlinked
        self.db.executescript(SCHEMA)
        self.db.execute("INSERT INTO memories_fts(memories_fts, rank) VALUES ('secure-delete', 1)")
        self.db.commit()

    def close(self):
        self.db.close()

    # ------------------------------------------------------------ memories
    def _rows(self, where: str, args=()) -> list[Memory]:
        return [Memory(*r) for r in self.db.execute(
            f"SELECT m.id, m.kind, m.text, m.created, m.last_used FROM memories m {where}", args)]

    @staticmethod
    def _clean(text: str) -> str:
        text = " ".join(text.split())
        if not text:
            raise MemoryRefused("there is nothing to remember")
        if len(text) > MAX_CHARS:
            raise MemoryRefused("that is too long to remember")
        if SECRET.search(text):
            raise MemoryRefused("passwords and card numbers are not kept")
        return text

    def add(self, text: str, kind: str = "fact", conv_id: int | None = None) -> Memory:
        """Remember a sentence. The same sentence twice is kept once."""
        text = self._clean(text)
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        same = self._rows("WHERE m.replaced_by IS NULL AND lower(m.text) = lower(?)", (text,))
        if same:
            return same[0]
        subject = subject_of(text)
        with self.db:
            new = self.db.execute("INSERT INTO memories (kind, text, subject, created, conv_id) VALUES (?, ?, ?, ?, ?)",
                                  (kind, text, subject, time.time(), conv_id)).lastrowid
            if subject:
                self.db.execute("UPDATE memories SET replaced_by = ? WHERE subject = ? AND replaced_by IS NULL AND id != ?",
                                (new, subject, new))
        return self.get(new)

    def get(self, id: int) -> Memory | None:
        return next(iter(self._rows("WHERE m.id = ?", (id,))), None)

    def all(self) -> list[Memory]:
        """Current memories, newest first."""
        return self._rows("WHERE m.replaced_by IS NULL ORDER BY m.id DESC")

    def history(self, id: int) -> list[Memory]:
        """What this memory replaced, newest first."""
        return self._rows("JOIN (WITH RECURSIVE old(id) AS (SELECT id FROM memories WHERE replaced_by = ? UNION "
                          "SELECT x.id FROM memories x JOIN old ON x.replaced_by = old.id) SELECT id FROM old) o "
                          "ON o.id = m.id ORDER BY m.id DESC", (id,))

    def update(self, id: int, text: str) -> Memory:
        text = self._clean(text)
        with self.db:
            if not self.db.execute("UPDATE memories SET text = ?, subject = ? WHERE id = ?",
                                   (text, subject_of(text), id)).rowcount:
                raise KeyError(id)
        return self.get(id)

    def delete(self, id: int) -> bool:
        """Delete a memory for good, with everything it replaced."""
        with self.db:
            return self.db.execute("DELETE FROM memories WHERE id = ?", (id,)).rowcount > 0

    def touch(self, ids: list[int]):
        with self.db:
            self.db.executemany("UPDATE memories SET last_used = ? WHERE id = ?", [(time.time(), i) for i in ids])

    def match(self, terms: list[str], limit: int) -> list[Memory]:
        """Current memories containing any of the terms, best first (BM25)."""
        if not terms:
            return []
        query = " OR ".join('"' + t.replace('"', "") + '"' for t in terms)
        return self._rows("JOIN memories_fts f ON f.rowid = m.id WHERE memories_fts MATCH ? AND m.replaced_by IS NULL "
                          "ORDER BY bm25(memories_fts), m.id DESC LIMIT ?", (query, limit))

    # ------------------------------------------------------------ conversations
    def start_conversation(self, title: str = "") -> int:
        with self.db:
            return self.db.execute("INSERT INTO conversations (started_at, title) VALUES (?, ?)",
                                   (time.time(), title)).lastrowid

    def log(self, conv_id: int, role: str, text: str) -> int:
        with self.db:
            return self.db.execute("INSERT INTO messages (conv_id, role, text, ts) VALUES (?, ?, ?, ?)",
                                   (conv_id, role, text, time.time())).lastrowid

    def conversation(self, conv_id: int) -> list[dict]:
        return [{"role": r, "content": t} for r, t in
                self.db.execute("SELECT role, text FROM messages WHERE conv_id = ? ORDER BY id", (conv_id,))]

    def conversations(self) -> list[tuple[int, float, str]]:
        return self.db.execute("SELECT id, started_at, title FROM conversations ORDER BY id DESC").fetchall()

    def delete_conversation(self, conv_id: int) -> bool:
        with self.db:
            return self.db.execute("DELETE FROM conversations WHERE id = ?", (conv_id,)).rowcount > 0
