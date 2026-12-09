"""A to-do list, kept in a file."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from ...security.policy import Action
from .base import ToolError


class ToDo:
    def __init__(self, path: str | Path):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS tasks (id INTEGER PRIMARY KEY, text TEXT NOT NULL, done INTEGER NOT NULL DEFAULT 0)")
        self.db.commit()

    def open(self) -> list[str]:
        return [t for t, in self.db.execute("SELECT text FROM tasks WHERE NOT done ORDER BY id")]

    def add(self, text: str) -> Action:
        text = " ".join(text.split()).rstrip(".")
        if not text:
            raise ToolError("which task?")
        if len(text) > 100:
            raise ToolError("that is too long")

        def do():
            if text.lower() not in map(str.lower, self.open()):
                with self.db:
                    self.db.execute("INSERT INTO tasks (text) VALUES (?)", (text,))
            return "added"
        return Action(f"Add to the to-do list: {text}", do)

    def list(self, text: str) -> Action:
        return Action("Read the to-do list", lambda: ", ".join(self.open()) or "nothing")

    def finish(self, text: str) -> Action:
        text = " ".join(text.split()).rstrip(".")

        def do():
            with self.db:
                if not self.db.execute("UPDATE tasks SET done = 1 WHERE NOT done AND lower(text) = lower(?)", (text,)).rowcount:
                    raise ToolError("that is not on the list")
            return "done"
        return Action(f"Tick off: {text}", do)
