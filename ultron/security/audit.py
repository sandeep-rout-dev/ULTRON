"""The log of everything ULTRON does with its tools.

One JSON line per event, only ever added to. Each line carries a fingerprint of the
one before, so a line that was changed or taken out is noticed (check()). None of
ULTRON's tools can reach this file: they only work inside its own folder.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

from ..memory.long_term.store import SECRET
from ..paths import AUDIT

START = "0" * 64


def _fingerprint(row: dict) -> str:
    return hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _clean(text: str, limit: int = 300) -> str:
    if SECRET.search(text):
        return "(hidden: looks like a password or card number)"
    return text if len(text) <= limit else text[:limit] + "…"


class AuditLog:
    def __init__(self, path: str | Path = AUDIT):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def add(self, event: str, tool: str, level: str, summary: str, result: str = "") -> None:
        """Raises OSError if it cannot be written; then the action must not go ahead."""
        with self._lock:
            rows = self.read()
            row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "event": event, "tool": tool, "level": level,
                   "summary": _clean(summary), "result": _clean(result), "before": rows[-1]["id"] if rows else START}
            row["id"] = _fingerprint(row)
            with self.path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())

    def read(self) -> list[dict]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                row = None
            out.append(row if isinstance(row, dict) and "id" in row else {"id": "", "event": "damaged", "summary": line[:200]})
        return out

    def check(self) -> int | None:
        """The first line that was changed, or None if all is well."""
        before = START
        for n, row in enumerate(self.read(), 1):
            row = dict(row)
            id = row.pop("id")
            if row.get("before") != before or _fingerprint(row) != id:
                return n
            before = id
        return None
