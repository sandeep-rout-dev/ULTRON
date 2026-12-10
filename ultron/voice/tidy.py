"""Tidy what the speech model wrote down before ULTRON reads it, so a spoken request looks like a typed one.

Worked out on spoken *practice* requests only (scripts/spoken_dev.py), never on a frozen test. What it found:
Whisper writes "notes.txt" as "notes.text", "Notes.Text" or "notes dot text", capitalises file names, and writes
ULTRON as "Ultron". Misheard words and code read aloud can't be repaired here."""
from __future__ import annotations

import re

EXTENSIONS = {"text": "txt", "txt": "txt", "md": "md", "doc": "doc", "docx": "docx", "py": "py", "csv": "csv",
              "json": "json", "pdf": "pdf"}
FILE = re.compile(r"\b([A-Za-z0-9][\w\-]*)\s*(?:\.\s*|\s+dot\s+)(" + "|".join(EXTENSIONS) + r")\b", re.IGNORECASE)


def _file(m: re.Match) -> str:
    return f"{m.group(1).lower()}.{EXTENSIONS[m.group(2).lower()]}"


def tidy(text: str) -> str:
    """'Show me Orange dot text.' -> 'Show me orange.txt.'; 'Hey Ultron' -> 'Hey ULTRON'."""
    text = FILE.sub(_file, text.strip())
    return re.sub(r"\bultron\b", "ULTRON", text, flags=re.IGNORECASE)
