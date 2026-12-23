"""What the user set on the Settings page, kept in a small JSON file. Anything damaged or out of range counts as the default."""
from __future__ import annotations

import json
import os
from pathlib import Path

DEFAULTS = {"speak_replies": False, "listen_at_start": False, "check_seconds": 5, "reader": "own", "threads": 8}
CHOICES = {"speak_replies": (False, True), "listen_at_start": (False, True), "check_seconds": tuple(range(3, 16)),
           "reader": ("own", "windows"), "threads": (4, 8, 12)}


class Settings:
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def read(self) -> dict:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        except (OSError, ValueError):
            raw = {}
        raw = raw if isinstance(raw, dict) else {}
        return {k: raw[k] if k in raw and raw[k] in CHOICES[k] and type(raw[k]) is type(v) else v for k, v in DEFAULTS.items()}

    def set(self, key: str, value) -> None:
        if key not in CHOICES or value not in CHOICES[key] or type(value) is not type(DEFAULTS[key]):
            raise ValueError(f"{value!r} is not possible for {key}")
        now = self.read()
        now[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = self.path.with_name(self.path.name + ".new")
        with new.open("w", encoding="utf-8") as f:
            json.dump(now, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        new.replace(self.path)
