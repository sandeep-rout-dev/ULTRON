"""Document cleaning and quality filtering.

Training on junk teaches junk. Every document passes through clean_document,
which repairs harmless formatting problems and rejects documents that are
mostly noise. Rejections are counted by reason so the data report shows
exactly what was removed and why.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f​﻿]")
_TRAILING_WS = re.compile(r"[ \t]+\n")
_MANY_BLANKS = re.compile(r"\n{3,}")


@dataclass(frozen=True)
class CleanConfig:
    min_chars: int = 50
    max_chars: int = 200_000
    min_alpha_ratio: float = 0.55        # letters / non-space chars (code sources should lower this)
    max_dup_line_ratio: float = 0.3      # share of lines that are repeats (menus, boilerplate)
    min_words: int = 8


class Cleaner:
    def __init__(self, cfg: CleanConfig = CleanConfig()):
        self.cfg = cfg
        self.stats = Counter()

    def __call__(self, text: str) -> str | None:
        self.stats["seen"] += 1
        if not isinstance(text, str):
            self.stats["reject_not_text"] += 1
            return None
        text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
        text = _CONTROL.sub("", text)
        text = _TRAILING_WS.sub("\n", text)
        text = _MANY_BLANKS.sub("\n\n", text).strip()

        c = self.cfg
        if len(text) < c.min_chars:
            return self._reject("too_short")
        if len(text) > c.max_chars:
            return self._reject("too_long")
        if len(text.split()) < c.min_words:
            return self._reject("too_few_words")
        nonspace = sum(1 for ch in text if not ch.isspace())
        alpha = sum(1 for ch in text if ch.isalpha())
        if nonspace == 0 or alpha / nonspace < c.min_alpha_ratio:
            return self._reject("mostly_symbols")
        lines = [l for l in text.split("\n") if l.strip()]
        if len(lines) >= 5:
            dup = 1 - len(set(lines)) / len(lines)
            if dup > c.max_dup_line_ratio:
                return self._reject("repeated_lines")
        self.stats["kept"] += 1
        return text

    def _reject(self, reason: str):
        self.stats[f"reject_{reason}"] += 1
        return None
