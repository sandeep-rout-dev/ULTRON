"""Tidy what the speech model wrote down before ULTRON reads it, so a spoken request looks like a typed one.

Worked out on spoken *practice* requests only (scripts/spoken_dev.py, scripts/spoken_agent_dev.py), never on a frozen
test. What it found:
- Whisper writes "notes.txt" as "notes.text", "Notes.Text", "notes dot text" or "notes TXT", capitalises file names,
  runs a word into a file name ("openschool.txt") and writes ULTRON as "Ultron".
- Sums come out in words ("64 slash 4", "52 plus 14"), large numbers with commas ("852,554") or, in an Indian
  voice, in lakhs ("8 lacks 52554" for 852554).
- Code read aloud comes out as "print, 52 plus 14." or "print, max, 38, 13": the brackets are lost and are put back
  for a few simple shapes. Anything else is left as heard.
- A colon after a file name becomes a comma ("in soldier.md, bring eggs"); "disk" becomes "disc"; "vs code"
  becomes "versus code" or "VS Code".
Misheard made-up names and sound-alike words ("by" for "buy") can't be repaired here; names that are on the
computer are put right later (voice/names.py)."""
from __future__ import annotations

import re

EXTENSIONS = {"text": "txt", "txt": "txt", "md": "md", "doc": "doc", "docx": "docx", "py": "py", "csv": "csv",
              "json": "json", "pdf": "pdf"}
ENDS = "txt|md|doc|docx|py|csv|json|pdf"
FILE = re.compile(r"\b([A-Za-z0-9][\w\-]*)\s*(?:\.\s*|\s+dot\s+)(" + "|".join(EXTENSIONS) + r")\b", re.IGNORECASE)
# 'ruler TXT': an ending said as letters. Only endings that are never words, and never after a small word ('the PDF').
LETTERS = re.compile(r"\b([A-Za-z0-9][\w\-]*)\s+((?i:txt)|MD|PY|CSV|JSON|PDF)\b")
SMALL = {"the", "a", "an", "and", "or", "about", "my", "this", "that", "of", "to", "in", "is", "it", "your"}
GLUED = re.compile(r"\b(open|read|file|called|named|delete|show)([A-Za-z][\w\-]{3,})\.(" + ENDS + r")\b", re.IGNORECASE)
LAKH = re.compile(r"\b(\d+)\s+(?:lakhs?|lacks?|lacs?|lakh)\b(?:\s+(\d{1,2},?\d{3}|\d{1,5})\b)?", re.IGNORECASE)
COMMAS = re.compile(r"\b\d{1,3}(?:,\d{3})+\b")
SAID = [("slash slash", "//"), ("divided by", "/"), ("multiplied by", "*"), ("plus", "+"), ("minus", "-"),
        ("times", "*"), ("slash", "/"), ("percent", "%"), ("modulo", "%"), ("mod", "%")]
OPS = [(re.compile(rf"\b(\d+)\s+{w}\s+(\d+)\b", re.IGNORECASE), s) for w, s in SAID] + [(re.compile(r"\b(\d+)\s*%\s*(\d+)\b"), "%")]
CODE_CUE = re.compile(r"\b(run|execute|python|code|does)\b", re.IGNORECASE)
PRINT = re.compile(r"\bprint(,?)\s+(.+?)(,\s*print)?\s*([.?!]?)\s*$", re.IGNORECASE)
COLON_AFTER = re.compile(r"(\b[\w\-]+\.(?:" + ENDS + r")(?: in it)?),\s+(?!(?:and|then|please|ultron|thanks|thank|okay|ok|now|if|but|or|so)\b)"
                         r"(?![\w\-]+\.(?:" + ENDS + r")\b)", re.IGNORECASE)
WRITE_CUE = re.compile(r"\b(save|write|note|put|make|create|new)\b", re.IGNORECASE)


def _file(m: re.Match) -> str:
    return f"{m.group(1).lower()}.{EXTENSIONS[m.group(2).lower()]}"


def _letters(m: re.Match) -> str:
    return m.group(0) if m.group(1).lower() in SMALL else f"{m.group(1).lower()}.{m.group(2).lower()}"


def _glued(m: re.Match) -> str:
    from .names import ordinary
    if f"{m.group(1)}{m.group(2)}".lower() in ordinary():
        return m.group(0)
    return f"{m.group(1)} {m.group(2)}.{m.group(3)}"


def _lakh(m: re.Match) -> str:
    rest = int(m.group(2).replace(",", "")) if m.group(2) else 0
    return str(int(m.group(1)) * 100000 + rest) if rest < 100000 else m.group(0)


def _code(body: str, bare_ok: bool) -> str | None:
    """'52 + 14' -> 'print(52 + 14)'; 'max, 38, 13' -> 'print(max(38, 13))'; 'kitchen.upper' -> "print('kitchen'.upper())"."""
    b = body.strip(" ,")
    if re.fullmatch(r"\d+ (?:\+|-|\*|/|//|%) \d+", b):
        return f"print({b})"
    m = re.fullmatch(r"(max|min)\s*,?\s*(\d+)\s*,?\s*(\d+)", b, re.IGNORECASE)
    if m:
        return f"print({m.group(1).lower()}({m.group(2)}, {m.group(3)}))"
    m = re.fullmatch(r"sum\s*,?\s*(\d+)\s*,?\s*(\d+)", b, re.IGNORECASE)
    if m:
        return f"print(sum([{m.group(1)}, {m.group(2)}]))"
    m = re.fullmatch(r"(?:len|lens|length)\s*,?\s*([A-Za-z]+)", b, re.IGNORECASE)
    if m:
        return f"print(len('{m.group(1).lower()}'))"
    m = re.fullmatch(r"([A-Za-z]+)\s*,?\s*(?:\.|dot\s+)(upper|lower|title|strip)", b, re.IGNORECASE)
    if m:
        return f"print('{m.group(1).lower()}'.{m.group(2).lower()}())"
    if bare_ok and re.fullmatch(r"[A-Za-z]+", b):
        return f"print({b.lower()})"
    return None


def _spoken_code(text: str) -> str:
    if not CODE_CUE.search(text):
        return text
    m = PRINT.search(text)
    if not m:
        return text
    code = _code(m.group(2), bare_ok=bool(m.group(1)))
    if code is None:
        return text
    tail = f" print{m.group(4)}" if m.group(3) else ""
    return text[:m.start()] + code + tail


def tidy(text: str) -> str:
    """'Show me Orange dot text.' -> 'Show me orange.txt.'; 'Hey Ultron' -> 'Hey ULTRON'; 'Run print, 52 plus 14.' ->
    'Run print(52 + 14)'."""
    text = FILE.sub(_file, text.strip())
    text = LETTERS.sub(_letters, text)
    text = GLUED.sub(_glued, text)
    text = LAKH.sub(_lakh, text)
    text = COMMAS.sub(lambda m: m.group(0).replace(",", ""), text)
    for pattern, sign in OPS:
        text = pattern.sub(rf"\1 {sign} \2", text)
    text = _spoken_code(text)
    text = re.sub(r"\b(d)isc\b", r"\1isk", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:versus|vs)\s+code\b", "vs code", text, flags=re.IGNORECASE)
    if WRITE_CUE.search(text):
        text = COLON_AFTER.sub(r"\1: ", text)
    return re.sub(r"\bultron\b", "ULTRON", text, flags=re.IGNORECASE)
