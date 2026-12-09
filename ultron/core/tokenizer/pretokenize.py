"""Pre-tokenization: split text into chunks before BPE runs.

BPE merges are learned and applied *inside* each chunk only, never across
chunks. That keeps tokens meaningful: a merge can join "ing" or " the", but
never glue the end of one word to the start of the next with its punctuation.

The rules follow the widely used GPT-style split (a regex, not a model),
with one deliberate change: every digit is its own chunk. "2026" becomes
"2", "0", "2", "6", so the model always sees numbers digit by digit, the
same way in every context. That makes arithmetic far easier to learn than
when "2026" might be one token and "2027" two.

Alternatives, in priority order (first match wins at each position):
  1. English contractions:            's 't 're 've 'm 'll 'd
  2. A word, with at most one leading non-letter (usually the space before it,
     or "_" / "." in code, e.g. " hello", "_name", ".append")
  3. A single digit
  4. A run of punctuation/symbols, optional leading space, plus any newlines
     right after it (e.g. " (", "):\n", " +=")
  5. Whitespace ending in newline(s) (blank lines, indentation before a break)
  6. Whitespace not followed by a non-space (indentation, minus the last space,
     which attaches to the following word as rule 2's leading space)
  7. Any other whitespace
"""
import regex

PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)"""
    r"""|[^\r\n\p{L}\p{N}]?+\p{L}+"""
    r"""|\p{N}"""
    r"""| ?[^\s\p{L}\p{N}]++[\r\n]*"""
    r"""|\s*[\r\n]"""
    r"""|\s+(?!\S)"""
    r"""|\s+"""
)

_COMPILED = regex.compile(PATTERN)


def pretokenize(text: str) -> list[str]:
    """Split text into chunks. Concatenating the chunks always gives back the text."""
    return _COMPILED.findall(text)


def iter_pretokens(text: str):
    for m in _COMPILED.finditer(text):
        yield m.group()
