"""Wiki markup -> plain sentences.

Only the opening part of an article is kept (everything before the first heading):
that is where an encyclopedia says what a thing is.
"""
from __future__ import annotations

import re

_COMMENT = re.compile(r"<!--.*?-->", re.S)
_REF = re.compile(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>", re.S | re.I)
_TAG_BLOCK = re.compile(r"<(gallery|math|score|timeline|syntaxhighlight|code|pre|imagemap)[^>]*>.*?</\1>", re.S | re.I)
_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_EXTERNAL = re.compile(r"\[https?://[^\s\]]+\s*([^\]]*)\]")
_QUOTES = re.compile(r"'{2,}")
_DROP_LINKS = ("file:", "image:", "category:", "media:", "wikt:", "wiktionary:")
_EMPTY_BRACKETS = re.compile(r"\(\s*[,;:]?\s*\)")
_SPACE = re.compile(r"[ \t]+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(])")
_ABBREVIATIONS = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|St|Jr|Sr|Mt|No|vs|etc|e\.g|i\.e|U\.S|c)\.$")


_POWER = re.compile(r"(?<=\d)<sup>\s*([-\u2212]?\d+)\s*</sup>", re.I)
_INNER = re.compile(r"\{\{([^{}]*)\}\}")                              # a template with no template inside it
_BETWEEN = {"to": "to", "-": "to", "\u2013": "to", "and": "and", "or": "or", "by": "by", "x": "by", "\u00d7": "by"}
_UNITS = {"km2": "square km", "m2": "square m", "cm2": "square cm", "sqmi": "square miles", "mi2": "square miles",
          "sqft": "square feet", "ft2": "square feet", "mi": "miles", "acre": "acres", "in": "inches", "ft": "feet",
          "yd": "yards", "lb": "pounds", "C": "\u00b0C", "F": "\u00b0F", "c": "\u00b0C", "f": "\u00b0F"}


def _quantity(args: list[str]) -> str:
    """The arguments of {{convert}}, as the article shows them before the conversion: 3|to|12|m -> '3 to 12 m'."""
    out, i = [args[0]], 1
    while i + 1 < len(args) and args[i] in _BETWEEN:
        out += [_BETWEEN[args[i]], args[i + 1]]
        i += 2
    if i < len(args):
        out.append(_UNITS.get(args[i], args[i]))
        if i + 2 < len(args) and args[i] in ("ft", "lb", "st") and re.fullmatch(r"[\d.]+", args[i + 1]):
            out += [args[i + 1], _UNITS.get(args[i + 2], args[i + 2])]   # 5 feet 11 inches
    return " ".join(out)


def _template(m: re.Match) -> str:
    """Keep the words and numbers a reader sees in the commonest templates; anything else is removed."""
    if "|" not in m.group(1):
        return ""
    name, *args = [a.strip() for a in m.group(1).split("|")]
    args = [re.sub(r"^\d+=", "", a) for a in args if not re.match(r"^[A-Za-z][\w \-]*=", a)]
    name = name.lower().replace("_", " ")
    if not args or not args[0]:
        return ""
    if name in ("convert", "cvt"):
        return _quantity(args) if re.search(r"\d", args[0]) else ""
    if name in ("nowrap", "nobr", "small", "abbr", "val"):
        return args[0]
    if name in ("lang", "transl", "transliteration") and len(args) > 1:
        return args[-1] if all(ch < "\u0250" for ch in args[-1]) else ""      # other scripts are left out
    if name in ("circa", "c."):
        return f"around {args[0]}"
    return ""


def _templates(text: str) -> str:
    """Templates from the inside out, so one inside another is kept too. What is left unclosed goes."""
    for _ in range(12):
        text, n = _INNER.subn(_template, text)
        if not n:
            break
    return _strip_nested(text, "{{", "}}")


def _strip_nested(text: str, start: str, end: str) -> str:
    """Remove every start...end block, however deeply nested."""
    out, depth, i = [], 0, 0
    while i < len(text):
        if text.startswith(start, i):
            depth, i = depth + 1, i + len(start)
        elif depth and text.startswith(end, i):
            depth, i = depth - 1, i + len(end)
        else:
            if not depth:
                out.append(text[i])
            i += 1
    return "".join(out)


def _links(text: str) -> str:
    """[[target|shown]] -> shown, [[target]] -> target; files and categories go (captions too)."""
    out, i = [], 0
    while True:
        j = text.find("[[", i)
        if j < 0:
            out.append(text[i:])
            return "".join(out)
        out.append(text[i:j])
        depth, k = 0, j
        while k < len(text):                             # find the matching ]]
            if text.startswith("[[", k):
                depth, k = depth + 1, k + 2
            elif text.startswith("]]", k):
                depth, k = depth - 1, k + 2
                if not depth:
                    break
            else:
                k += 1
        inner = text[j + 2:k - 2]
        if not inner.lower().lstrip(":").startswith(_DROP_LINKS):
            shown = _links(inner).split("|")[-1]
            out.append(shown)
        i = k


def lead(wikitext: str) -> str:
    """The article's opening paragraphs as plain text."""
    return _clean(re.split(r"\n\s*==", "\n" + wikitext, maxsplit=1)[0])


# Sections at the end of an article that are lists of links, not text
END_SECTIONS = {"references", "other websites", "related pages", "notes", "sources", "gallery", "further reading",
                "external links", "see also", "bibliography", "footnotes"}


def article(wikitext: str) -> str:
    """The whole article as plain text, one paragraph per section, without headings or link lists
    (pretraining text for ULTRON-small)."""
    parts = re.split(r"\n\s*(={2,6})\s*([^=\n]+?)\s*\1\s*(?=\n)", "\n" + wikitext)
    out = [_clean(parts[0])]
    for i in range(1, len(parts) - 2, 3):
        if parts[i + 1].strip().lower() in END_SECTIONS:
            continue
        out.append(_clean(parts[i + 2]))
    return "\n\n".join(p for p in out if p)


def _clean(text: str) -> str:
    text = _COMMENT.sub("", text)
    text = _REF.sub("", text)
    text = _TAG_BLOCK.sub("", text)
    text = _POWER.sub(r"^\1", text)
    text = _templates(text)
    text = _strip_nested(text, "{|", "|}")
    text = _links(text)
    text = _EXTERNAL.sub(r"\1", text)
    text = _TAG.sub("", text)
    text = _QUOTES.sub("", text)
    text = text.replace("&nbsp;", " ").replace("&ndash;", "-").replace("&mdash;", "-").replace("&amp;", "&")
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith(("*", "#", ":", ";", "|", "!", "__"))]
    text = _EMPTY_BRACKETS.sub("", " ".join(lines))
    text = _SPACE.sub(" ", text).replace(" ,", ",").replace(" .", ".")
    return text.strip()


FIELDS = {"capital": "capital", "currency": "currency", "official languages": "official language",
          "official language": "official language", "languages": "language", "largest city": "largest city",
          "author": "author", "known for": "known for", "occupation": "occupation", "nationality": "nationality",
          "genre": "genre", "founder": "founder", "location": "location", "country": "country",
          "continent": "continent", "director": "director", "inventor": "inventor", "discovered by": "discoverer"}


def _split_top(text: str) -> list[str]:
    """Split on | that are not inside [[ ]] or {{ }}."""
    out, depth, cur, i = [], 0, [], 0
    while i < len(text):
        two = text[i:i + 2]
        if two in ("[[", "{{"):
            depth, i = depth + 1, i + 2
            cur.append(two)
            continue
        if two in ("]]", "}}"):
            depth, i = max(0, depth - 1), i + 2
            cur.append(two)
            continue
        if text[i] == "|" and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(text[i])
        i += 1
    out.append("".join(cur))
    return out


def infobox(wikitext: str, title: str) -> list[str]:
    """A few infobox fields as sentences: '| capital = [[Santiago]]' -> 'The capital of Chile is Santiago.'"""
    start = wikitext.lower().find("{{infobox")
    if start < 0:
        return []
    depth, i = 0, start
    while i < len(wikitext):
        if wikitext.startswith("{{", i):
            depth, i = depth + 1, i + 2
        elif wikitext.startswith("}}", i):
            depth, i = depth - 1, i + 2
            if not depth:
                break
        else:
            i += 1
    found: dict[str, str] = {}
    for part in _split_top(wikitext[start + 2:i - 2])[1:]:
        key, eq, value = part.partition("=")
        label = FIELDS.get(re.sub(r"[\d_]+", " ", key).strip().lower())
        if not eq or not label:
            continue
        value = _strip_nested(_REF.sub("", _COMMENT.sub("", value)), "{{", "}}")
        value = _TAG.sub(", ", _QUOTES.sub("", _links(value))).replace("\n", ", ")
        value = re.sub(r"\s*,(\s*,)+", ",", _SPACE.sub(" ", value)).strip(" ,;()")
        if 1 <= len(value) <= 80 and not value.isdigit():
            found.setdefault(label, value)
    # "largest_city = capital" means the capital is also the largest city
    if found.get("largest city", "").lower() in CAPITAL_WORDS:
        if "capital" in found:
            found["largest city"] = found["capital"]
        else:
            del found["largest city"]
    return [f"The {label} of {title} is {value}." for label, value in found.items()]


CAPITAL_WORDS = {"capital", "capital city", "the capital", "capital and largest city", "the capital city"}


def sentences(text: str) -> list[str]:
    parts, out = _SENTENCE.split(text), []
    for p in parts:
        if out and _ABBREVIATIONS.search(out[-1]):      # "Dr. Smith" is one sentence
            out[-1] += " " + p
        else:
            out.append(p)
    return [s.strip() for s in out if len(s.split()) >= 3]
