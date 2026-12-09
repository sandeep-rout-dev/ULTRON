"""A calculator for ULTRON.

It reads the sum with its own small parser and never uses eval(), so whatever
the model writes can only ever be arithmetic. Working in exact fractions means
0.1 + 0.2 is 0.3.

    sum     = product (("+" | "-") product)*
    product = signed (("*" | "/") signed)*
    signed  = "-"* value "%"*
    value   = number | "(" sum ")"
"""
from __future__ import annotations

import re
from fractions import Fraction

from .base import ToolError

MAX_CHARS, MAX_DEPTH, PLACES = 100, 20, 4
TOKEN = re.compile(r"\s*(\d+(?:\.\d+)?|\.\d+|[-+*/()%])")
SAME = str.maketrans({"×": "*", "x": "*", "X": "*", "÷": "/", "−": "-", "–": "-"})


def _tokens(text: str) -> list[str]:
    if len(text) > MAX_CHARS:
        raise ToolError("the sum is too long")
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text.translate(SAME)).rstrip()
    out, pos = [], 0
    while pos < len(text):
        m = TOKEN.match(text, pos)
        if not m:
            raise ToolError("that is not a sum")
        out.append(m.group(1))
        pos = m.end()
    return out


class _Parser:
    def __init__(self, tokens: list[str]):
        self.t, self.i, self.depth = tokens, 0, 0

    def peek(self) -> str | None:
        return self.t[self.i] if self.i < len(self.t) else None

    def next(self) -> str | None:
        tok = self.peek()
        self.i += 1
        return tok

    def sum(self) -> Fraction:
        v = self.product()
        while self.peek() in ("+", "-"):
            v = v + self.product() if self.next() == "+" else v - self.product()
        return v

    def product(self) -> Fraction:
        v = self.signed()
        while self.peek() in ("*", "/"):
            op, w = self.next(), self.signed()
            if op == "/" and w == 0:
                raise ToolError("cannot divide by zero")
            v = v * w if op == "*" else v / w
        return v

    def signed(self) -> Fraction:
        sign = 1
        while self.peek() == "-":
            self.next()
            sign = -sign
        v = self.value()
        while self.peek() == "%":
            self.next()
            v /= 100
        return sign * v

    def value(self) -> Fraction:
        tok = self.next()
        if tok == "(":
            self.depth += 1
            if self.depth > MAX_DEPTH:
                raise ToolError("too many brackets")
            v = self.sum()
            if self.next() != ")":
                raise ToolError("a bracket is missing")
            self.depth -= 1
            return v
        if tok is None or not (tok[0].isdigit() or tok[0] == "."):
            raise ToolError("that is not a sum")
        return Fraction(tok)


def show(v: Fraction) -> str:
    """Whole numbers plainly, others rounded to at most PLACES decimals."""
    v = round(v, PLACES)
    if v.denominator == 1:
        return str(v.numerator)
    n = abs(v) * 10 ** PLACES
    whole, rest = divmod(n.numerator // n.denominator, 10 ** PLACES)
    return f"{'-' if v < 0 else ''}{whole}.{rest:0{PLACES}d}".rstrip("0")


def calculate(text: str) -> str:
    p = _Parser(_tokens(text))
    v = p.sum()
    if p.peek() is not None:
        raise ToolError("that is not a sum")
    return show(v)
