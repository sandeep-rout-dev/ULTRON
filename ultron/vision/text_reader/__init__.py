"""ULTRON's own text reader, trained from random weights (Phase 11, part 4)."""

# every character it can write down; a piece of practice text with anything else is left out
CHARS = "".join(chr(c) for c in range(32, 127)) + "₹€£°–—‘’“”•…©×é"
