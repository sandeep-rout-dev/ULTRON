"""Text preprocessing applied before tokenization.

Normalization is deliberately minimal so that decode(encode(text)) gives back
text a person would call identical:

* Unicode NFC: "é" typed as one code point or as "e" + combining accent
  becomes the same bytes, so the model sees one spelling of each character.
* Line endings: Windows "\r\n" and old Mac "\r" become "\n", so the model does
  not learn two versions of every line break.

Nothing else is changed: case, whitespace, tabs and punctuation are kept,
because code and formatting depend on them.
"""
import unicodedata


def normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", text)
