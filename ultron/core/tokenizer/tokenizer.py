"""ULTRON tokenizer: byte-level BPE encoder/decoder with special tokens.

Token id layout (vocab_size = 256 + merges + specials):
    0..255                      raw bytes
    256..256+M-1                learned merges, in training order
    256+M..vocab_size-1         special tokens

Special tokens and safety
-------------------------
Special tokens such as <|system|> mark structure (who is speaking, where a
tool call starts). If any user text could produce them, a user (or a web
page or file the agent reads) could forge a fake system message. So by
default encode() treats "<|system|>" in the text as ordinary characters.
Only code that builds prompts passes allowed_special to get the real ids.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import regex

from .bpe_trainer import count_chunks, train_bpe
from .normalize import normalize
from .pretokenize import PATTERN, iter_pretokens

FORMAT = "ultron-bpe"
FORMAT_VERSION = 1

DEFAULT_SPECIAL_TOKENS = [
    "<|pad|>",          # padding inside a batch; ignored by the loss
    "<|bos|>",          # beginning of a document
    "<|eos|>",          # end of a document / end of generation
    "<|system|>",       # start of a system message
    "<|user|>",         # start of a user message
    "<|assistant|>",    # start of an assistant message
    "<|tool_call|>",    # assistant is calling a tool (JSON follows)
    "<|tool_result|>",  # output returned by a tool
    "<|memory|>",       # retrieved long-term memory inserted into context
    "<|end_turn|>",     # end of one message in a conversation
]


class UltronTokenizer:
    def __init__(self, merges: list[tuple[int, int]], special_tokens: list[str] | None = None,
                 apply_normalize: bool = True, name: str = "ultron", metadata: dict | None = None):
        self.name = name
        self.apply_normalize = apply_normalize
        self.metadata = metadata or {}
        self.merges = [tuple(m) for m in merges]
        # pair -> (rank, new id). Rank = merge order; lower rank merges first.
        self._ranks = {pair: (i, 256 + i) for i, pair in enumerate(self.merges)}

        # id -> bytes, built by replaying the merges
        self._id_to_bytes: list[bytes] = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            self._id_to_bytes.append(self._id_to_bytes[a] + self._id_to_bytes[b])
        self._bytes_to_id = {b: i for i, b in enumerate(self._id_to_bytes)}

        specials = list(DEFAULT_SPECIAL_TOKENS if special_tokens is None else special_tokens)
        base = 256 + len(self.merges)
        self.special_to_id = {s: base + i for i, s in enumerate(specials)}
        self.id_to_special = {i: s for s, i in self.special_to_id.items()}
        self._special_re = (regex.compile("(" + "|".join(regex.escape(s) for s in specials) + ")")
                            if specials else None)
        self._cache: dict[str, list[int]] = {}

    # ------------------------------------------------------------------ sizes / mappings
    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_to_id)

    def id_to_token(self, idx: int) -> bytes | str:
        """Bytes for a normal token, the special string for a special token."""
        if idx in self.id_to_special:
            return self.id_to_special[idx]
        return self._id_to_bytes[idx]

    def token_to_id(self, token: bytes | str) -> int:
        if isinstance(token, str):
            if token in self.special_to_id:
                return self.special_to_id[token]
            token = token.encode("utf-8")
        return self._bytes_to_id[token]

    def special_id(self, name: str) -> int:
        return self.special_to_id[name]

    # ------------------------------------------------------------------ encoding
    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        ranks = self._ranks
        while len(ids) > 1:
            # find the adjacent pair that was learned earliest
            best_rank, best_i = None, -1
            for i in range(len(ids) - 1):
                r = ranks.get((ids[i], ids[i + 1]))
                if r is not None and (best_rank is None or r[0] < best_rank[0]):
                    best_rank, best_i = r, i
            if best_rank is None:
                break
            pair, new_id = (ids[best_i], ids[best_i + 1]), best_rank[1]
            out, i, n = [], 0, len(ids)
            while i < n:
                if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                    out.append(new_id)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        if len(self._cache) > 500_000:
            self._cache.clear()
        self._cache[chunk] = ids
        return ids

    def _encode_plain(self, text: str) -> list[int]:
        out: list[int] = []
        for chunk in iter_pretokens(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def encode(self, text: str, allowed_special: str | Iterable[str] = "none",
               add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """Text -> token ids.

        allowed_special: "none" (default, special strings are plain text),
        "all", or a set of special token strings to recognise.
        """
        if self.apply_normalize:
            text = normalize(text)
        if allowed_special == "all":
            allowed = set(self.special_to_id)
        elif allowed_special == "none":
            allowed = set()
        else:
            allowed = set(allowed_special)
            unknown = allowed - set(self.special_to_id)
            if unknown:
                raise ValueError(f"unknown special tokens: {sorted(unknown)}")

        ids: list[int] = [self.special_to_id["<|bos|>"]] if add_bos else []
        if allowed and self._special_re is not None:
            for part in self._special_re.split(text):
                if part in allowed:
                    ids.append(self.special_to_id[part])
                elif part:
                    ids.extend(self._encode_plain(part))
        else:
            ids.extend(self._encode_plain(text))
        if add_eos:
            ids.append(self.special_to_id["<|eos|>"])
        return ids

    # ------------------------------------------------------------------ decoding
    def decode_bytes(self, ids: Iterable[int], skip_special: bool = False) -> bytes:
        parts = []
        for i in ids:
            if i in self.id_to_special:
                if not skip_special:
                    parts.append(self.id_to_special[i].encode("utf-8"))
            elif 0 <= i < len(self._id_to_bytes):
                parts.append(self._id_to_bytes[i])
            else:
                raise ValueError(f"token id {i} out of range (vocab size {self.vocab_size})")
        return b"".join(parts)

    def decode(self, ids: Iterable[int], skip_special: bool = False) -> str:
        """Token ids -> text. A sequence cut mid-character (possible while
        streaming generation) shows U+FFFD instead of raising."""
        return self.decode_bytes(ids, skip_special).decode("utf-8", errors="replace")

    def token_strings(self, ids: Iterable[int]) -> list[str]:
        """Readable view of each token, for debugging and reports."""
        out = []
        for i in ids:
            t = self.id_to_token(i)
            out.append(t if isinstance(t, str) else t.decode("utf-8", errors="backslashreplace"))
        return out

    # ------------------------------------------------------------------ training
    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int, special_tokens: list[str] | None = None,
              apply_normalize: bool = True, min_frequency: int = 2, name: str = "ultron",
              metadata: dict | None = None, log=print) -> "UltronTokenizer":
        specials = list(DEFAULT_SPECIAL_TOKENS if special_tokens is None else special_tokens)
        num_merges = vocab_size - 256 - len(specials)
        if num_merges < 0:
            raise ValueError("vocab_size too small for 256 bytes + special tokens")
        counts = count_chunks(texts, apply_normalize)
        log(f"{len(counts):,} unique chunks; learning {num_merges:,} merges")
        merges = train_bpe(counts, num_merges, min_frequency=min_frequency, log=log)
        if len(merges) < num_merges:
            log(f"WARNING: corpus supported only {len(merges):,} merges; vocab is "
                f"{256 + len(merges) + len(specials):,}, not {vocab_size:,}")
        return cls(merges, specials, apply_normalize, name, metadata)

    # ------------------------------------------------------------------ persistence
    def _core(self) -> dict:
        return {"pattern": PATTERN, "normalize": self.apply_normalize,
                "merges": [list(m) for m in self.merges],
                "special_tokens": list(self.special_to_id)}

    @property
    def fingerprint(self) -> str:
        """Hash of everything that affects encoding. Checkpoints record it, so a
        model is never paired with the wrong tokenizer."""
        blob = json.dumps(self._core(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    def save(self, path: str | Path) -> None:
        data = {"format": FORMAT, "version": FORMAT_VERSION, "name": self.name,
                "vocab_size": self.vocab_size, "fingerprint": self.fingerprint,
                "metadata": self.metadata, **self._core()}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "UltronTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != FORMAT:
            raise ValueError(f"{path} is not an ULTRON tokenizer file")
        if data["version"] > FORMAT_VERSION:
            raise ValueError(f"tokenizer format v{data['version']} is newer than this code")
        if data["pattern"] != PATTERN:
            raise ValueError("tokenizer was trained with a different pre-tokenization pattern")
        tok = cls([tuple(m) for m in data["merges"]], data["special_tokens"],
                  data["normalize"], data.get("name", "ultron"), data.get("metadata"))
        if tok.fingerprint != data["fingerprint"]:
            raise ValueError("tokenizer file is corrupted (fingerprint mismatch)")
        return tok
