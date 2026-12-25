"""Model configuration and the size ladder.

One config object describes the whole architecture. Scaling ULTRON up means
picking a bigger preset (or editing numbers); the code does not change.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from ..neural_network.feedforward import swiglu_hidden_size


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 8192
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int | None = None     # None = same as n_heads (standard multi-head attention)
    max_seq_len: int = 512            # context window, in tokens
    ffn: str = "swiglu"               # "swiglu" | "mlp"
    norm: str = "rms"                 # "rms" | "layer"
    positional: str = "rope"          # "rope" | "sinusoidal"
    rope_base: float = 10000.0
    dropout: float = 0.0
    tie_embeddings: bool = True
    fused_attention: bool = True
    name: str = "custom"

    def __post_init__(self):
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("head dimension must be even (RoPE rotates pairs)")
        if self.n_heads % (self.n_kv_heads or self.n_heads):
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.ffn not in ("swiglu", "mlp") or self.norm not in ("rms", "layer") \
                or self.positional not in ("rope", "sinusoidal"):
            raise ValueError("unknown ffn / norm / positional option")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def estimated_params(self) -> int:
        """Parameter count computed from the shapes (tested against the real model)."""
        d, kv = self.d_model, (self.n_kv_heads or self.n_heads) * self.head_dim
        attn = d * d * 2 + d * kv * 2                       # q, o + k, v
        if self.ffn == "swiglu":
            ffn = 3 * d * swiglu_hidden_size(d)
        else:
            ffn = 2 * d * 4 * d
        norm = d if self.norm == "rms" else 2 * d
        per_layer = attn + ffn + 2 * norm
        emb = self.vocab_size * d
        head = norm + (0 if self.tie_embeddings else self.vocab_size * d)
        return emb + self.n_layers * per_layer + head

    def with_(self, **changes) -> "ModelConfig":
        return replace(self, **changes)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**d)

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "ModelConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))


PRESETS: dict[str, ModelConfig] = {
    # pipeline debugging, tests, overfit checks: trains in minutes
    "nano": ModelConfig(vocab_size=4096, d_model=128, n_layers=4, n_heads=4, max_seq_len=256, name="nano"),
    # first real model: overnight on this laptop
    "micro": ModelConfig(vocab_size=8192, d_model=384, n_layers=6, n_heads=6, max_seq_len=512, name="micro"),
    # upper limit for local training: ~days
    "small": ModelConfig(vocab_size=16384, d_model=512, n_layers=8, n_heads=8, max_seq_len=1024, name="small"),
    # needs rented GPU time
    "base": ModelConfig(vocab_size=32768, d_model=768, n_layers=12, n_heads=12, n_kv_heads=4,
                        max_seq_len=1024, name="base"),
    # ULTRON-medium v1 (documentation/MEDIUM_V1_PLAN.md): 695M, trained on a rented H100
    "medium": ModelConfig(vocab_size=8192, d_model=1536, n_layers=28, n_heads=24, n_kv_heads=4,
                          max_seq_len=1024, name="medium"),
}


def get_config(name: str, **overrides) -> ModelConfig:
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {list(PRESETS)}")
    return PRESETS[name].with_(**overrides) if overrides else PRESETS[name]
