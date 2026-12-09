"""Position-wise feed-forward networks.

Attention moves information *between* positions; the feed-forward network
then processes each position on its own. It widens the vector, applies a
non-linearity, and projects back. Most of a Transformer's parameters (and
much of what it "knows") live here.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .activations import gelu, silu
from .layers import Linear


def swiglu_hidden_size(d_model: int, multiple_of: int = 64) -> int:
    """≈ 8/3·d_model rounded up to a multiple of 64.

    SwiGLU has three weight matrices instead of two; using 8/3·d instead of
    4·d keeps the parameter count equal to a classic 4·d MLP. Rounding to 64
    keeps matrix shapes fast on CPU/GPU kernels.
    """
    h = int(8 * d_model / 3)
    return multiple_of * ((h + multiple_of - 1) // multiple_of)


class MLP(nn.Module):
    """Classic Transformer FFN: down(gelu(up(x)))."""

    def __init__(self, d_model: int, hidden: int | None = None, dropout: float = 0.0,
                 out_init_std: float = 0.02):
        super().__init__()
        hidden = hidden or 4 * d_model
        self.up = Linear(d_model, hidden)
        self.down = Linear(hidden, d_model, init_std=out_init_std)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.dropout(self.down(gelu(self.up(x))), self.dropout, self.training)


class SwiGLU(nn.Module):
    """Gated FFN: down( silu(gate(x)) * up(x) ).

    One branch (gate) decides, per hidden unit, how much of the other branch
    (up) passes through. This gating gives better quality per parameter than
    the classic MLP and is ULTRON's default.
    """

    def __init__(self, d_model: int, hidden: int | None = None, dropout: float = 0.0,
                 out_init_std: float = 0.02):
        super().__init__()
        hidden = hidden or swiglu_hidden_size(d_model)
        self.gate = Linear(d_model, hidden)
        self.up = Linear(d_model, hidden)
        self.down = Linear(hidden, d_model, init_std=out_init_std)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.dropout(self.down(silu(self.gate(x)) * self.up(x)), self.dropout, self.training)


def make_ffn(kind: str, d_model: int, dropout: float = 0.0, out_init_std: float = 0.02) -> nn.Module:
    if kind == "swiglu":
        return SwiGLU(d_model, dropout=dropout, out_init_std=out_init_std)
    if kind == "mlp":
        return MLP(d_model, dropout=dropout, out_init_std=out_init_std)
    raise ValueError(f"unknown ffn {kind!r} (use 'swiglu' or 'mlp')")
