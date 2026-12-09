"""Positional information.

Attention on its own is order-blind: "dog bites man" and "man bites dog"
contain the same tokens, and attention treats its inputs as a set. Position
must be injected explicitly. Two methods are implemented:

* Sinusoidal (original Transformer, 2017): add a fixed wave pattern to each
  token's vector. Simple, no parameters.
* Rotary / RoPE (ULTRON default): rotate query and key vectors by an angle
  proportional to position. The dot product between a query at position m
  and a key at position n then depends only on (m - n), so the model learns
  *relative* distance ("the word 3 tokens back"), which generalises better.
"""
import math

import torch
import torch.nn as nn

from ..neural_network.layers import upcast


class SinusoidalPositionalEncoding(nn.Module):
    """PE[pos, 2i]   = sin(pos / 10000^(2i/d))
       PE[pos, 2i+1] = cos(pos / 10000^(2i/d))

    Each pair of dimensions is a sine/cosine wave of a different frequency,
    from fast (every few tokens) to very slow, like the hands of a clock.
    Together they give every position a unique, smoothly varying signature.
    """

    def __init__(self, d_model: int, max_len: int, base: float = 10000.0):
        super().__init__()
        if d_model % 2:
            raise ValueError("d_model must be even")
        pos = torch.arange(max_len, dtype=torch.float32)[:, None]
        inv_freq = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(base) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * inv_freq)
        pe[:, 1::2] = torch.cos(pos * inv_freq)
        self.register_buffer("pe", pe, persistent=False)  # fixed, not learned, not saved

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        T = x.shape[-2]
        if start_pos + T > self.pe.shape[0]:
            raise ValueError(f"position {start_pos + T} exceeds max_len {self.pe.shape[0]}")
        return x + self.pe[start_pos:start_pos + T].to(x.dtype)


class RotaryEmbedding(nn.Module):
    """Rotary position embedding, applied to queries and keys inside attention.

    Each vector is split into pairs (x0, x1), (x2, x3), ... and pair i is
    rotated by angle  pos · θ_i,  θ_i = base^(-2i/head_dim):

        [x'₀]   [cos  -sin] [x₀]
        [x'₁] = [sin   cos] [x₁]

    Rotations preserve length, and rotating q by angle a and k by angle b
    makes q·k depend on (a - b) only: relative position.
    """

    def __init__(self, head_dim: int, max_len: int, base: float = 10000.0):
        super().__init__()
        if head_dim % 2:
            raise ValueError("head_dim must be even")
        self.max_len = max_len
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        angles = torch.outer(torch.arange(max_len, dtype=torch.float32), inv_freq)  # (max_len, head_dim/2)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """x: (..., T, head_dim) for positions start_pos .. start_pos+T-1."""
        T = x.shape[-2]
        if start_pos + T > self.max_len:
            raise ValueError(f"position {start_pos + T} exceeds max_len {self.max_len}")
        cos = self.cos[start_pos:start_pos + T]
        sin = self.sin[start_pos:start_pos + T]
        xf = upcast(x)
        x0, x1 = xf[..., 0::2], xf[..., 1::2]
        r0 = x0 * cos - x1 * sin
        r1 = x0 * sin + x1 * cos
        return torch.stack((r0, r1), dim=-1).flatten(-2).to(x.dtype)
