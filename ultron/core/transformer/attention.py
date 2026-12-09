"""Self-attention, multi-head attention and the KV cache.

Self-attention lets every token look at the other tokens and pull in the
information it needs. For each token the layer computes:

    query  q = what am I looking for?
    key    k = what do I contain?
    value  v = what do I pass on if selected?

Score(i, j) = q_i · k_j / sqrt(head_dim)   how relevant token j is to token i
Weights     = softmax over j              turn scores into proportions (sum 1)
Output_i    = Σ_j weight(i, j) · v_j       a relevance-weighted blend of values

Dividing by sqrt(head_dim) keeps scores from growing with vector size, which
would push softmax into near one-hot outputs with vanishing gradients.

Causal mask: a language model predicts the next token, so token i may only
look at tokens 0..i. Scores for future tokens are set to -inf, which softmax
turns into weight 0. Without it the model would "cheat" by reading the answer.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..neural_network.activations import softmax
from ..neural_network.layers import Linear, upcast


def causal_allowed_mask(q_len: int, k_len: int, q_start: int, device=None) -> torch.Tensor:
    """Bool (q_len, k_len): True where query at absolute position q_start+i may
    attend to key at position j (j <= q_start+i)."""
    q_pos = torch.arange(q_start, q_start + q_len, device=device)[:, None]
    k_pos = torch.arange(k_len, device=device)[None, :]
    return k_pos <= q_pos


def build_allowed_mask(q_len: int, k_len: int, q_start: int, attn_mask: torch.Tensor | None,
                       device=None) -> torch.Tensor:
    """Causal mask combined with an optional padding mask (True = may attend).

    Every query is always allowed to see its own position. Otherwise a padding
    position could have *no* allowed keys: softmax over all -inf gives NaN,
    and that NaN would leak into real tokens through later layers.
    """
    allowed = causal_allowed_mask(q_len, k_len, q_start, device)
    if attn_mask is not None:
        q_pos = torch.arange(q_start, q_start + q_len, device=device)[:, None]
        k_pos = torch.arange(k_len, device=device)[None, :]
        allowed = (allowed & attn_mask) | (k_pos == q_pos)
    return allowed


def scaled_dot_product_attention(q, k, v, causal: bool = True, q_start: int = 0,
                                 attn_mask: torch.Tensor | None = None, dropout_p: float = 0.0,
                                 training: bool = False, return_weights: bool = False):
    """Reference attention written out step by step.

    q: (B, H, Tq, D); k, v: (B, H, Tk, D)
    attn_mask: optional bool, True = may attend; broadcastable to (B, H, Tq, Tk).
    """
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = upcast(q @ k.transpose(-2, -1)) * scale            # (B, H, Tq, Tk)
    allowed = None
    if causal:
        allowed = build_allowed_mask(q.shape[-2], k.shape[-2], q_start, attn_mask, q.device)
    elif attn_mask is not None:
        allowed = attn_mask
    if allowed is not None:
        scores = scores.masked_fill(~allowed, float("-inf"))
    weights = softmax(scores, dim=-1)
    if allowed is not None:
        weights = torch.nan_to_num(weights, nan=0.0)  # a row with nothing allowed (padding) -> zeros
    weights = weights.to(v.dtype)
    if dropout_p and training:
        weights = F.dropout(weights, dropout_p, training=True)
    out = weights @ v                                              # (B, H, Tq, D)
    return (out, weights) if return_weights else out


class KVCache:
    """Stores keys/values of tokens already processed during generation.

    Generating token t+1 needs keys and values of all earlier tokens. Without
    a cache they are recomputed for the whole sequence at every step
    (quadratic total work); with it, each step computes only the new token.
    """

    def __init__(self, batch_size: int, max_len: int, n_kv_heads: int, head_dim: int,
                 device=None, dtype=torch.float32):
        shape = (batch_size, n_kv_heads, max_len, head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)
        self.max_len = max_len

    def update(self, k: torch.Tensor, v: torch.Tensor, start_pos: int):
        B, _, T, _ = k.shape
        end = start_pos + T
        if end > self.max_len:
            raise ValueError(f"KV cache full: {end} > {self.max_len}")
        self.k[:B, :, start_pos:end] = k.to(self.k.dtype)
        self.v[:B, :, start_pos:end] = v.to(self.v.dtype)
        return self.k[:B, :, :end], self.v[:B, :, :end]


class MultiHeadAttention(nn.Module):
    """Several attention "heads" run in parallel on smaller slices of the vector.

    One head can track grammar (which noun does this verb belong to), another
    can track a variable name in code, and so on. Their outputs are
    concatenated and mixed by an output projection.

    n_kv_heads < n_heads gives grouped-query attention: several query heads
    share one key/value head. Quality is nearly unchanged, and the KV cache
    shrinks by n_heads / n_kv_heads, which matters as models and contexts grow.
    """

    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int | None = None,
                 dropout: float = 0.0, fused: bool = True, out_init_std: float = 0.02):
        super().__init__()
        n_kv_heads = n_kv_heads or n_heads
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if n_heads % n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.head_dim = d_model // n_heads
        self.q_proj = Linear(d_model, n_heads * self.head_dim)
        self.k_proj = Linear(d_model, n_kv_heads * self.head_dim)
        self.v_proj = Linear(d_model, n_kv_heads * self.head_dim)
        self.o_proj = Linear(n_heads * self.head_dim, d_model, init_std=out_init_std)
        self.dropout = dropout
        # fused=True uses PyTorch's optimised kernel for the same maths; the
        # tests check it matches the step-by-step reference above.
        self.fused = fused

    def forward(self, x: torch.Tensor, rope=None, start_pos: int = 0, cache: KVCache | None = None,
                attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if rope is not None:
            q, k = rope(q, start_pos), rope(k, start_pos)
        if cache is not None:
            k, v = cache.update(k, v, start_pos)
            k, v = k.to(q.dtype), v.to(q.dtype)
        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)

        p = self.dropout if self.training else 0.0
        if self.fused:
            Tk = k.shape[-2]
            if attn_mask is None and start_pos == 0 and Tk == T:
                out = F.scaled_dot_product_attention(q, k, v, dropout_p=p, is_causal=True)
            else:
                allowed = build_allowed_mask(T, Tk, start_pos, attn_mask, x.device)
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed, dropout_p=p)
        else:
            out = scaled_dot_product_attention(q, k, v, causal=True, q_start=start_pos,
                                               attn_mask=attn_mask, dropout_p=p, training=self.training)
        out = out.transpose(1, 2).reshape(B, T, self.n_heads * self.head_dim)
        return F.dropout(self.o_proj(out), p, self.training)
