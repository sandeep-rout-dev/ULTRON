"""The Transformer block: the unit that is stacked N times.

    x = x + Attention(Norm(x))     tokens exchange information
    x = x + FFN(Norm(x))           each token processes what it gathered

Residual connections ("x + ..."): each sub-layer adds a correction to a
running vector (the residual stream) instead of replacing it. Gradients
flow straight back through the additions, so deep stacks still train, and a
freshly initialised block starts close to the identity function.

Pre-norm (normalise *before* each sub-layer, not after) keeps the residual
stream itself un-normalised, which is markedly more stable to train at
small scale and with simple learning-rate schedules.
"""
import torch
import torch.nn as nn

from ..neural_network.feedforward import make_ffn
from ..neural_network.layers import make_norm, residual_init_std
from .attention import KVCache, MultiHeadAttention


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_layers: int, n_kv_heads: int | None = None,
                 ffn: str = "swiglu", norm: str = "rms", dropout: float = 0.0, fused_attention: bool = True):
        super().__init__()
        out_std = residual_init_std(n_layers)
        self.attn_norm = make_norm(norm, d_model)
        self.attn = MultiHeadAttention(d_model, n_heads, n_kv_heads, dropout, fused_attention, out_std)
        self.ffn_norm = make_norm(norm, d_model)
        self.ffn = make_ffn(ffn, d_model, dropout, out_std)

    def forward(self, x: torch.Tensor, rope=None, start_pos: int = 0, cache: KVCache | None = None,
                attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), rope, start_pos, cache, attn_mask)
        x = x + self.ffn(self.ffn_norm(x))
        return x
