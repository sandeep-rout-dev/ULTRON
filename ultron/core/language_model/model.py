"""UltronLM: ULTRON's decoder-only Transformer language model.

    ids ─► Embedding ─► (+ sinusoidal positions, if chosen)
        ─► TransformerBlock × n_layers   (RoPE inside attention, if chosen)
        ─► LMHead ─► logits over the vocabulary for every position

Training objective (next-token prediction): at every position t the model
outputs a probability for each possible next token, and the loss is the
average of -log P(token[t+1]). Minimising it is the *only* thing pretraining
optimises; everything the model learns about language comes from that.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..neural_network.layers import Embedding
from ..transformer.attention import KVCache
from ..transformer.block import TransformerBlock
from ..transformer.lm_head import LMHead
from ..transformer.positional import RotaryEmbedding, SinusoidalPositionalEncoding
from .config import ModelConfig

IGNORE_INDEX = -100  # target value excluded from the loss (padding, prompt tokens in SFT)


class UltronLM(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = c = config
        self.embedding = Embedding(c.vocab_size, c.d_model)
        if c.positional == "rope":
            self.rope = RotaryEmbedding(c.head_dim, c.max_seq_len, c.rope_base)
            self.abs_pos = None
        else:
            self.rope = None
            self.abs_pos = SinusoidalPositionalEncoding(c.d_model, c.max_seq_len)
        self.blocks = nn.ModuleList(
            TransformerBlock(c.d_model, c.n_heads, c.n_layers, c.n_kv_heads, c.ffn, c.norm,
                             c.dropout, c.fused_attention)
            for _ in range(c.n_layers))
        self.head = LMHead(c.d_model, c.vocab_size, self.embedding if c.tie_embeddings else None, c.norm)

    # ------------------------------------------------------------------ info
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def device(self) -> torch.device:
        return self.embedding.weight.device

    # ------------------------------------------------------------------ forward
    def forward(self, ids: torch.Tensor, targets: torch.Tensor | None = None, start_pos: int = 0,
                caches: list[KVCache] | None = None, attn_mask: torch.Tensor | None = None):
        """ids: (B, T) token ids.
        targets: (B, T) next-token ids (IGNORE_INDEX to skip) -> also returns the mean loss.
        start_pos / caches: incremental decoding (see inference.generate).
        attn_mask: optional (B, Tk) bool, True for real tokens, False for padding.

        Returns (logits (B, T, vocab), loss or None).
        """
        B, T = ids.shape
        if start_pos + T > self.config.max_seq_len:
            raise ValueError(f"sequence end {start_pos + T} exceeds context window {self.config.max_seq_len}")
        x = self.embedding(ids)
        if self.abs_pos is not None:
            x = self.abs_pos(x, start_pos)
        mask = attn_mask[:, None, None, :] if attn_mask is not None else None
        for i, block in enumerate(self.blocks):
            x = block(x, self.rope, start_pos, caches[i] if caches is not None else None, mask)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1),
                                   ignore_index=IGNORE_INDEX)
        return logits, loss

    # ------------------------------------------------------------------ helpers
    def new_kv_caches(self, batch_size: int, max_len: int | None = None, dtype=None) -> list[KVCache]:
        c = self.config
        return [KVCache(batch_size, max_len or c.max_seq_len, c.n_kv_heads or c.n_heads, c.head_dim,
                        self.device, dtype or self.embedding.weight.dtype)
                for _ in range(c.n_layers)]

    @staticmethod
    def random_init_loss(vocab_size: int) -> float:
        """Loss of a model guessing uniformly: ln(vocab_size). A fresh model should start near it."""
        return math.log(vocab_size)
