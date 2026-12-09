"""Choosing the next token from the model's scores (logits).

The model outputs one score per vocabulary token. How we turn scores into a
choice shapes the text as much as the model does:

* Greedy (temperature 0): always take the top token. Deterministic, but
  small models fall into loops ("the the the").
* Temperature T: divide scores by T before softmax. T < 1 sharpens the
  distribution (safer, more repetitive), T > 1 flattens it (more varied,
  more mistakes).
* Top-k: only the k highest-scoring tokens may be chosen.
* Top-p (nucleus): only the smallest set of top tokens whose probabilities
  add up to p. Adapts to confidence: one candidate when the model is sure,
  many when it is not.
* Repetition penalty: make tokens that already appeared less likely
  (scores > 0 divided by the penalty, scores < 0 multiplied by it).

Pipeline order: repetition penalty -> temperature -> top-k -> top-p -> draw.
"""
from __future__ import annotations

import torch

from ..neural_network.activations import softmax


def apply_repetition_penalty(logits: torch.Tensor, previous: torch.Tensor, penalty: float) -> torch.Tensor:
    """logits (B, V); previous (B, N) token ids already present."""
    if penalty == 1.0 or previous.numel() == 0:
        return logits
    logits = logits.clone()
    scores = logits.gather(1, previous)
    scores = torch.where(scores > 0, scores / penalty, scores * penalty)
    logits.scatter_(1, previous, scores)
    return logits


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0 or k >= logits.shape[-1]:
        return logits
    kth = torch.topk(logits, k, dim=-1).values[..., -1:]
    return logits.masked_fill(logits < kth, float("-inf"))


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    if p >= 1.0:
        return logits
    sorted_logits, order = torch.sort(logits, dim=-1, descending=True)
    probs = softmax(sorted_logits.float(), dim=-1)
    cum = probs.cumsum(dim=-1)
    # remove a token if the tokens ranked above it already reach p; the top token is always kept
    remove = (cum - probs) >= p
    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
    return torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)


def sample_next(logits: torch.Tensor, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0,
                generator: torch.Generator | None = None) -> torch.Tensor:
    """logits (B, V) -> next ids (B,)."""
    if temperature <= 0:
        return logits.argmax(dim=-1)
    logits = logits.float() / temperature
    logits = top_k_filter(logits, top_k)
    logits = top_p_filter(logits, top_p)
    probs = softmax(logits, dim=-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)
