"""Output projection and language-modelling head.

After the last block, each position holds a d_model vector summarising
"what should come next". The head turns it into one score (logit) per
vocabulary token:

    logits = Norm(x) · Eᵀ        (vocab_size scores per position)

softmax(logits) is the model's probability distribution over the next token;
training minimises cross-entropy, i.e. -log P(actual next token).

Weight tying: by default E is the *same* matrix as the input embedding.
Reading a token in and writing it out use one shared representation, which
saves vocab_size × d_model parameters (≈25% of the micro model) and
usually improves small models.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..neural_network.layers import Embedding, Linear, make_norm


class LMHead(nn.Module):
    def __init__(self, d_model: int, vocab_size: int, tied_embedding: Embedding | None = None,
                 norm: str = "rms"):
        super().__init__()
        self.norm = make_norm(norm, d_model)
        if tied_embedding is not None:
            if tied_embedding.weight.shape != (vocab_size, d_model):
                raise ValueError("tied embedding shape does not match (vocab_size, d_model)")
            # Kept in a list so it is not registered twice (the model owns it as its embedding).
            self._tied = [tied_embedding]
            self.proj = None
        else:
            self._tied = []
            self.proj = Linear(d_model, vocab_size)

    @property
    def weight(self) -> torch.Tensor:
        return self._tied[0].weight if self._tied else self.proj.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(self.norm(x), self.weight)
