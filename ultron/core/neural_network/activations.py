"""Activation functions: the non-linear step that lets stacked layers learn
more than a single linear map could (any stack of purely linear layers
collapses into one linear layer)."""
import math

import torch


def gelu(x: torch.Tensor) -> torch.Tensor:
    """Gaussian Error Linear Unit: x · Φ(x), where Φ is the standard normal CDF.
    Smoothly lets positive values through and damps negative ones."""
    return 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))


def silu(x: torch.Tensor) -> torch.Tensor:
    """Sigmoid Linear Unit (a.k.a. swish): x · sigmoid(x). Used inside SwiGLU."""
    return x * torch.sigmoid(x)


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """exp(x_i) / Σ exp(x_j), turning scores into probabilities that sum to 1.

    The max is subtracted first. That does not change the result (it cancels in
    the fraction) but stops exp() from overflowing for large scores.
    """
    x = x - x.amax(dim=dim, keepdim=True)
    e = x.exp()
    return e / e.sum(dim=dim, keepdim=True)
