"""Basic trainable layers, written from tensor operations.

Each layer is a small nn.Module that owns nn.Parameter tensors. nn.Module is
used only as a container (it tracks parameters, device moves and saving);
the computation itself is written out here.

Normalisation layers compute in float32 even when the surrounding model runs
in bfloat16: averaging many squared values in bf16 loses too much precision.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def upcast(x: torch.Tensor) -> torch.Tensor:
    """Compute in at least float32: bf16/fp16 go up, float64 stays float64."""
    return x.to(torch.promote_types(x.dtype, torch.float32))


class Linear(nn.Module):
    """y = x · Wᵀ + b

    W has shape (out_features, in_features). Each output feature is a weighted
    sum of all input features; the weights are what training learns.
    Weights start as small random numbers (normal, std 0.02) so every unit
    starts different (identical units would learn identical things) and the
    signal neither explodes nor vanishes through many layers.

    The product uses F.linear, which computes exactly x @ W.T + b in one fused
    kernel and follows autocast (bf16) rules. The test suite checks it against
    the explicit matrix product.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = False, init_std: float = 0.02):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        self.init_std = init_std
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.weight, mean=0.0, std=self.init_std)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, bias={self.bias is not None}"


class Embedding(nn.Module):
    """Token id -> learned vector.

    A table of shape (vocab_size, d_model). Looking up id i returns row i.
    It is equivalent to multiplying a one-hot vector by the table, but
    indexing avoids building the huge one-hot matrix. During training only
    the rows of tokens that appeared in the batch receive gradient.
    """

    def __init__(self, vocab_size: int, d_model: int, init_std: float = 0.02):
        super().__init__()
        self.vocab_size, self.d_model = vocab_size, d_model
        self.weight = nn.Parameter(torch.empty(vocab_size, d_model))
        nn.init.normal_(self.weight, mean=0.0, std=init_std)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.weight[ids]

    def extra_repr(self):
        return f"vocab={self.vocab_size}, d_model={self.d_model}"


class LayerNorm(nn.Module):
    """Normalise each vector to mean 0 and variance 1, then scale and shift.

        y = (x - mean) / sqrt(var + eps) * gain + bias

    Keeps activations in a stable range no matter how deep the network is,
    which makes training far less sensitive to learning rate and init.
    """

    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = upcast(x)
        mean = xf.mean(dim=-1, keepdim=True)
        var = (xf - mean).pow(2).mean(dim=-1, keepdim=True)  # biased variance, as in the paper
        y = (xf - mean) * torch.rsqrt(var + self.eps)
        return (y * upcast(self.weight) + upcast(self.bias)).to(x.dtype)


class RMSNorm(nn.Module):
    """LayerNorm without the mean subtraction and bias:

        y = x / sqrt(mean(x²) + eps) * gain

    Cheaper than LayerNorm and works as well in Transformers. ULTRON's default.
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = upcast(x)
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * upcast(self.weight)).to(x.dtype)


def make_norm(kind: str, d_model: int) -> nn.Module:
    if kind == "rms":
        return RMSNorm(d_model)
    if kind == "layer":
        return LayerNorm(d_model)
    raise ValueError(f"unknown norm {kind!r} (use 'rms' or 'layer')")


def residual_init_std(n_layers: int, base_std: float = 0.02) -> float:
    """Init std for layers that write into the residual stream.

    Each of the 2·n_layers sub-layers adds its output to the same running sum.
    Scaling their initial weights by 1/sqrt(2·n_layers) keeps that sum's
    variance roughly constant regardless of depth (GPT-2 style).
    """
    return base_std / math.sqrt(2 * n_layers)
