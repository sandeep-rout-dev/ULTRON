import math

import pytest
import torch
import torch.nn.functional as F

from ultron.core.neural_network import (MLP, Embedding, LayerNorm, Linear, RMSNorm, SwiGLU, gelu,
                                        residual_init_std, silu, softmax, swiglu_hidden_size)

torch.manual_seed(0)


def test_linear_matches_explicit_matmul():
    lin = Linear(16, 8, bias=True)
    with torch.no_grad():
        lin.bias.normal_()
    x = torch.randn(4, 5, 16)
    assert torch.allclose(lin(x), x @ lin.weight.T + lin.bias, atol=1e-6)
    assert lin(x).shape == (4, 5, 8)


def test_linear_init_scale():
    lin = Linear(512, 512, init_std=0.02)
    assert abs(lin.weight.std().item() - 0.02) < 0.001
    assert abs(lin.weight.mean().item()) < 0.001


def test_embedding_is_row_lookup_and_grad_only_used_rows():
    emb = Embedding(10, 4)
    ids = torch.tensor([[1, 3, 3]])
    out = emb(ids)
    assert torch.equal(out[0, 0], emb.weight[1]) and torch.equal(out[0, 2], emb.weight[3])
    out.sum().backward()
    g = emb.weight.grad
    assert torch.allclose(g[3], torch.full((4,), 2.0))  # used twice
    assert torch.allclose(g[1], torch.ones(4))
    assert g[[0, 2, 4, 5, 6, 7, 8, 9]].abs().sum() == 0


def test_layernorm_matches_torch():
    ln = LayerNorm(32)
    with torch.no_grad():
        ln.weight.normal_()
        ln.bias.normal_()
    x = torch.randn(3, 7, 32) * 5 + 2
    ref = F.layer_norm(x, (32,), ln.weight, ln.bias, ln.eps)
    assert torch.allclose(ln(x), ref, atol=1e-5)


def test_rmsnorm_formula_and_scale_invariance():
    rn = RMSNorm(32)
    x = torch.randn(3, 7, 32)
    y = rn(x)
    assert torch.allclose(y.pow(2).mean(-1), torch.ones(3, 7), atol=1e-4)  # unit RMS
    assert torch.allclose(rn(x * 100), y, atol=1e-5)                       # scale doesn't matter


def test_norms_keep_dtype_under_bf16():
    x = torch.randn(2, 3, 16, dtype=torch.bfloat16)
    assert RMSNorm(16)(x).dtype == torch.bfloat16
    assert LayerNorm(16)(x).dtype == torch.bfloat16


def test_activations_match_torch():
    x = torch.linspace(-6, 6, 101)
    assert torch.allclose(gelu(x), F.gelu(x), atol=1e-6)
    assert torch.allclose(silu(x), F.silu(x), atol=1e-6)
    s = torch.randn(4, 9) * 30  # large values: stability check
    assert torch.allclose(softmax(s), F.softmax(s, -1), atol=1e-6)
    assert torch.allclose(softmax(s).sum(-1), torch.ones(4))


def test_swiglu_hidden_size():
    assert swiglu_hidden_size(384) == 1024
    assert swiglu_hidden_size(768) == 2048
    assert swiglu_hidden_size(128) % 64 == 0


@pytest.mark.parametrize("cls", [MLP, SwiGLU])
def test_ffn_shape_and_position_independence(cls):
    ffn = cls(32)
    x = torch.randn(2, 6, 32)
    y = ffn(x)
    assert y.shape == x.shape
    # position-wise: changing token 3 must not affect any other position
    x2 = x.clone()
    x2[:, 3] += 1
    y2 = ffn(x2)
    mask = torch.ones(6, dtype=torch.bool)
    mask[3] = False
    assert torch.allclose(y[:, mask], y2[:, mask])


def test_swiglu_matches_formula():
    f = SwiGLU(16)
    x = torch.randn(3, 16)
    ref = (F.silu(x @ f.gate.weight.T) * (x @ f.up.weight.T)) @ f.down.weight.T
    assert torch.allclose(f(x), ref, atol=1e-6)


def test_residual_init_std():
    assert math.isclose(residual_init_std(6), 0.02 / math.sqrt(12))


def test_gradcheck_norms():
    x = torch.randn(2, 3, 8, dtype=torch.float64, requires_grad=True)
    for layer in (RMSNorm(8).double(), LayerNorm(8).double()):
        assert torch.autograd.gradcheck(layer, (x,))
