import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from ultron.core.neural_network import Embedding
from ultron.core.transformer import (KVCache, LMHead, MultiHeadAttention, RotaryEmbedding,
                                     SinusoidalPositionalEncoding, TransformerBlock,
                                     scaled_dot_product_attention)

D, H, T = 32, 4, 10


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


# ---------------------------------------------------------------- positional encodings
def test_sinusoidal_values_and_uniqueness():
    pe = SinusoidalPositionalEncoding(D, 64)
    p = pe.pe
    assert torch.allclose(p[0, 0::2], torch.zeros(D // 2)) and torch.allclose(p[0, 1::2], torch.ones(D // 2))
    assert torch.cdist(p, p).fill_diagonal_(1).min() > 0.1   # every position distinct
    x = torch.zeros(1, 5, D)
    assert torch.allclose(pe(x, start_pos=3), p[3:8])


def test_rope_preserves_length():
    rope = RotaryEmbedding(8, 64)
    x = torch.randn(2, H, T, 8)
    assert torch.allclose(rope(x).norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_rope_score_depends_only_on_relative_position():
    rope = RotaryEmbedding(8, 128)
    q, k = torch.randn(8), torch.randn(8)

    def score(m, n):
        qm = rope(q.view(1, 1, 8).expand(1, m + 1, 8).contiguous())[0, m]
        kn = rope(k.view(1, 1, 8).expand(1, n + 1, 8).contiguous())[0, n]
        return (qm * kn).sum()

    assert torch.allclose(score(5, 2), score(50, 47), atol=1e-4)    # both offset 3
    assert torch.allclose(score(9, 9), score(100, 100), atol=1e-4)  # both offset 0
    assert not torch.allclose(score(5, 2), score(5, 4), atol=1e-3)


def test_rope_start_pos_matches_slice():
    rope = RotaryEmbedding(8, 64)
    x = torch.randn(1, H, 12, 8)
    assert torch.allclose(rope(x)[:, :, 7:], rope(x[:, :, 7:], start_pos=7), atol=1e-6)


# ---------------------------------------------------------------- attention maths
def test_reference_attention_matches_torch():
    q, k, v = (torch.randn(2, H, T, 8) for _ in range(3))
    ours = scaled_dot_product_attention(q, k, v, causal=True)
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    assert torch.allclose(ours, ref, atol=1e-5)


def test_attention_weights_are_causal_probabilities():
    q, k, v = (torch.randn(1, 1, T, 8) for _ in range(3))
    _, w = scaled_dot_product_attention(q, k, v, return_weights=True)
    assert torch.allclose(w.sum(-1), torch.ones(1, 1, T), atol=1e-6)
    assert torch.triu(w[0, 0], diagonal=1).abs().max() == 0   # no weight on the future
    assert torch.allclose(w[0, 0, 0, 0], torch.tensor(1.0))  # first token can only see itself


def test_gradcheck_reference_attention():
    q, k, v = (torch.randn(1, 2, 4, 4, dtype=torch.float64, requires_grad=True) for _ in range(3))
    assert torch.autograd.gradcheck(lambda a, b, c: scaled_dot_product_attention(a, b, c), (q, k, v))


@pytest.mark.parametrize("n_kv", [4, 2, 1])
def test_mha_fused_equals_reference(n_kv):
    mha = MultiHeadAttention(D, H, n_kv_heads=n_kv)
    rope = RotaryEmbedding(D // H, 64)
    x = torch.randn(2, T, D)
    mha.fused = True
    a = mha(x, rope)
    mha.fused = False
    b = mha(x, rope)
    assert torch.allclose(a, b, atol=1e-5)


@pytest.mark.parametrize("fused", [True, False])
def test_mha_no_future_leakage(fused):
    mha = MultiHeadAttention(D, H, fused=fused)
    x = torch.randn(1, T, D)
    x2 = x.clone()
    x2[:, 6:] = torch.randn(1, T - 6, D)  # change the future
    y, y2 = mha(x), mha(x2)
    assert torch.allclose(y[:, :6], y2[:, :6], atol=1e-6)
    assert not torch.allclose(y[:, 6:], y2[:, 6:])


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("n_kv", [4, 2])
def test_kv_cache_matches_full_forward(fused, n_kv):
    mha = MultiHeadAttention(D, H, n_kv_heads=n_kv, fused=fused).eval()
    rope = RotaryEmbedding(D // H, 64)
    x = torch.randn(2, T, D)
    full = mha(x, rope)
    cache = KVCache(2, 64, n_kv, D // H)
    prompt = mha(x[:, :4], rope, start_pos=0, cache=cache)            # prefill 4 tokens
    steps = [mha(x[:, t:t + 1], rope, start_pos=t, cache=cache) for t in range(4, T)]  # 1 at a time
    inc = torch.cat([prompt] + steps, dim=1)
    assert torch.allclose(full, inc, atol=1e-5)


def test_kv_cache_multi_token_chunk_after_prefill():
    mha = MultiHeadAttention(D, H).eval()
    rope = RotaryEmbedding(D // H, 64)
    x = torch.randn(1, T, D)
    full = mha(x, rope)
    cache = KVCache(1, 64, H, D // H)
    a = mha(x[:, :3], rope, 0, cache)
    b = mha(x[:, 3:], rope, 3, cache)  # several tokens at once with an offset
    assert torch.allclose(full, torch.cat([a, b], 1), atol=1e-5)


@pytest.mark.parametrize("fused", [True, False])
def test_left_padding_gives_no_nan_and_same_result(fused):
    mha = MultiHeadAttention(D, H, fused=fused).eval()
    rope = RotaryEmbedding(D // H, 64)
    real = torch.randn(1, 6, D)
    padded = torch.cat([torch.randn(1, 4, D), real], dim=1)  # 4 junk padding tokens in front
    key_ok = torch.tensor([False] * 4 + [True] * 6).view(1, 1, 1, 10)
    y = mha(padded, rope, attn_mask=key_ok)
    assert torch.isfinite(y).all()
    # Real tokens must ignore padding entirely. Positions are shifted by 4, so compare
    # against the same real tokens placed at positions 4..9 without any padding to see.
    alone = mha(torch.cat([torch.zeros(1, 4, D), real], 1), rope, attn_mask=key_ok)
    assert torch.allclose(y[:, 4:], alone[:, 4:], atol=1e-5)


# ---------------------------------------------------------------- block and head
def test_block_shape_grad_flow_and_causality():
    blk = TransformerBlock(D, H, n_layers=2)
    rope = RotaryEmbedding(D // H, 64)
    x = torch.randn(2, T, D, requires_grad=True)
    y = blk(x, rope)
    assert y.shape == x.shape
    y.sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in blk.parameters())
    x2 = x.detach().clone()
    x2[:, -1] += 1
    assert torch.allclose(blk(x.detach(), rope)[:, :-1], blk(x2, rope)[:, :-1], atol=1e-6)


def test_block_is_identity_when_output_projections_are_zero():
    blk = TransformerBlock(D, H, n_layers=2)
    with torch.no_grad():
        blk.attn.o_proj.weight.zero_()
        blk.ffn.down.weight.zero_()
    x = torch.randn(1, T, D)
    assert torch.allclose(blk(x), x)


def test_block_variants_and_bf16():
    for ffn in ("swiglu", "mlp"):
        for norm in ("rms", "layer"):
            blk = TransformerBlock(D, H, n_layers=1, ffn=ffn, norm=norm)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                y = blk(torch.randn(1, T, D), RotaryEmbedding(D // H, 64))
            assert torch.isfinite(y.float()).all()


def test_residual_projections_get_smaller_init():
    blk = TransformerBlock(256, 4, n_layers=12)
    assert blk.attn.o_proj.weight.std() < blk.attn.q_proj.weight.std() * 0.4


def test_lm_head_tied_and_untied():
    emb = Embedding(50, D)
    tied = LMHead(D, 50, tied_embedding=emb)
    x = torch.randn(2, T, D)
    assert tied(x).shape == (2, T, 50)
    assert tied.weight is emb.weight
    assert sum(p.numel() for p in tied.parameters()) == D  # only the norm gain
    untied = LMHead(D, 50)
    assert sum(p.numel() for p in untied.parameters()) == D + 50 * D


# ---------------------------------------------------------------- can the parts learn?
class _TinyStack(nn.Module):
    def __init__(self, vocab=256, d=64, heads=4, layers=2, ctx=64):
        super().__init__()
        self.emb = Embedding(vocab, d)
        self.rope = RotaryEmbedding(d // heads, ctx)
        self.blocks = nn.ModuleList(TransformerBlock(d, heads, layers) for _ in range(layers))
        self.head = LMHead(d, vocab, tied_embedding=self.emb)

    def forward(self, ids):
        x = self.emb(ids)
        for b in self.blocks:
            x = b(x, self.rope)
        return self.head(x)


def test_components_can_memorise_a_sequence():
    text = b"ULTRON learns: the cat sat on the mat, the dog sat on the log."
    ids = torch.tensor(list(text)).unsqueeze(0)
    model = _TinyStack()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = None
    for step in range(200):
        logits = model(ids[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, 256), ids[:, 1:].reshape(-1))
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert first > 5.0          # starts near ln(256) = 5.5: random guessing
    assert loss.item() < 0.05   # ends having memorised the sequence
