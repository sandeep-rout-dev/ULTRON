import math

import pytest
import torch

from ultron.core.inference import (GenerationConfig, apply_repetition_penalty, generate, generate_tokens,
                                   sample_next, stream_text, top_k_filter, top_p_filter)
from ultron.core.language_model import ModelConfig, UltronLM
from ultron.core.tokenizer import UltronTokenizer

TINY = ModelConfig(vocab_size=300, d_model=32, n_layers=2, n_heads=4, max_seq_len=32, name="tiny")


@pytest.fixture
def model():
    torch.manual_seed(0)
    return UltronLM(TINY)


# ---------------------------------------------------------------- sampling primitives
def test_top_k_keeps_exactly_k():
    logits = torch.randn(3, 100)
    out = top_k_filter(logits, 5)
    assert (torch.isfinite(out).sum(-1) == 5).all()
    assert torch.equal(out.argmax(-1), logits.argmax(-1))
    assert torch.equal(top_k_filter(logits, 0), logits)


def test_top_p_keeps_smallest_nucleus():
    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]])
    logits = probs.log()
    kept = torch.isfinite(top_p_filter(logits, 0.75))
    assert kept.tolist() == [[True, True, False, False]]       # 0.5 + 0.3 >= 0.75
    kept = torch.isfinite(top_p_filter(logits, 0.81))
    assert kept.tolist() == [[True, True, True, False]]
    kept = torch.isfinite(top_p_filter(logits, 0.01))
    assert kept.tolist() == [[True, False, False, False]]      # top token always kept


def test_repetition_penalty():
    logits = torch.tensor([[2.0, -2.0, 1.0, 0.5]])
    out = apply_repetition_penalty(logits, torch.tensor([[0, 1, 1]]), 2.0)
    assert out.tolist() == [[1.0, -4.0, 1.0, 0.5]]   # positive halved, negative doubled, others untouched
    assert torch.equal(apply_repetition_penalty(logits, torch.tensor([[0]]), 1.0), logits)


def test_temperature_zero_is_greedy():
    logits = torch.randn(4, 50)
    assert torch.equal(sample_next(logits, temperature=0), logits.argmax(-1))


def test_sampling_matches_distribution():
    probs = torch.tensor([0.6, 0.3, 0.1])
    g = torch.Generator().manual_seed(0)
    draws = torch.stack([sample_next(probs.log()[None], 1.0, generator=g) for _ in range(20000)])
    freq = torch.bincount(draws.flatten(), minlength=3).float() / 20000
    assert torch.allclose(freq, probs, atol=0.015)


def test_low_temperature_sharpens():
    logits = torch.tensor([[1.0, 0.0]])
    g = torch.Generator().manual_seed(0)
    hot = sum(int(sample_next(logits, 2.0, generator=g)) for _ in range(4000))
    cold = sum(int(sample_next(logits, 0.25, generator=g)) for _ in range(4000))
    assert cold < hot  # token 1 (the weaker one) is chosen less often when cold


# ---------------------------------------------------------------- generation loop
def _run(model, **kw):
    return list(generate_tokens(model, [1, 2, 3], GenerationConfig(**kw)))


@pytest.mark.parametrize("kw", [dict(temperature=0, repetition_penalty=1.0),
                                dict(temperature=0, repetition_penalty=1.3),
                                dict(temperature=0.9, top_k=20, top_p=0.9, seed=5)])
def test_cache_and_no_cache_generate_identical_tokens(model, kw):
    a = _run(model, max_new_tokens=20, use_cache=True, **kw)
    b = _run(model, max_new_tokens=20, use_cache=False, **kw)
    assert a == b and len(a) == 20


def test_generation_slides_past_context_window(model):
    kw = dict(max_new_tokens=80, temperature=0, repetition_penalty=1.0)   # 3 + 80 > 32 context
    a = _run(model, use_cache=True, **kw)
    b = _run(model, use_cache=False, **kw)
    assert len(a) == 80 and a == b


def test_long_prompt_is_truncated_to_window(model):
    out = list(generate_tokens(model, list(range(1, 100)), GenerationConfig(max_new_tokens=5, temperature=0)))
    assert len(out) == 5


def test_seed_reproducible_and_varies(model):
    a = _run(model, max_new_tokens=15, temperature=1.0, seed=1)
    b = _run(model, max_new_tokens=15, temperature=1.0, seed=1)
    c = _run(model, max_new_tokens=15, temperature=1.0, seed=2)
    assert a == b and a != c


def test_stop_ids(model):
    first = _run(model, max_new_tokens=10, temperature=0)[3]
    out = _run(model, max_new_tokens=10, temperature=0, stop_ids=(first,))
    assert out[-1] == first and len(out) <= 4


def test_training_mode_restored(model):
    model.train()
    _run(model, max_new_tokens=2)
    assert model.training


def test_empty_prompt_rejected(model):
    with pytest.raises(ValueError):
        list(generate_tokens(model, [], GenerationConfig()))


def test_text_generate_and_stream_agree():
    tok = UltronTokenizer.train(["hello world, the model writes text. " * 20], vocab_size=300, log=lambda *_: None)
    torch.manual_seed(0)
    m = UltronLM(TINY.with_(vocab_size=tok.vocab_size))
    cfg = GenerationConfig(max_new_tokens=25, temperature=0, repetition_penalty=1.0)
    text = generate(m, tok, "hello", cfg)
    assert isinstance(text, str)
    assert "".join(stream_text(m, tok, "hello", cfg)) == text
    assert cfg.stop_ids == ()  # caller's config not modified
