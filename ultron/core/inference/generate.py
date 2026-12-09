"""Autoregressive text generation.

Generation is a loop: run the model on the text so far, pick one next
token from its prediction, append it, repeat. Each token depends on every
token before it, which is what "autoregressive" means.

With the KV cache only the new token is processed each step. Without it the
whole context is re-run every step (kept as a reference path; the tests
check both produce identical tokens).

Context window: the model can see at most max_seq_len tokens. When the
window fills, the oldest tokens are dropped (keeping the most recent 3/4)
and the cache is rebuilt, so generation can continue past the window. The
model simply no longer sees the dropped text.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Iterator

import torch

from .sampling import apply_repetition_penalty, sample_next


@dataclass
class GenerationConfig:
    max_new_tokens: int = 128
    temperature: float = 0.8
    top_k: int = 50
    top_p: float = 0.95
    repetition_penalty: float = 1.1
    repetition_window: int = 128      # only the last N tokens count for the penalty (0 = all)
    stop_ids: tuple[int, ...] = field(default_factory=tuple)
    seed: int | None = None
    use_cache: bool = True


@torch.no_grad()
def generate_tokens(model, prompt_ids: list[int], cfg: GenerationConfig) -> Iterator[int]:
    """Yield generated token ids one at a time (streaming)."""
    if not prompt_ids:
        raise ValueError("prompt must contain at least one token (e.g. <|bos|>)")
    was_training = model.training
    model.eval()
    try:
        ctx = model.config.max_seq_len
        keep = max(1, (ctx * 3) // 4)
        dev = model.device
        gen = torch.Generator(device="cpu").manual_seed(cfg.seed) if cfg.seed is not None else None
        history = list(prompt_ids)
        context = history[-ctx:]

        def full_pass():
            caches = model.new_kv_caches(1) if cfg.use_cache else None
            logits, _ = model(torch.tensor([context], device=dev), caches=caches)
            return logits[:, -1], caches

        logits, caches = full_pass()
        for _ in range(cfg.max_new_tokens):
            recent = history[-cfg.repetition_window:] if cfg.repetition_window else history
            scored = apply_repetition_penalty(logits.float(), torch.tensor([recent], device=dev),
                                              cfg.repetition_penalty)
            nxt = int(sample_next(scored.cpu(), cfg.temperature, cfg.top_k, cfg.top_p, gen)[0])
            yield nxt
            if nxt in cfg.stop_ids:
                return
            history.append(nxt)
            context.append(nxt)
            if len(context) > ctx:                      # window full: slide and rebuild
                context = context[-keep:]
                logits, caches = full_pass()
            elif cfg.use_cache:                         # fast path: process only the new token
                step_logits, _ = model(torch.tensor([[nxt]], device=dev), start_pos=len(context) - 1,
                                       caches=caches)
                logits = step_logits[:, -1]
            else:                                       # reference path: re-run everything
                logits, _ = full_pass()
    finally:
        model.train(was_training)


def generate(model, tokenizer, prompt: str, cfg: GenerationConfig | None = None,
             add_bos: bool = True, allowed_special: str = "none") -> str:
    """Prompt text -> generated continuation text (prompt not included).

    Stops at <|eos|> (and <|end_turn|>) unless cfg.stop_ids says otherwise.
    """
    cfg = cfg or GenerationConfig()
    if not cfg.stop_ids:  # copy, so the caller's config is not modified
        cfg = replace(cfg, stop_ids=tuple(tokenizer.special_id(s) for s in ("<|eos|>", "<|end_turn|>")
                                          if s in tokenizer.special_to_id))
    ids = tokenizer.encode(prompt, allowed_special=allowed_special, add_bos=add_bos)
    out = [t for t in generate_tokens(model, ids, cfg) if t not in cfg.stop_ids]
    return tokenizer.decode(out, skip_special=True)


def stream_text(model, tokenizer, prompt: str, cfg: GenerationConfig | None = None,
                add_bos: bool = True) -> Iterator[str]:
    """Yield text pieces as they are generated. A multi-byte character split
    across tokens is held back until it is complete."""
    cfg = cfg or GenerationConfig()
    if not cfg.stop_ids:
        cfg = replace(cfg, stop_ids=(tokenizer.special_id("<|eos|>"),))
    ids = tokenizer.encode(prompt, add_bos=add_bos)
    out, emitted = [], ""
    for t in generate_tokens(model, ids, cfg):
        if t in cfg.stop_ids:
            break
        out.append(t)
        text = tokenizer.decode_bytes(out, skip_special=True).decode("utf-8", errors="ignore")
        if len(text) > len(emitted):
            yield text[len(emitted):]
            emitted = text
