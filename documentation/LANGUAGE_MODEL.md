# Phase 4: ULTRON Language Model & Inference Engine

Date: 2026-12-06 · Code: `ultron/core/language_model/`, `ultron/core/inference/` · Tests: `tests/test_language_model.py`, `tests/test_inference.py` (40 tests; full suite 115 passing) · Gate run: `documentation/training_runs/phase4_nano_overfit.json`

## 1. What was built

### UltronLM: decoder-only Transformer (`language_model/model.py`)
```
ids ─► Embedding ─► TransformerBlock × N (RoPE attention + SwiGLU, pre-RMSNorm, residuals) ─► LM head (tied) ─► logits
```
- `forward(ids, targets)` returns logits and the next-token cross-entropy loss. Targets marked `IGNORE_INDEX` (−100) are skipped. Phase 6 instruction tuning will use this to train only on assistant replies.
- Context window enforced. Padding mask supported. Runs under bf16 autocast.
- Every choice is a config switch: `ffn`, `norm`, `positional`, `n_kv_heads`, `tie_embeddings`, `dropout`.

### Size ladder (`language_model/config.py`)
| Preset | Layers | d_model | Heads (KV) | Context | Vocab | Parameters |
|---|---|---|---|---|---|---|
| nano | 4 | 128 | 4 | 256 | 4,096 | 1.38M |
| micro | 6 | 384 | 6 | 512 | 8,192 | 13.8M |
| small | 8 | 512 | 8 | 1,024 | 16,384 | 34.1M |
| base | 12 | 768 | 12 (4) | 1,024 | 32,768 | ~105M |

Parameter counts are computed from the shapes and **tested equal to the real model** for every preset and variant. `base` uses grouped-query attention (4 KV heads) to keep its generation cache small.

### Inference engine (`inference/`)
| Feature | Implementation |
|---|---|
| Autoregressive generation | `generate_tokens`: streams token ids one at a time |
| KV cache | only the new token is processed each step. **Tested to produce identical tokens to full recomputation** |
| Context window | when full, the oldest ¼ of tokens is dropped and the cache rebuilt, so generation continues past the window |
| Temperature | `0` = greedy; `<1` safer and more focused; `>1` more varied |
| Top-k | only the k most likely tokens may be drawn |
| Top-p (nucleus) | only the smallest set of top tokens whose probability reaches p |
| Repetition penalty | already-seen tokens (last 128 by default) made less likely |
| Stop tokens | stops at `<\|eos\|>` / `<\|end_turn\|>` by default |
| Reproducibility | `seed` gives identical output every run |
| Text API | `generate(model, tokenizer, prompt)` → str; `stream_text(...)` yields text pieces without splitting multi-byte characters |

### Checkpoints (`language_model/checkpoint.py`)
- Directory with `config.json`, `model.pt`, `meta.json` and optional `training_state.pt`.
- **Atomic:** written to a temp folder and renamed, so a crash mid-save can't corrupt the previous checkpoint.
- **Integrity:** SHA-256 of the weights is stored and verified on load. Weights load with `weights_only=True`, so no code can execute.
- **Tokenizer lock:** the checkpoint stores the tokenizer fingerprint, and loading with a different tokenizer is refused.
- **Exact resume:** optimizer and RNG state are saved. *Test:* train 3 steps → save → train 2 more, compared with load → train the same 2. The weights are bit-for-bit identical.
- **Verified backups:** `backup_checkpoint()` copies with a timestamp and re-checks the checksum.

### Command-line generation (`scripts/generate.py`)
```
python scripts/generate.py --checkpoint C:/ULTRON_DATA/checkpoints/<run> --prompt "..." [--temperature --top-k --top-p --repetition-penalty --seed --interactive]
```
It finds the matching tokenizer automatically by fingerprint and streams output.

## 2. Gate: nano memorises and reproduces a text ✅
`scripts/overfit_check.py` trains a fresh nano model (random weights) on one 138-token paragraph, then asks it to continue from the first 6 tokens with greedy decoding.

| Step | Loss |
|---|---|
| 1 | 8.38 (random guessing = ln 4096 = 8.32) |
| 25 | 1.54 |
| 50 | 0.065 |
| 100 | 0.0089 |
| 160 | 0.0050 → stop |

- Training time: **3.5 s** on CPU.
- Prompt "ULTRON is" → the full remaining paragraph reproduced **exactly**, token for token.
- After save → reload from disk: reproduced **exactly** again.
- With sampling (T=0.8, top-k 40, top-p 0.95), the output was also the exact paragraph. The model is so confident about a memorised text that sampling still picks the same tokens.

**What this proves:** the full path works together: tokenizer → embedding → blocks → head → loss → backpropagation → optimizer → KV-cache generation → checkpoint → reload.

**What it does not prove:** any intelligence. Prompted mid-paragraph with "Nothing was", the same model output *"Nothing was tested on 6 December15 tests passing."* It jumped to the other "was" it had memorised and garbled the ending. A model trained on one paragraph knows one sequence from one starting point. Real ability comes only from Phase 5 pretraining on large data, and will be measured there.

## 3. Test coverage added (40 tests)
- **Config:** parameter estimates equal real counts (4 presets + 5 variants, built on PyTorch's `meta` device so `base` costs no memory); validation; JSON round-trip.
- **Model:** shapes; initial loss ≈ ln(vocab); ignore-index masking; causality; context-limit error; padding + bf16; untied and sinusoidal variants.
- **Sampling:** top-k keeps exactly k; top-p keeps the smallest nucleus and always the top token; repetition penalty arithmetic; temperature 0 = argmax; draws match probabilities (20,000 samples, within 1.5%); low temperature sharpens.
- **Generation:** cached = uncached (greedy, with penalty, seeded sampling); sliding past the context window (80 tokens in a 32-token window) still cached = uncached; long prompts truncated; seed reproducible and different seeds differ; stop tokens; training mode restored; empty prompt rejected; `generate` = joined `stream_text`; caller's config not mutated.
- **Checkpoints:** exact round-trip; tied weights stay tied after load; wrong tokenizer refused; corruption detected; atomic overwrite; exact resume; verified backup.
