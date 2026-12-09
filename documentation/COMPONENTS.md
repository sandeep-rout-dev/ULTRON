# Phase 3: Neural Network Components

Date: 2026-12-06 · Code: `ultron/core/neural_network/`, `ultron/core/transformer/` · Tests: `tests/test_neural_network.py`, `tests/test_transformer.py` (38 tests; full suite 75 passing)

Every component is written from tensor operations: matrix products, element-wise maths and indexing. `nn.Module` is used only as a container that tracks parameters. PyTorch's `nn.Transformer`, `nn.MultiheadAttention`, `nn.Linear`, `nn.Embedding` and `nn.LayerNorm` are **not** used. All weights start random; nothing is downloaded.

## How the pieces fit

```
token ids ──► Embedding ──► [ TransformerBlock × N ] ──► LM head ──► logits (one score per vocab token)
                               │
                               ├─ x = x + MultiHeadAttention(RMSNorm(x))   ◄── RoPE rotates q, k
                               └─ x = x + SwiGLU(RMSNorm(x))
```

## The components

### 1. Embedding layer (`neural_network/layers.py: Embedding`)
A learned table of shape `vocab_size × d_model`. Token id *i* → row *i*. This turns arbitrary integer IDs into vectors the network can do maths on. Similar tokens end up with similar vectors through training. *Test:* output equals the table rows, and only rows of tokens actually used receive gradient.

### 2. Positional encoding (`transformer/positional.py`)
Attention treats its input as an unordered set, so order must be added explicitly. Two implementations:
- **Sinusoidal:** adds fixed sine/cosine waves of different frequencies, giving each position a unique signature. *Test:* exact values at position 0, and all positions distinct.
- **RoPE (ULTRON default):** rotates each pair of query/key dimensions by `position × θᵢ`. The query–key score then depends only on the *distance* between tokens. *Tests:* rotation preserves vector length; the score for positions (5, 2) equals the score for (50, 47); applying it at an offset matches slicing a longer sequence.

### 3. Self-attention (`transformer/attention.py: scaled_dot_product_attention`)
For each token: query (what am I looking for), key (what do I contain), value (what do I pass on).
`weights = softmax(q·kᵀ / √d)` and `output = weights · v`. Dividing by √d stops scores growing with vector size, which would saturate softmax.
The **causal mask** sets scores for future tokens to −∞, so a token can only use the past. This is essential for next-token prediction.
*Tests:* matches PyTorch's reference to 1e-5; every row of weights sums to 1 with zero weight on the future; numerical gradient check (`gradcheck`) passes in float64.

### 4. Multi-head attention (`MultiHeadAttention`)
Several attention heads work in parallel on slices of the vector, so different heads can track different relationships (grammar, references, variable names). Their outputs are concatenated and mixed by an output projection.
- **Grouped-query option** (`n_kv_heads < n_heads`): several query heads share one key/value head, shrinking the KV cache for larger models later.
- **Two execution paths:** a readable step-by-step reference, and PyTorch's fused kernel for the same maths. The fused one is the default because it is **2.2× faster** on this laptop (measured: 4,061 vs 1,837 tokens/s). *Test:* both paths give the same output for 1, 2 and 4 KV heads.
- **KV cache** (`KVCache`): during generation, keys and values of earlier tokens are stored, so each new token costs one step instead of reprocessing the whole text. Built now because Phase 4 needs it. *Tests:* token-by-token decoding with the cache gives the same output as a full forward pass (both paths, with and without grouped-query attention), including multi-token chunks after a prefill.
- **Padding safety:** every position may always attend to itself. Without that, a padding position would have no allowed keys, softmax would produce NaN, and the NaN would leak into real tokens through later layers. *Test:* left-padded batches give finite outputs, and real tokens are unaffected by padding.

### 5. Feed-forward network (`neural_network/feedforward.py`)
It processes each position independently after attention has gathered information. Most parameters, and much of what the model "knows", live here.
- **SwiGLU (default):** `down( silu(gate(x)) ⊙ up(x) )`. One branch gates the other. Hidden size ≈ 8/3·d rounded to a multiple of 64 (1,024 for d=384), keeping the parameter count equal to a classic 4·d MLP.
- **MLP:** `down(gelu(up(x)))`, the original Transformer version.
*Tests:* matches the written-out formula; changing one position never affects another.

### 6. Layer normalisation (`layers.py: RMSNorm, LayerNorm`)
It rescales each vector to a standard size, so activations stay stable through many layers.
- **RMSNorm (default):** `x / √(mean(x²)+ε) · gain`. Cheaper, and works as well as LayerNorm.
- **LayerNorm:** subtracts the mean, divides by the standard deviation, then scales and shifts.
Both compute in at least float32 even when the model runs in bf16. *Tests:* LayerNorm matches PyTorch's reference; RMSNorm output has unit RMS and ignores input scale; gradient check passes; bf16 input gives bf16 output.

### 7. Residual connections (`transformer/block.py`)
`x = x + sublayer(norm(x))`: each sub-layer *adds* a correction to a running vector instead of replacing it. Gradients flow straight back through the additions, so deep stacks train. Output projections start with smaller weights (`0.02/√(2·layers)`), so adding more layers doesn't inflate the signal. *Tests:* with output projections zeroed, a block is exactly the identity; residual projections initialise smaller than the others.

### 8. Transformer block (`TransformerBlock`)
Pre-norm attention sub-layer, then pre-norm FFN sub-layer, each with a residual. Configurable: `ffn = swiglu|mlp`, `norm = rms|layer`, dropout, grouped-query attention. *Tests:* every parameter receives gradient; changing the last token never affects earlier outputs; all four ffn/norm combinations run finite under bf16 autocast.

### 9–10. Output projection and language-modelling head (`transformer/lm_head.py: LMHead`)
Final RMSNorm, then projection to one score per vocabulary token (`logits`). softmax(logits) is the next-token probability distribution. Training minimises `−log P(actual next token)`.
**Weight tying** (default): the output projection reuses the input embedding matrix. This saves `vocab × d_model` parameters (3.1M of micro's 13.8M) and usually helps small models. *Test:* the tied head owns only its norm gain, and the untied head owns the full matrix.

## Proof the parts learn together
`test_components_can_memorise_a_sequence` builds a tiny 2-block network from these components and trains it on one sentence. Loss starts at ~5.5 (= ln 256, random guessing among 256 byte values) and must fall below 0.05 within 200 steps. It passes in about a second. That shows forward pass, backward pass, attention masking, RoPE and the tied head all work together.

## Bug found and fixed while testing
The norms and attention first upcast with `.float()`, which silently *downcast* float64 inputs to float32. The gradient checks caught it (gradients off in the 3rd decimal). The fix is an `upcast()` helper that raises precision to at least float32 but never lowers it.

## Measured speed (micro size: 13.8M params, batch 8 × 512 tokens, 16 threads, bf16)
| Configuration | tokens/s |
|---|---|
| ULTRON components, fused attention (default) | ~4,000 |
| Same, without RoPE | ~4,250 |
| Same, step-by-step attention | ~1,840 |
| Phase 1 simplified benchmark model (for reference) | 4,958 |

Revised micro training estimate: **150M tokens ≈ 10–11 hours** (was 8.5 h from the simplified benchmark).
