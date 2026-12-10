# ULTRON-small v1 plan: a bigger base model

Written 2026-12-11, before any small_v1 data was built or any training started. The user chose option B: a 34M-parameter model on 1B tokens, about 8 days on this laptop.

## Why
ULTRON-micro has 13.8M parameters. Every new skill taught in chat training pushes an older one out: v7 learned the computer tools but lost counting (29 → 18 of 30) and memory (87.1% → 81.8%). The weak parts (facts, unfamiliar wordings, word problems) are limits of model size more than of practice. A model 2.4× bigger has room for more, and reading 1B tokens instead of 450M gives it more language and general knowledge.

## The model
| | micro_v1 | **small_v1** |
|---|---|---|
| Parameters | 13.8M | **33.1M** |
| Width × layers | 384 × 6 | **512 × 9** (8 heads) |
| Context | 512 tokens | 512 tokens (the chat data and tests are built for 512) |
| Tokenizer | ULTRON's own 8,192-token BPE | **the same**, unchanged: all chat practice, frozen tests and tools keep working |
| Start | random weights | **random weights** (nothing from micro or anyone else) |

## The data (1B tokens)
| Source | micro_v1 (450M) | **small_v1 (1B)** | License |
|---|---|---|---|
| FineWeb-Edu (educational web pages) | 135M | **550M** | ODC-BY |
| English Wikipedia | 90M | **300M** | CC BY-SA 3.0 / GFDL |
| Simple English Wikipedia, whole articles (new) | – | **~50M** (all of it: 207,777 articles) | CC BY-SA 4.0 |
| TinyStories (simple stories, written by GPT-4, approved in D2) | 225M | **100M** | CDLA-Sharing-1.0 |

Weighted towards facts (the user asked for facts to be strengthened): about 350M tokens of encyclopedia text instead of 90M, plus Simple English Wikipedia, which states facts in the plain sentences a small model learns best. Less of the simple stories, which micro already writes well. More FineWeb-Edu and Wikipedia shards are downloaded for this (SHA-256 recorded like every download); Simple English Wikipedia comes from the dump already used for the encyclopedia (`scripts/export_simplewiki.py`). Same cleaning, de-duplication and train/validation split as micro_v1.

Encyclopedia text covers everything, including subjects the knowledge tests ask about. That is ordinary world knowledge, as English Wikipedia already was for micro; no test question or answer is ever added to the data.

## Training
About 61,000 steps of 16,384 tokens, peak learning rate 6e-4 with warm-up and cosine decay, bf16 on the CPU, 16 threads. Progress is saved every ~15 minutes so a restart loses little; it runs as its own process, separate from any chat session. Estimated 1,500 tokens/s, about 7.7 days. It starts only after chat v8 and the wake-word retraining have finished.

## Chat training on top ("chat s1"): the weak parts
The user asked that the skills v7 lost also be strengthened. Chat s1 uses the v8 recipe (many more computer wordings, looking up as the only way to answer facts, 3 passes) and, in addition, gives the skills that faded in v7 twice their v5 share of practice: counting, identity, lists and stories (chat test v2: counting 29 → 18, identity 16 → 13, lists mid-chat 26 → 20, stories 8 → 5). The final recipe is fixed after v8 is scored, so v8's result can shape it, and is written down before chat s1's data is built.

## Pass mark (written before training)
1. **Base model:** small_v1's validation loss is lower than micro_v1's on all three held-out sets that micro_v1 was measured on (`C:/ULTRON_DATA/shards/micro_v1_450m/fullval_*`; same tokenizer, so directly comparable). These documents were never trained on by either model.
2. **Chat model:** chat training on small_v1 with the v8 recipe ("chat s1") replaces the chat model in use only if it meets the same five marks as v8 (computer ≥ 60%, agent ≥ 60%, memory ≥ 80% with ≥ 45 of 60 complete runs, reasoning ≥ 70%, chat v2 ≥ 79.3%). Knowledge test v2 is reported.

If small_v1 misses mark 1, the run is reported as it is and micro stays the base.

## Known risks
- About 8 days of full processor use; the laptop must stay plugged in with the lid open. Thermal slow-down would stretch it.
- A bigger model trained on the same data could still fall short at chat; mark 2 is what decides.
