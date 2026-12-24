# ULTRON-small v1 plan: a bigger base model

**Replaced on 2026-12-24** by `MEDIUM_V1_PLAN.md` (492M parameters on a rented GPU), at the user's choice. ULTRON-small was never trained past step 55.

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
| FineWeb-Edu (educational web pages) | 135M | **540M** | ODC-BY |
| English Wikipedia | 90M | **300M** | CC BY-SA 3.0 / GFDL |
| Simple English Wikipedia, whole articles (new) | – | **~62M** (all of it: about 207,800 articles) | CC BY-SA 4.0 |
| TinyStories (simple stories, written by GPT-4, approved in D2) | 225M | **100M** | CDLA-Sharing-1.0 |

Weighted towards facts (the user asked for facts to be strengthened): about 360M tokens of encyclopedia text instead of 90M, including Simple English Wikipedia, which states facts in the plain sentences a small model learns best. Less of the simple stories, which micro already writes well. More FineWeb-Edu and Wikipedia shards are downloaded for this (SHA-256 recorded like every download); Simple English Wikipedia comes from the dump already used for the encyclopedia (`scripts/export_simplewiki.py`). Same cleaning, de-duplication and train/validation split as micro_v1.

Encyclopedia text covers everything, including subjects the knowledge tests ask about. That is ordinary world knowledge, as English Wikipedia already was for micro; no test question or answer is ever added to the data.

**The data is to be built again before training starts** (2026-12-15; `TRAIN.bat` does it by itself the first time, about an hour). An independent check of the first build found it sound where it matters most: none of micro_v1's held-out documents is in it, and its sources have the planned shares. It also found things worth fixing while only 55 steps had been trained:
- The Wikipedia extractor dropped numbers inside templates ("a depth of less than.") and turned 10⁹ into 109. Fixed in `ultron/knowledge/wikitext.py`.
- Simple English Wikipedia was cut off by its token budget: 36,487 of 207,777 articles never got in. The budget is now larger than the source.
- Random windows would have read 63% of the 1B tokens and missed 37%. The trainer now reads every block once, in a shuffled order (`data_order: once`).
- Held-out documents beyond the size limit of a validation file went into the training data. They are now dropped.

## Training
About 61,000 steps of 16,384 tokens, peak learning rate 6e-4 with warm-up and cosine decay, bf16 on the CPU, 16 threads. Progress is saved every 50 steps, about 8 minutes. It needs about 160 to 190 hours of the laptop being on.

**Run log**
- 2026-12-11 05:41: started. Windows Update restarted the laptop at 05:59, at step 100, before the first save (this plan had said "every ~15 minutes", but the configured 250 steps were about 38). Nothing was lost but time: it was not noticed until 15 December.
- 2026-12-15 23:16: started again from step 0, saving every 50 steps. The trainer now recovers the newest intact checkpoint whatever moment of a save is cut short, and only one copy can train at a time (`recover_checkpoint`, `hold_run`).
- 2026-12-15 23:28: stopped on purpose at step 51 and resumed, to check that resuming works.
- 2026-12-15 23:30: stopped by the user at step 55: Phase 10 is to be finished first. Those 55 steps (13 minutes) are kept in `attempt2_20261215`; the run starts from step 0 on the rebuilt data when the user says so.
- Speed: 1,669 tokens/s on 11 December (about 166 hours for the run), 1,036 tokens/s on 15 December while other programs used the processor. To be measured again when the laptop is free.
- The laptop is shut down about twice a day and was on about 8 hours a day from 11 to 15 December. At that rate the run takes about three weeks, not one. After a shutdown, `TRAIN.bat` carries on from the last save.

## Chat training on top ("chat s1"): the weak parts
The user asked that the skills v7 lost also be strengthened. Chat s1 uses the v8 recipe (many more computer wordings, looking up as the only way to answer facts, 3 passes) and, in addition, gives the skills that faded in v7 twice their v5 share of practice: counting, identity, lists and stories (chat test v2: counting 29 → 18, identity 16 → 13, lists mid-chat 26 → 20, stories 8 → 5). The final recipe is fixed after v8 is scored, so v8's result can shape it, and is written down before chat s1's data is built.

## Pass mark (written before training)
1. **Base model:** small_v1's validation loss is lower than micro_v1's on all three held-out sets that micro_v1 was measured on (`C:/ULTRON_DATA/shards/micro_v1_450m/fullval_*`; same tokenizer, so directly comparable). These documents were never trained on by either model.
2. **Chat model:** chat training on small_v1 with the v8 recipe ("chat s1") replaces the chat model in use only if it meets the same five marks as v8 (computer ≥ 60%, agent ≥ 60%, memory ≥ 80% with ≥ 45 of 60 complete runs, reasoning ≥ 70%, chat v2 ≥ 79.3%). Knowledge test v2 is reported.

If small_v1 misses mark 1, the run is reported as it is and micro stays the base.

## Known risks
- About 160 to 190 hours of full processor use, spread over as many days as the laptop's on-time allows; plugged in, lid open. Thermal slow-down or other heavy programs stretch it.
- A bigger model trained on the same data could still fall short at chat; mark 2 is what decides.
