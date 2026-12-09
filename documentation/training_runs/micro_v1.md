# Phase 5 report: ULTRON-micro v1

**Result:** ULTRON's first real language model is trained, from random weights, on this laptop. It writes fluent simple English. It does not know facts, cannot do arithmetic, and is not an assistant yet.

| | |
|---|---|
| Model | micro: 13,767,552 parameters, 6 layers, width 384, 512-token context, 8,192-token vocabulary |
| Training | 27,465 steps, 449,986,560 tokens, 33.1 hours, CPU (16 threads, bf16) |
| Final validation | loss **2.672**, perplexity **14.5** (an untrained model scores about 8,192) |
| Model file | `C:\ULTRON_DATA\checkpoints\micro_v1\best` (SHA-256 `b69c3ba3…`) |
| Backup | `C:\ULTRON_DATA\backups\micro_v1\latest-20261207-122145` (verified, resumable) |

No pretrained weights or AI services were used. Half of the training text (TinyStories) was written by GPT-4; this was approved on 2026-12-06 and is flagged in the data report.

## Training data
| Source | Train tokens | License |
|---|---|---|
| TinyStories (GPT-4-written children's stories) | 225M | CDLA-Sharing-1.0 |
| FineWeb-Edu (educational web pages) | 135M | ODC-BY |
| Wikipedia (English) | 90M | CC BY-SA 3.0 / GFDL |

## Learning curve
Validation loss on text kept out of training (lower is better). Every evaluation is in [micro_v1_val_curve.jsonl](micro_v1_val_curve.jsonl).

| Step | Tokens | Mean loss | Perplexity | TinyStories | FineWeb-Edu | Wikipedia |
|---|---|---|---|---|---|---|
| 250 | 4M | 4.816 | 123.5 | 3.130 | 5.747 | 5.570 |
| 1,000 | 16M | 3.781 | 43.9 | 2.151 | 4.713 | 4.478 |
| 2,000 | 33M | 3.370 | 29.1 | 1.899 | 4.295 | 3.916 |
| 4,000 | 66M | 3.158 | 23.5 | 1.739 | 4.059 | 3.675 |
| 8,000 | 131M | 2.991 | 19.9 | 1.613 | 3.870 | 3.491 |
| 12,000 | 197M | 2.900 | 18.2 | 1.544 | 3.771 | 3.386 |
| 16,000 | 262M | 2.816 | 16.7 | 1.484 | 3.672 | 3.291 |
| 20,000 | 328M | 2.749 | 15.6 | 1.435 | 3.601 | 3.210 |
| 24,000 | 393M | 2.695 | 14.8 | 1.395 | 3.537 | 3.155 |
| **27,465** | **450M** | **2.672** | **14.5** | **1.376** | **3.513** | **3.128** |

The final model is also the best one. Training was stable: after warmup the gradient norm never exceeded 0.82. Extending from 150M to 450M tokens helped: perplexity was still 19.9 at 131M.

## Independent check
Made with `scripts/evaluate_checkpoint.py` after training. Full output: [micro_v1_eval.json](micro_v1_eval.json).

### Did it learn or memorise?
It learned. Loss on unseen text is almost the same as on training text:

| Source | Unseen text | Training text | Gap |
|---|---|---|---|
| TinyStories | 1.411 | 1.391 | 0.021 |
| FineWeb-Edu | 3.473 | 3.465 | 0.008 |
| Wikipedia | 3.139 | 3.077 | 0.062 |

These use larger validation sets (2.1M tokens in total) than the checks during training, so they differ slightly from the learning curve. The mean is 2.674.

Generated text was also searched for in the training data. 20 of 90 short runs (8 tokens) were found, which is expected for common phrases. 3 of 84 runs of 16 tokens were found, and 0 of 72 runs of 32 tokens.

**Caveat:** TinyStories had only exact duplicates removed, and its stories resemble each other. Its validation score is probably somewhat optimistic.

### What can it do?
| Skill | Score | Example |
|---|---|---|
| Simple grammar and everyday sense | **4/4** | "The dog is big, but the mouse is" → "small. The mouse is small and fast." |
| Facts | **1/8** | "The largest planet in the Solar System is" → "the Sun" (wrong) |
| Arithmetic | **0/4** | "7 + 5 =" → "10.0" (wrong) |

This is a small spot check of 16 prompts, not a benchmark. Phase 7 adds proper ones.

### Samples (unedited)
> **Once upon a time**, there was a little boy named Tim. Tim had a red glove that he loved very much. One day, while playing outside, he saw a small, helpless bird on the ground. The bird was sad and couldn't fly. Tim wanted to help the bird feel better. […] He found a stick and used it to make a leaf.

> **Photosynthesis is the process** of solving a problem in a house where there is no need to solve a problem. Someone can complete a problem by using an electronic phone to send a message to a person, or a computer to get it in.

Stories hold together with small slips in logic. Factual text has the right style and no real content.

## What limits it
The gap between training and unseen text is tiny, so overfitting is not the problem. The model is simply small. The last 1,500 steps lowered the loss by less than 0.01, although part of that is the learning rate reaching its minimum.

## Next step
**Recommended: Phase 6 (instruction tuning) using micro.** It builds and tests the chat format, training and scoring that any larger ULTRON model will reuse. Expect a model that follows the form of a conversation; its answers to factual questions will still be unreliable.

Alternatives:
- **Train `small` (34M parameters):** the better way to improve quality. About 3.5 days for 450M tokens (estimate, at ~1,500 tokens/s).
- **Keep training micro:** small gains, and it first needs a restart feature for the learning-rate schedule.

## Reproduce
```
python scripts/prepare_data.py config/data/micro_mix_450m.yaml
python scripts/pretrain.py config/train/micro_v1.yaml
python scripts/evaluate_checkpoint.py --checkpoint C:/ULTRON_DATA/checkpoints/micro_v1/best --data C:/ULTRON_DATA/shards/micro_v1_450m --out documentation/training_runs/micro_v1_eval.json
```
The actual run began on a 150M-token version of the data and moved to this one at step 1,318, so a fresh run will not match it exactly. Stops, slowdowns and speed work: [micro_v1_run_log.md](micro_v1_run_log.md).
