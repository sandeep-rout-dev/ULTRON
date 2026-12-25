# ULTRON-medium v1: a 695M-parameter brain, trained on a rented GPU

**Status:** approved by the user on 2026-12-24. Nothing below is built, downloaded or rented yet.

## Why
The brain in use (chat v8, on ULTRON-micro, 13.8M parameters) is too small to hold many skills at once. Each new skill pushes an older one out:
- v7 learned the computer tools and lost counting.
- v9 learned the web tools and lost complete memory runs, and still missed the web test (64.3%, 70% needed).

So the web tools (gap 4) and the project tools (gap 6) are built, but no model we have can learn them without losing something else.

The user chose (2026-12-24) a much bigger brain, about 500M parameters, trained on a rented GPU. On this laptop's processor it would take about 4 years at the laptop's usual hours, because PyTorch can't use its AMD graphics chip on Windows. This plan replaces ULTRON-small v1 (`SMALL_V1_PLAN.md`), which was never trained past step 55.

## What stays the same
- **Our own model from random weights**, our own code, our own tokenizer. Nothing from any other model. The rented machine is only a faster computer.
- **The brief's rules:** permission levels, the audit log, the sandbox, and text from pages, pictures or files is never an order.
- **After training, ULTRON runs only on this laptop, offline.** The rented machine and its storage are deleted.

## The model
| | micro (in use) | **medium v1** |
|---|---|---|
| Parameters | 13.8M | **695M** (first planned at 492M; the user chose ~700M on 2026-12-25) |
| Width × layers | 384 × 6 | **1,536 × 28**, 24 heads of 64, 4 key-value heads (grouped-query attention), SwiGLU hidden size 4,096 |
| Context | 512 tokens | **1,024 tokens** (longer web pages, projects and chats) |
| Tokenizer | ULTRON's own 8,192-token BPE | **the same**, unchanged: every chat practice set, frozen test and tool keeps working, and losses can be compared with micro |
| Parts | RoPE, SwiGLU, RMSNorm, tied embeddings | the same parts, already built and tested (Phase 3) |

## The data (about 20 billion tokens)
First planned at 10B. On 2026-12-25 the user chose 20B tokens, then a ~700M model, with a $100 limit. That is about 29 tokens per parameter.

| Source | Tokens | Licence | Files |
|---|---|---|---|
| FineWeb-Edu (educational web pages, `sample-10BT`) | 11.37B | ODC-BY | all 14 |
| English Wikipedia | 5.69B | CC BY-SA 3.0 / GFDL | all 41 |
| Simple English Wikipedia, all of it | 0.06B | CC BY-SA 4.0 | 1 |
| Python code (CodeParrot), MIT, Apache-2.0, BSD, ISC, Unlicense and CC0 files only | 1.30B (about half the files were copies) | each file's own | 12 of 184 |
| Mathematics web pages (OpenWebMath) | 1.11B | ODC-BY | 9 of 114 |
| TinyStories | ~0.2B | CDLA-Sharing-1.0 | 2 |

- **Built in three parts, then cleaned** (2026-12-25): `config/data/medium_mix_10b.yaml` (9.65B), `medium_mix_extra10b.yaml` (8.09B; it reads only files the first part never opened and first remembers the first part's code, maths and web pages, so their copies are skipped) and `medium_mix_part3.yaml` (the rest of Wikipedia, 2.0B). `scripts/join_shards.py` put them into one `train.bin`. `scripts/check_heldout_leak.py` then found held-out documents whose text was mostly in training (near-copies: forked code, pages crawled twice, a cleaner that changed since micro). `scripts/remove_heldout_copies.py` removed the 1,315 training documents (3.0M tokens) holding at least half of one. Result: **19.73B tokens** in `C:/ULTRON_DATA/shards/medium_v1_final`. Checked again afterwards: no training document holds half of a held-out one. Still flagged by the scattered-window count: 5 of micro's 518 held-out web pages, 0 of its 301 Wikipedia articles and 19 of its 4,980 stories, whose matching text is spread over many documents (formulaic stories, template stubs), not a copy. That is under 1% of each set micro is compared on (`leak_check.json` next to the data).

- **New downloads:** about 36 GB in two parts (17 GB, then 19 GB). Each one is asked for first, with its size and licence, and recorded with its SHA-256 like every download so far.
- **Building the data:** done on this laptop with the existing cleaning, de-duplication and fixed train/held-out split. Each half takes about 5 hours. A half that is cut off by a shutdown starts again from its beginning. It comes to about 40 GB of prepared tokens.
- **Disk:** 123 GB free at the start. Downloads plus prepared data take about 76 GB.
- No test question or answer is ever put into the data. The existing check that no held-out document is in the training data runs again.

## Training
- **Where:** one rented NVIDIA H100 SXM on Vast.ai, under the user's own account.
  - Interruptible (bid), PyTorch template, 150 GB disk. The account and SSH key were set up on 2026-12-24.
  - The user adds credit and presses *Make Bid*. ULTRON never rents, bids or pays.
- **How:** about 40,000 steps of ~0.5M tokens each.
  - AdamW, peak learning rate 2.5e-4 (what GPT-3's 760M model used at this batch size; 3e-4 was planned for 492M) with warm-up (1%) and cosine decay to 10%.
  - Weight decay 0.1, gradient clipping 1.0, bf16, PyTorch's fused attention.
- **Saves:**
  - Every ~20 minutes to the machine's disk. If the machine is taken back or paused, the run carries on from the last save; resuming was already tested on the laptop.
  - Every ~3 hours, the weights (about 2.8 GB in float32) are copied home to `C:/ULTRON_DATA/checkpoints/medium_v1/`. If the host fails, at most a few hours are lost.
- **Code to add first, with tests on the laptop:**
  - the trainer on a GPU: device choice, bf16 on CUDA, `torch.compile`, and reading the prepared data fast enough
  - one script that sets up the rented machine and starts or resumes the run
  - copying saves home
- **Rehearsal (first ~1 hour on the H100, about $1–2):**
  - a tiny model end to end: train, save, stop, resume, chat-train, copy home
  - then 15 minutes of the real 695M model to measure its speed
  - The full run starts only if all of this works. The measured speed gives the real cost, which is reported before going on.
- **Expected time:** about 62–85 hours on one H100 for 20B tokens (about 3–3.5 days). A 492M model would have taken 44–60 hours.

## Chat training ("medium chat v1")
- **Where:** the same rented machine, right after the base model, about 1–2 hours.
- **Recipe:** chat v8's recipe (computer wordings, looking things up as the way to answer facts, the skills that faded in v7 given more practice), plus:
  - the web practice made for v9
  - the 4,000 project requests (gap 6)
  - spoken-style requests: the same requests as typed, with the slips the speech model makes (gap 5)
- **No frozen test or its wordings are practised.** The existing checks for that run again.

## Cost
| | Estimate |
|---|---|
| Rehearsal | about $1–3 |
| Base model (695M, 20B tokens), interruptible H100 at a ~$0.90–1.20 bid | about $68–93 |
| Chat training | about $2–4 |
| Bandwidth (data in, model out) | a few dollars |
| **Total** | **about $73–100** |

- **Spending limit: $100 in all** ($60 at first; $75 when the user chose 20B tokens; $100 when they chose ~700M, both on 2026-12-25). If interruptions or a slower speed would take it past $100, the run is paused and the user is asked.
- On-demand H100s were $3.4–3.8/hr on 2026-12-24 (about $100 for the run). They are used only on the user's word.

## Pass marks (written before anything is downloaded or trained)
**Base model**
1. Held-out loss lower than micro_v1's on all three held-out sets that micro_v1 was measured on (`C:/ULTRON_DATA/shards/micro_v1_450m/fullval_*`). It is measured at 512 tokens of context, the same as micro, so the numbers compare directly.

**Chat model:** it replaces chat v8 only if all of these hold. Marks 3 to 8 are the same as for v9: at most 5 points below v8, so no old skill is quietly lost.

| # | Test (frozen) | Needed | v8 |
|---|---|---|---|
| 2 | Web test v1 | **at least 70%** | not trained |
| 3 | Project test v1 | **at least 70%** | 0% |
| 4 | Computer test v1 | at least 62.6% | 67.6% |
| 5 | Agent test v1 | at least 71.0% | 76.0% |
| 6 | Memory test | at least 80%, and at least 45 of 60 complete runs | 85.6%, 48 |
| 7 | Reasoning test | at least 77.5% | 82.5% |
| 8 | Chat test v2 | at least 82.5% | 87.5% |
| 9 | Knowledge test v2 | at least 45% | 50% |
| 10 | Speed on this laptop, 16 threads, 20 fixed requests | **at least 8 tokens a second**, first token within 3 s | — |
| 11 | Program tests | all pass | — |

- **Reported, not marks:** the frozen spoken test (gap 5 closes if it reaches 71.0%) and the knowledge test v1.
- **Scoring:** marks 2 to 9 are scored on the rented GPU in float32, because it is fast there. The same 100 fixed items are then scored again on this laptop, and at least 98 must give the same answer. Otherwise everything is scored on the laptop.
- **If any mark is missed,** v8 stays in use, and the result is reported as it is.

## What this will not do
- It is still hundreds of times smaller than ChatGPT or Claude. It won't write whole applications by itself or always be right on facts; looking things up stays the way to answer facts.
- Spoken requests lose mostly at hearing, not understanding. A bigger brain helps only with the understanding part.
- The 8,192-token vocabulary was made without code, so code takes more tokens than it would with a code-aware tokenizer.
- Replies on this laptop will be slower than v8's. Mark 10 sets the lowest speed allowed.
- Mark 10 is unchanged for 695M. If the full-precision model misses it, a version with 8-bit weights may be tried (no new training). It is used only if it meets every mark itself, scored the same way.

## Order
1. The user approves this plan.
2. Code: the GPU trainer, the set-up and resume script, copying saves home, and tests.
3. Downloads, each asked for first. Then build the data on the laptop (~10 h).
4. The user adds credit and bids on an H100. Then the rehearsal (~1 h) and its speed and cost report.
5. Base model (~62–85 h), then chat training (~1–2 h), then copy home and delete the machine and its storage.
6. Score once, write the report, and switch to the new brain only if every mark holds.

## Progress
**2026-12-24, code for the rented GPU (step 2).**
- The trainer and the chat trainer run on `cpu`, `cuda` or `auto`. bf16 works on either. `torch.compile` is optional; the compiled step trains the same weights, which are saved under their plain names. A save can also be made every so many minutes.
- `scripts/gpu_run.py` (on the laptop) and `scripts/gpu/remote.py` (on the machine) handle the rest:
  - send the committed code
  - send the data in checked 1 GB parts; a broken upload goes on where it stopped
  - start or resume a run, and show its state and the money spent
  - copy weights home, checked against their fingerprint
  - stop at the spending limit
- These were tested against a folder standing in for the machine, including a real tiny training run there. Only SSH itself is left for the rehearsal. 634 program tests pass.

**Code and maths data chosen (not downloaded).**
- Python code: CodeParrot (`transformersbook/codeparrot`), Python only, with each file's licence. Only MIT, Apache-2.0, BSD, ISC, Unlicense and CC0 files are kept. About 6 files (~1.5 GB) should give ~1B tokens.
- The Stack v3 was set aside: it mixes all languages in each file, so ~28 GB would be downloaded for the same Python.
- Maths: OpenWebMath, about 4 of its 114 files (~1 GB).

**Vast.ai, 2026-12-24.** Search set to: 1 × H100 SXM, PyTorch template, 150 GB disk, at least 8 CPU cores and 64 GB memory, reliability 99% or more, fast internet.
- Cheapest interruptible machine: $0.685/hr ($0.546 suggested GPU bid + $0.139 for the disk). On-demand: $3.69/hr.
- Internet is $38.67 per TB each way, so about $1–2 for this run.

**2026-12-25, 20B tokens instead of 10B (the user's choice), limit $75.**
- At first the model was to stay 492M parameters, reading about 40 tokens per parameter instead of 20. The pass marks are unchanged.
- Downloaded on 2026-12-24 (~17 GB, each file checked): the files for the first 10B. The first half was being built that night.
- Asked for on 2026-12-25 (~19 GB more): FineWeb-Edu files 7–13, Wikipedia 15–28, CodeParrot 6–11, OpenWebMath 4–8. Built as the second half, then joined.
- Then the user chose **~700M parameters** (695M: 1,536 × 28) and a **$100 limit**, after being told it costs about 41% more GPU time (~$73–100 in all) and answers about 40% slower on the laptop unless sped up later (8-bit weights, the small brain guessing ahead). The pass marks are unchanged. The data does not depend on the model size.
