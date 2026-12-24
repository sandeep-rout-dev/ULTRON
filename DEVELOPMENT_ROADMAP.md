# ULTRON Development Roadmap

Each phase ends with a **gate**: tests pass, a report is written in `documentation/`, `PROGRESS.md` is updated, and you approve before the next phase starts.

## Milestone A: Foundation model (Phases 1–5)

### Phase 1: Environment & benchmark
- Create `C:\ULTRON_DATA\{datasets,shards,checkpoints,backups,logs}`.
- Python 3.12 venv. Install CPU torch, numpy, pyyaml, pytest, regex.
- Benchmark CPU and DirectML (and check AMD Windows ROCm for gfx1103).
- **Gate:** `documentation/HARDWARE_REPORT.md` updated with measured tokens/s, and the backend chosen.

### Phase 2: Tokenizer
- Byte-level BPE trainer (written by us), encoder/decoder, special tokens, JSON save/load.
- Tests: English, numbers, punctuation, code, Unicode, empty strings, special-token handling, round-trip property tests.
- **Gate:** `documentation/TOKENIZER_REPORT.md` covering compression ratio per text type, vocab usage, and encode speed.

### Phase 3: Neural network components
- Embedding, sinusoidal + RoPE positions, causal self-attention, MHA, SwiGLU FFN, LayerNorm/RMSNorm, residual block, LM head.
- Tests: shapes, causal-mask leakage test (future tokens never affect past logits), gradient flow, our attention vs. the `F.scaled_dot_product_attention` reference.
- **Gate:** every component explained in `documentation/COMPONENTS.md`.

### Phase 4: ULTRON language model + inference
- `UltronLM` with configs nano/micro/small/base, weight init, param counting.
- Generation: KV cache, temperature, top-k, top-p, repetition penalty, stop tokens.
- Checkpoint save/load/resume.
- **Gate:** nano overfits a tiny text (loss → ~0) and reproduces it, which proves the full path works.

### Phase 5: Data + pretraining
- Downloaders with license manifest, cleaning, exact + MinHash dedup, tokenization to shards, train/val split.
- Trainer: AdamW, warmup + cosine, grad clip, grad accumulation, bf16 where supported, JSONL logs, eval loop, checkpoint rotation, backups.
- Run 1: nano on TinyStories (minutes). Run 2: micro on TinyStories + Wikipedia subset (hours). Run 3: small on mixed data (days, optional).
- **Gate:** `documentation/training_runs/<run>.md` with loss curves, val perplexity, sample generations, wall-clock time.

## Milestone B: Assistant (Phases 6–8, 12)

### Phase 6: Instruction tuning
- Chat template, SFT with assistant-only loss, Dolly + OASST1 + our own data, multi-turn.
- **Gate:** instruction-following eval set, scored before/after SFT.

### Phase 7: Reasoning
- Benchmarks: GSM8K subset, our own arithmetic/logic/planning/command suites. Scratchpad training, calculator/Python tool use, rejection sampling.
- **Gate:** reproducible benchmark table (seeded) in `documentation/benchmarks/`.

### Phase 8: Memory
- SQLite schema, CRUD, FTS5 retrieval, context builder, short-term window + summarization.
- **Gate:** retrieval precision tests; memories visible and deletable.

### Phase 12 (early slice): Desktop interface v1
- PySide6 shell: chat, status, memory dashboard, training dashboard (reads JSONL logs). Dark theme, red accents.

## Milestone C: Agent & computer control (Phases 9, 13)

### Phase 9: Agent framework
- Tool registry with typed schemas. Intent model (SFT on our command dataset, constrained JSON decoding). Planner, step loop, error recovery, final report, persistent task state.
- Security: permission policy table, approval UI, audit log, sandboxed Python runner (Job Object limits, timeout, isolated working directory).
- **Gate:** command benchmark (e.g. 200 held-out commands) measuring intent accuracy, plan validity and task success rate.

### Phase 13: Windows computer control
- System awareness (hardware, storage, processes, network, installed software, event logs).
- App launch/close, UI Automation reading/clicking, keyboard/mouse, PowerShell/cmd, winget installs, env vars, services, VS Code CLI, git/gh, dev servers.
- Elevation broker using the genuine UAC prompt. Three modes: NORMAL / PRIVILEGED / HIGH-IMPACT.
- Project builder: requirement → template/procedure → scaffold → install → run → read errors → fix → test → report.
- **Gate:** scripted end-to-end tasks in a test folder (create project, run it, introduce a bug, agent fixes it), all audit-logged.

## Milestone D: Senses (Phases 10, 11)
- Phase 10 voice: mic capture, own wake-word model, local STT/TTS (pending D4), voice commands into the agent.
- Phase 11 vision: screenshots, OCR + UIA fusion for screen understanding, camera input, own small CNN detector (research).

## Gaps against the original brief (user's decision, 2026-12-24: close them)
A phase counts as done when it passes its own marks; the brief asks for more than those marks measure. These parts are still missing, in the order they are taken. Each gets a short plan with pass marks before it is built. Downloads and long trainings are asked for one by one.

| # | Brief | Today | To do | Depends on |
|---|---|---|---|---|
| 1 | Phase 11: reading the screen | **done 2026-12-24**: reader v2 in use | scored by the rule in `documentation/PHASE11_PLAN.md` | |
| 2 | Phase 12: settings, permission management | **done 2026-12-24** | both pages in the desktop window | |
| 3 | Phase 11: camera, object detection | **naming done 2026-12-24**: our own network, 80.1% on the frozen test (70% needed), on the Vision page; camera never tried for real | a try-out with the user; then where in the picture the thing is | the user at the laptop; another training |
| 4 | Phase 9: browse websites, collect research | tools built 2026-12-24 (`browse`, `search`); chat v9 was trained on them but missed its marks (web 64.3%), so the chat model in use does not use them yet | read-only browsing with its own permission, notes with their sources; text from a page is never an order | internet |
| 5 | Phase 10: voice commands | 62.2% after tidying sums, code and endings (2026-12-24; was 56.8%; typed 76.0%, needed 71.0%); what is left is mostly names of new files and to-dos | find what is lost in hearing and what in understanding, then fix the larger part | maybe a larger speech model (download); a chat training |
| 6 | Phases 9 and 13: write programs, fix errors | **tools done 2026-12-24**: api, desktop and shop templates; `fix_project` fixes what Python names the fix for, a missing `:`, mixed tabs (real check: 62 of 64 fixed, 34 of 34 others refused, `documentation/GAP6_PLAN.md`); the chat model learns them in its next training (frozen `project_test_v1`) | more templates (a small shop, a desktop program, an API) and more error fixes that a procedure can make safely | |
| 7 | All: understanding and coding | 13.8M parameters | **ULTRON-medium v1, 695M on 20B tokens, plan approved 2026-12-24 (492M on 10B at first; 695M, 20B and a $100 limit chosen by the user 2026-12-25)** (`documentation/MEDIUM_V1_PLAN.md`; replaces ULTRON-small): its chat training is also to learn the web (gap 4) and project tools (gap 6) | a rented H100 (~$30–50, $60 limit), the user's bid and credit; ~25–30 GB of downloads, each asked for |

**Out of reach on this laptop:** designing and writing whole applications by itself ("a complete e-commerce website", Android apps). That takes a model hundreds of times larger, which means rented computers (D3). Templates can give a working start, and are described as templates.

## Master brief V2: phases 14 to 39, merged (2026-12-24)
The user's second brief adds phases 14 to 39 and asks to cut what is already built or overlaps. Both briefs are kept word for word on this laptop in `C:/ULTRON_DATA/briefs/`. They start after gaps 1 to 6 above. Every rule of the first brief still holds.

**Already built, so not built again:** KV cache, grouped-query attention, RoPE, PyTorch's fused attention (the FlashAttention-style path), token streaming, bf16 mixed precision, gradient accumulation and clipping, training that goes on after a shutdown, checkpoint fingerprints and backups (16, 19, 32, 38); keyword retrieval with BM25 for the encyclopedia and memory (14); SFT, instruction and multi-turn tuning (18); permission modes, UAC, audit log, sandbox, text in a picture never an order (29); frozen tests with pass marks written first, a 95% band for comparisons, about 540 program tests (24); memory with preferences, history, correction, deletion and its page (35); approvals and the activity page (36). What is left of those phases goes into the milestones below.

**26 phases become 13 milestones:**

| Milestone | From phases | What is new | Needs |
|---|---|---|---|
| M1 Measuring and tracking | 24, 31, 39 | one place for all tests and results; model, dataset and experiment registry; regression alarms; security tests. Phase 39 becomes a standing rule: reproduce a weakness, test a fix, keep it only with evidence (how this project already works) | |
| M2 Security | 29 | passwords and keys stored with Windows' own encryption; prompt-injection and memory-poisoning test sets; checks on packages; red-team runs | before M3 and M4, which bring in outside text |
| M3 Knowledge engine | 14, 15, part of 28, codebase part of 33 | reading PDF, DOCX, HTML and code; our own embedding model and reranker from random weights; hybrid search; sources and citations; new documents added as they change; then a knowledge graph with links between facts | trainings (hours) |
| M4 Agents and connections | 20, 21, 22, 37 | several agents with checked messages, measured against one agent; MCP client and server; agent-to-agent links only with agents the user allows; one layer that decides: answer, look up, use memory, run a tool, ask | |
| M5 Senses | 25, 26, 27, what is left of 10 and 11 | voice: speech heard while it is spoken, noise, who is speaking, interrupting. Vision: objects, regions, buttons and boxes on screen, documents. Then images and text in one model | trainings; video is slow on this laptop |
| M6 Working with you | 35, 36 | project context, how long memories are kept, plans and progress shown, tasks that go on after an interruption | |
| M7 Everyday reliability | 38 | installer, updates, crash recovery, a test and a production copy | |
| (ULTRON-small, 34M) | | the bigger brain, only on the user's word | about 160 to 190 hours |
| M8 Model research | 16, part of 19 | compared at small size: mixture of experts, latent attention, sliding-window attention, Mamba-style and hybrid models, adaptive computation; kept only if they measure better | many short trainings |
| M9 Faster answers | 19 | 8-bit and 4-bit weights, prefix cache, speculative decoding, measured: first word, words per second, memory | |
| M10 Training after pre-training | 18, 23, part of 28 | preference data (the user rates answers), DPO, IPO, KTO, rewards from checkers (maths, tests), GRPO, rejection sampling, distillation, LoRA, checks for forgetting, rollback. Never trained on its own unchecked answers | the bigger brain first |
| M11 Reasoning | 17, 34 | checkers and solvers (maths, logic, constraints), several tries with voting, search, a controller that decides when to think longer; results marked verified, computed or unverified | M10 |
| M12 Software engineering | 33 | understanding a whole project, tests and coverage, docs, CI; publishing and deploying always ask | the bigger brain |
| M13 Looking inside the model | 30 | activations, attention, ablations, patching: why behaviour changes after training | |

**Parked until there is hardware for it:** training on several GPUs or computers, FSDP, tensor and pipeline parallelism (32): this laptop has one AMD graphics chip that PyTorch can't use on Windows; it needs rented GPUs (decision D3). Continuous batching, paged attention and many requests at once (19): they help a server with many users, not one person on one laptop. Video understanding and object tracking (27): they can be tried, but only slowly on the processor.

**Order:** M1 to M7 do not depend on the size of the brain, so they come first. M8 to M13 improve the brain itself; done on today's 13.8M model, most of their training would have to be repeated on ULTRON-small, so they come after it. When ULTRON-small trains is the user's decision.

## Milestone E: Scaling (ongoing)
- Train small locally; base on rented GPU (pending D3).
- Larger and better data, synthetic data experiments (pending D2), DPO, RL from verifiable rewards (tests pass, math correct).
- Multi-GPU / distributed training only once a cloud budget exists.

## Expectations by model size (honest)
| Model | Realistic ability |
|---|---|
| nano | proves the pipeline works; produces near-gibberish |
| micro | fluent simple English (TinyStories-level), narrow instruction formats |
| small | better coherence, reliable intent → tool mapping for trained command types, simple Q&A |
| base | basic general text, simple code completion; still far below GPT/Claude |
