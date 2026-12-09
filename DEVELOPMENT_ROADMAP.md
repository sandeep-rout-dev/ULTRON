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
