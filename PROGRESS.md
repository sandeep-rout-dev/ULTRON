# ULTRON Progress

| Phase | Status | Evidence |
|---|---|---|
| 0 Planning: hardware inspection, architecture, docs | ✅ done (2026-12-05) | `documentation/HARDWARE_REPORT.md`, `ARCHITECTURE.md` |
| 1 Environment & benchmark | ✅ done (2026-12-06) | `documentation/HARDWARE_REPORT.md` §5, `documentation/benchmarks/hardware_benchmark.jsonl`, `config/hardware.yaml` |
| 2 Tokenizer | ✅ done (2026-12-06) | `documentation/TOKENIZER_REPORT.md`, 37 tests passing, dev vocabs in `config/tokenizers/` |
| 3 Neural network | ✅ done (2026-12-06) | `documentation/COMPONENTS.md`, 38 component tests (75 total) passing |
| 4 Language model | ✅ done (2026-12-06) | `documentation/LANGUAGE_MODEL.md`, nano overfit gate passed (exact reproduction before and after reload), 115 tests passing |
| 5 Data & training | ✅ done (2026-12-07): micro (13.8M params) trained from random weights on 450M tokens in 33.1 h, val ppl 14.5 | `documentation/training_runs/micro_v1.md`, `documentation/training_runs/micro_v1_eval.json`, 131 tests passing |
| 6 Instruction tuning | ✅ done (2026-12-08): chat v2 scores 72.6% on the new instruction test (chat v1: 25.0%) and 85.7% on the first one (v1: 63.1%, before tuning: 15.4%) | `documentation/training_runs/micro_chat_v2.md`, `micro_chat_v1.md`, 164 tests passing |
| 7 Reasoning | ✅ done (2026-12-09): chat v3 uses a calculator by itself; reasoning test 53.0% (v2: 10.1%), chat test 81.3%; word problems still weak (SVAMP 8.2%) | `documentation/training_runs/micro_chat_v3.md`, `documentation/benchmarks/` |
| 8 Memory | ✅ done (2026-12-09): chat v4 learned memory (90.0%) but missed its chat pass mark; chat v5 keeps it (87.1%, 48 of 60 complete runs across conversations) and passed | `documentation/training_runs/micro_chat_v4.md`, `micro_chat_v5.md`, `ultron/memory/`, `tests/test_memory.py` |
| 9 Agent | ✅ done (2026-12-09): chat v5 passed all four pass marks: agent test 65.9% (v4: 6.1%), reasoning 84.3%, chat test 86.4%. Risky actions always ask; every action is logged; code runs in a sandbox. Fails wordings it never practised (close and delete: 0 of 35) | `documentation/training_runs/micro_chat_v5.md`, `documentation/PHASE9_PLAN.md`, `ultron/agents/`, `ultron/security/`, `tests/test_agent.py`, `tests/test_sandbox.py` |
| 10 Voice | 🟡 6 of 7 pass marks (2026-12-10): press-to-talk and spoken replies work offline. Speech to text 3.91% word errors at 0.12× real time (Whisper base.en); ULTRON's voice 5.25% read-back errors, first sound in 0.14 s (Piper, joe); our own "Hey ULTRON" model wakes on 95.6% of held-out clips with 0.19 false wakes per hour, but mostly on Piper voices, and almost never for Indian English voices. Missed: spoken agent commands, with chat v8 55.7% vs 76.0% typed, 71.0% needed (with v5: 50.0% vs 65.9%); made-up file names, task text and code don't survive speech. What ULTRON heard now waits 5 s in the message box so it can be corrected. Wake word v3 waits for new recordings of the user's voice | `documentation/PHASE10_PLAN.md`, `ultron/voice/`, `tests/test_voice.py`, `documentation/benchmarks/voice_*_v1.json`, `agent_v1_chat_v8_spoken.json` |
| 11 Vision | ⬜ not started | n/a |
| 12 Interface | 🟡 first version (2026-12-09): chat, memory, training, status and activity screens, approvals, and voice controls (talk, "Hey ULTRON", speak replies, microphone dot; 2026-12-10); settings and permissions pages still to come | `ULTRON.bat`, `ultron/interface/`, `tests/test_interface.py` |
| 13 Computer control | ✅ done (2026-12-11): tools for programs, windows, commands, installs, settings, services and coding projects, with approvals, Windows' own UAC prompt and the action log; real run 20 of 20 checks. Chat v8 passed every mark: computer test 67.6% (v7: 54.3%), agent 76.0%, memory 85.6%, reasoning 82.5%, chat test 87.5%. Git commands are still weak (0 of 6) | `documentation/PHASE13_PLAN.md`, `documentation/training_runs/micro_chat_v8.md`, `micro_chat_v7.md`, `documentation/benchmarks/phase13_real_run.json`, `tests/test_computer.py` |
| Knowledge (weak part) | ✅ fixed by the plan's measure (2026-12-11): chat v8 looks up 71 of 100 questions (v7: 45) and answers exactly 50% of knowledge test v2 (v7: 36%); the lookup alone reaches 71. It still sometimes answers a fact without looking it up | `documentation/KNOWLEDGE_PLAN.md`, `documentation/training_runs/micro_chat_v8.md`, `micro_chat_v6.md`, `ultron/knowledge/` |

## Open decisions
- ~~D1 compute backend~~: **decided** by benchmark: CPU, 16 threads, bf16 autocast (micro ≈ 5k tokens/s)
- ~~D2 LLM-generated datasets~~: **decided** 2026-12-06: TinyStories allowed (flagged `llm_generated` in the registry and data reports)
- D3 cloud GPU budget for the base model?
- D4 open-source speech/OCR models: **speech decided** 2026-12-09 (Whisper-family speech-to-text and Piper voices, chosen by the user with Phase 10; the wake word is our own model). OCR (Tesseract) still open for Phase 11.

## Trained models
| Checkpoint | Purpose | Result |
|---|---|---|
| `C:/ULTRON_DATA/checkpoints/phase4-nano-overfit` | pipeline proof only (memorised one paragraph) | not a useful model |
| `C:/ULTRON_DATA/checkpoints/micro_v1/best` | first real language model (13.8M params, 450M tokens) | val ppl 14.5; fluent simple stories; **not** factual (1/8) and no arithmetic (0/4); not an assistant |
| `C:/ULTRON_DATA/checkpoints/micro_chat_v1/best` | first chat model (micro_v1 tuned on 86,612 conversations), replaced by v2 | first instruction test 63.1%; simple chat, identity and short instructions work; **unreliable** for facts, open questions, sums and unfamiliar wording |
| `C:/ULTRON_DATA/checkpoints/micro_chat_v2/best` | chat model (micro_v1 tuned on 95,941 conversations), replaced by v3 | new instruction test 72.6%; handles mid-chat requests and says when you haven't told it something; **unreliable** for facts, open questions and some unfamiliar wording |
| `C:/ULTRON_DATA/checkpoints/micro_chat_v3/best` | chat model (micro_v1 tuned on 138,044 conversations), replaced by v5 | reasoning test 53.0%, chat test 81.3%; exact sums when it uses the calculator, good simple logic; **unreliable** for word problems, facts and open questions |
| `C:/ULTRON_DATA/checkpoints/micro_chat_v4/best` | memory practice (micro_v1 tuned on 179,238 conversations), never the default | memory test 90.0%, reasoning 76.9%, chat test 76.6% (missed its mark) |
| `C:/ULTRON_DATA/checkpoints/micro_chat_v5/best` | chat model (micro_v1 tuned on 249,412 conversations), replaced by v8 | agent test 65.9%, memory 87.1%, reasoning 84.3%, chat test 86.4%; uses files, to-do list, programs, calculator and memory; **unreliable** for facts (0/8), open questions and unpractised wordings |
| `C:/ULTRON_DATA/checkpoints/micro_chat_v6/best` | encyclopedia practice (micro_v1 tuned on 265,048 conversations), never the default | knowledge test 28% (needed 50%, missed); agent 67.9%, memory 90.9%, reasoning 84.7%, chat test 83.5% |
| `C:/ULTRON_DATA/checkpoints/micro_chat_v7/best` | computer-tool practice (micro_v1 tuned on 331,200 conversations), never the default | computer test 54.3% (needed 60%, missed); agent 72.6%, memory 81.8%, reasoning 82.9%, chat test 79.9%, knowledge v2 36% |
| `C:/ULTRON_DATA/checkpoints/micro_chat_v8/best` | **current** chat model (micro_v1 tuned on 325,593 conversations, 3 passes) | computer test 67.6%, agent 76.0%, memory 85.6% (48 of 60 runs), reasoning 82.5%, chat test 87.5%, knowledge v2 50%; uses every tool including the computer tools and the encyclopedia; **unreliable** for some facts, recalling saved memories in its reply, git and stories |
| `C:/ULTRON_DATA/checkpoints/small_v1/` | ULTRON-small base model (33.1M params, 1B tokens, from random weights) | **not started for real yet**: stopped by the user on 2026-12-15 after 55 steps, until the phases are finished; starts from step 0 on rebuilt data (`TRAIN.bat` builds it first). Needs about 160 to 190 hours of laptop time, run log in `documentation/SMALL_V1_PLAN.md` |
