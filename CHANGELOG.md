# Changelog

## [Unreleased]
### Changed (ULTRON-medium, 2026-12-25)
- **ULTRON-medium grows to 695M parameters** (1,536 × 28, 24 heads, 4 key-value heads; the user chose ~700M), learning rate 2.5e-4, spending limit $100. About 62–85 hours on one H100, about $73–100 in all. Pass marks unchanged.
- **20B training tokens instead of 10B** (the user's choice). Built in three parts (the third is the rest of Wikipedia) and joined: 19.74B. `scripts/check_heldout_leak.py` found held-out documents mostly present in training (near-copies); `scripts/remove_heldout_copies.py` removed the 1,315 training documents holding half or more of one (3.0M tokens), leaving 19.73B. A second build can now first remember an earlier build's documents (`prime`), so it skips their copies. The second 10B comes from files the first half never opened (FineWeb-Edu 7-13, Wikipedia 15-28, CodeParrot 6-11, OpenWebMath 4-8): a data recipe can now name `files: [start, end]` of a source (`config/data/medium_mix_extra10b.yaml`), and `scripts/join_shards.py` puts two prepared datasets into one `train.bin` without extra disk, checking the tokenizer and sizes, and finishing a join that was cut off.
### Added (ULTRON-medium, 2026-12-24)
- **Training on a rented GPU**: the trainer and the chat trainer take `device` (`cpu`, `cuda`, `auto`), `compile` and `save_minutes`. `scripts/gpu_run.py` drives a rented machine over SSH: it sends the code and data in checked parts (a broken upload goes on), starts or resumes runs, shows state and spending, copies weights home checked, and stops at a spending limit. It never rents or pays. Plan: `documentation/MEDIUM_V1_PLAN.md` (492M parameters, approved).
### Added (Phase 11, 2026-12-24)
- **Naming objects**: ULTRON's own network (6.4M parameters, random weights, 19,995 Open Images photos, 2.8 hours) names which of 10 everyday things a picture mainly shows, or says "not sure". Frozen test of 1,000 photos, scored once: 80.1% right (70% needed). *Person* is weak (48 of 100). On the Vision page: *What is this?*. With this Phase 11 meets all its marks.
### Changed (gap 5, 2026-12-24)
- **Spoken requests are tidied further** (`ultron/voice/tidy.py`, `names.py`): sums said in words or lakhs, simple code read aloud ("print, 52 plus 14" -> `print(52 + 14)`), endings said as letters ("ruler TXT"), a command word run into a file name, "disc", "versus code", the colon after a file name, and a nearly-heard to-do of several words that is on the list. Fresh spoken practice requests: 217 to 227 of 270 right (David), 211 to 220 (Ravi), none worse. Frozen spoken test 56.8% to 62.2% (needed 71.0%; partly tuned, see `documentation/PHASE10_PLAN.md`), so Phase 10 mark 6 is still missed.
- `scripts/spoken_agent_dev.py`: spoken practice requests scored typed and heard, to see what the hearing loses.
### Added (gap 6, 2026-12-24)
- **Three new project templates**: `api` (a JSON API for a list of items in SQLite), `desktop` (a to-do list in a window) and `shop` (products, a cart and orders in SQLite, on this computer only; no payments). Standard library only, each with its own tests; the API and the shop start with the server tool, the desktop window with `run_project`.
- **`fix_project`** fixes the last error a project's tests or run stopped with, only where the fix is not a guess: a slip Python names the fix for ("Did you mean: 'total'?", also when unittest drops the suggestion), a missing `:` after `def`, `if`, `for` and the like, and tabs mixed with spaces. It always asks and shows the exact change. Real check on seeded slips in all five templates (`scripts/check_project_fixes.py`): 62 of 64 fixed (96.9%, 90% needed), 34 of 34 other errors refused with no file changed, every fix changed only the file it named.
- Practice for these tools (`project_tasks.py`, `make_computer_practice.py --projects`) and a frozen test of 50 requests (`config/eval/project_test_v1.json`), made before any model is trained on them.
### Fixed (gap 6)
- A misspelt standard module (`import http.sever`) or one close to a project's own file was advised as a package to download from PyPI, where a package of that name would be someone else's.
- A project's `print` of a character outside Windows' code page failed; runs and tests now print in UTF-8.
### Tried (2026-12-24)
- **Chat v9, trained to read the web, is not used**: it missed two of its seven marks (web test 64.3%, 70% needed; complete memory runs 40 of 60, 45 needed). It reads a page well (20 of 20) but swaps "search" with "find out". v8 stays. Report: `documentation/training_runs/micro_chat_v9.md`.
### Added (gaps 4 and 5, 2026-12-24)
- **Reading the web** (`browse: <address>`, `search: <words>`, `ultron/agents/browser/`): one page at a time, its text kept in `research/` with its source and time; Wikipedia's public search. Both ask first and show the address; nothing but the address is sent; addresses on this computer or the home network are refused; after a page has been read nothing runs without asking. The chat model has not learned these tools yet.
- **Names on the computer help the hearing** (`ultron/voice/names.py`): the speech model is given the names of ULTRON's files, folders, projects, to-dos and programs, and a nearly-heard name is put right. Spoken practice requests: names heard right 72 to 85 of 90 (David), 62 to 85 (Ravi). Frozen spoken test 55.7% to 56.8%, so Phase 10 mark 6 is still missed.
### Added (Phase 12, 2026-12-24)
- **Permissions page.** Every kind of action ULTRON can take, in three groups. Any can be made to ask first or turned off. Five can be let run without asking: setting an environment variable, a commit on this computer, a web server for this computer only, and closing a program's windows (the program can still offer to save). Deleting or replacing data, installing, sending over the internet, Windows services, ending programs, pressing or typing in other programs, and running commands or project code always ask, as the brief requires. A loosened rule counts only for a typed request, and only until ULTRON has read a file, a window or a command's output in that request. Every change and every action allowed this way is logged; ULTRON itself can't change the rules (`ultron/security/rules.py`, `C:/ULTRON_DATA/permissions.json`).
- **Settings page.** Speak replies and listen for "Hey ULTRON" from the start, how long what was heard waits before it is sent, the reader chosen first, processor threads, and where ULTRON's files are (`C:/ULTRON_DATA/settings.json`).
### Changed (Phase 11, 2026-12-24)
- **Text reader v2 is the reader in use** (v1 kept as `v1.pt`). Second training, 1.6 hours, on from v1 with practice lines drawn the way real programs draw them (GDI, GDI+, Qt), with icons, tick boxes, frames and enlarged small print. Frozen screens 0.12% (v1 0.15%), photo-like 0.33% (v1 0.44%), 96 new real windows 0.33% (v1 1.12%, Windows' reader 5.02%).
- Line finder: text inside boxes, lists, tables and circles is found without its frame (96 used-up windows: 5.46% to 1.00% with the same reader); a photo full of small marks no longer takes minutes.
### Added (Phase 11, 2026-12-24)
- `scripts/check_real_windows.py --seed-from MODEL`: 96 windows and pages of six kinds made from a seed (older programs, programs that follow display scaling, WPF, browser pages), opened off the screen and counted by place, with a 95% band for each difference.
### Added (Phase 11, 2026-12-18)
- Vision page: reads the text in a window, the whole screen or a picture file with the reader built into Windows, offline. It looks only when a button is pressed, pictures are never saved, every look is logged without its content, and text in a picture can't start anything. Camera code is ready and its package (`opencv-python-headless`) is installed.
- Two frozen vision tests (60 screens, 60 photo-like pages) and `scripts/evaluate_vision.py`.
- ULTRON's own text reader: a line finder and a 1.7M-parameter line reader, with `scripts/train_text_reader.py` (drawn practice lines, saves every 500 steps, goes on after a shutdown). Trained from random weights in 3.8 hours.
### Changed
- **ULTRON's own reader is the reader in use** on the Vision page (frozen screen test 2.08%, Windows' reader 5.07%; photo-like 3.44% against 5.33%). Windows' reader can be chosen on the page. On a small check with real windows ours was not clearly better.
### Fixed
- Our own reader lost long words such as file paths, and glued close lines together, in small text (real windows, kept set: 51.3% of characters wrong before, 11.2% after; frozen screens 2.08% to 0.58%). `scripts/check_real_windows.py` checks real windows.
- A picture of a window that ignores display scaling came out shifted and cut, or small with a black area.
- Reading, pressing, typing in and closing windows (Phase 13 tools) failed in the app once the chat model was loaded.
### Added (Phase 10, 2026-12-15 to 18)
- What ULTRON heard waits in the message box for 5 seconds before it is sent, so a misheard word can be put right. Typing or clicking stops the countdown, Enter sends at once, Esc drops it. Typed text is never replaced, and a voice still can't approve anything.
- `scripts/check_my_voice.py` checks the user's own recordings before anything is trained on them.
- Wake word training saves every 250 steps and goes on after a shutdown; `--libritts-only` repeats v1's practice voices.
### Changed
- **"Hey ULTRON" v3 is the wake word in use** (replaces v1). It was trained from random weights with the user's own recordings added, and met all four of its targets.
### Measured
- Wake word v3: the user's kept-back takes 7 of 7 (v1: 0 of 7), none of their kept-back sentences; frozen test 94.3% and 0.19 false wakes per hour.
- Spoken agent commands with chat v8: 55.7% (76.0% typed, 71.0% needed). Phase 10 mark 6 is still missed.
### Fixed (after an independent check of the 34M run, its code and the published numbers, 2026-12-15)
- Training: a save can be cut short at any moment without losing the run (`recover_checkpoint`); a file held open by another program no longer ends it; a bad gradient can no longer reach the weights or the checkpoint; only one copy can train at a time; settings changed in a config count after a resume; `--fresh` keeps the earlier run aside.
- ULTRON-small reads every block of its data once instead of missing 37% of it, and saves every 50 steps. `TRAIN.bat` starts or continues it.
- Wikipedia text keeps the numbers and words inside common templates ("less than 200 m" instead of "less than"), and 10⁹ is no longer 109. The encyclopedia index has to be rebuilt to benefit.
- Corrected numbers in the v7 and v8 reports (v7 looked up 45 questions, not 28) and in the Phase 10, 13, v8 and small plans. No score or pass mark changed.

## [0.12.0] - 2026-12-11 (chat v8 and Phase 13 done)
### Changed
- **Chat v8 is the chat model in use** (replaces v5): computer test 67.6%, agent 76.0%, memory 85.6% (48 of 60 runs), reasoning 82.5%, chat test 87.5%, knowledge v2 50%. Practice had many more wordings for computer commands, more looking up (most of Dolly's answer-from-memory questions left out), and 3 passes instead of 2. Report: `documentation/training_runs/micro_chat_v8.md`.
### Added
- ULTRON-small v1 (33.1M parameters, 1B tokens, from random weights): plan in `documentation/SMALL_V1_PLAN.md`; data mix weighted towards facts, with Simple English Wikipedia (`scripts/export_simplewiki.py`).
- Wake word v2 (more voices, varied tone) was tried and missed its targets; v1 stays. `scripts/record_my_voice.py` records the user's own voice for the next try.

## [0.11.0] - 2026-12-10 (Phase 10: voice)
### Added
- Speech to text (`ultron/voice/speech_to_text/`): Whisper base.en through faster-whisper (MIT), on the CPU. It only writes down what was said.
- ULTRON's voice (`ultron/voice/text_to_speech/`): Piper (GPL-3.0) in its own environment, run as a separate program, with the CC0 voice "joe"; replies are spoken sentence by sentence. Windows' own voices as a fallback.
- "Hey ULTRON" (`ultron/voice/wake_word/`): our own small CNN, trained from random weights on 704 Piper voices (`scripts/make_wake_data.py`, `scripts/train_wake_word.py`).
- Microphone with our own end-of-speech detection; voice session; transcript tidying ("notes dot text" → "notes.txt").
- Window: Talk button, "Listen for Hey ULTRON", "Speak replies", "Stop speaking" (and Esc), a red dot whenever the microphone is on.
- Rules in code, with tests: microphone off until asked, sound never saved, ULTRON ignores the microphone while it speaks, and a spoken "yes" can never answer an approval.
- Frozen tests `config/eval/voice_stt_test_v1.json`, `voice_tts_test_v1.json`, `wake_word_test_v1.json`; `scripts/evaluate_voice.py`; `scripts/evaluate_agent.py --spoken`; `scripts/setup_voice.py` (downloads checked against SHA-256).
- Chat v8 groundwork: more practice wordings for computer commands (with a three-words-in-a-row leak guard), more lookup question shapes, and Dolly's answer-from-memory questions left out (`documentation/CHAT_V8_PLAN.md`).
- 32 tests (449 total).
### Measured
- Speech to text 3.91% WER at 0.124× real time; ULTRON's voice 5.25% read-back WER, first sound in 0.142 s; wake word 95.6% on held-out clips (but 19 of 45 on Windows voices, 1 of 18 on Indian English ones), 0.19 false wakes per hour.
- Spoken agent commands 50.0% vs 65.9% typed: Phase 10 mark 6 missed.

## [0.10.0] - 2026-12-09 (knowledge and Phase 13: using the computer)
### Added
- Offline encyclopedia (`ultron/knowledge/`): Simple English Wikipedia (CC BY-SA 4.0) indexed in SQLite; the `lookup` tool returns the best sentence. Frozen tests `config/eval/knowledge_test_v1.json` and `knowledge_test_v2.json`; `scripts/evaluate_knowledge.py`.
- Loop guard (`ultron/core/inference/chat.py`): a reply that starts repeating the same words is stopped, with a note that ULTRON is not sure.
- Computer tools (`ultron/agents/tools/`): open anything in the Start menu, check the computer (OS, uptime, network, GPU, busiest programs, open windows), is it installed, end a program; read a window, press, type and close in it (`windows.py`, never in password boxes or ULTRON's own window); run PowerShell commands (`commands.py`: a fixed list of look-only commands runs freely, anything else asks first, and some are always refused); install with winget (`installs.py`); user environment variables and Windows services (`settings.py`); coding projects: new, set up, run, test, add a package, open in VS Code, git, local web server (`projects.py`).
- Administrator rights only through Windows' own UAC prompt (`ultron/security/elevation.py`); background jobs with "Stop everything ULTRON started" on the Activity page (`jobs.py`).
- Computer practice made by running the real tools on a stand-in computer, frozen `config/eval/computer_test_v1.json`, `scripts/evaluate_computer.py`, and a real run in a throwaway folder (`scripts/phase13_real_run.py`, 20 of 20 checks).
- Chat models v6 (encyclopedia) and v7 (computer tools). Both missed one pass mark; **v5 stays the default.** Reports: `documentation/training_runs/micro_chat_v6.md`, `micro_chat_v7.md`.
- 81 tests (417 total).
### Fixed
- The encyclopedia read `largest_city = capital` as a city called "capital", and did not read "Germany's" as Germany.
### Measured
- Knowledge: v5 5%, v6 28% (test v1); v7 36% (test v2). The lookup alone: 71 of 100 on test v2.
- Computer test: v6 2.9%, v7 54.3% (needed 60%). Agent test v7 72.6% (v5 65.9%).

## [0.9.0] - 2026-12-09 (Phases 8 and 9: memory and getting things done)
### Added
- Toolbox (`ultron/agents/toolbox.py`): one door for every tool. Files in ULTRON's own folder, to-do list, a fixed list of programs, the computer's state, the calculator, memory, and code in a Windows AppContainer sandbox with no network and no files (`ultron/agents/tools/`).
- Permission levels (`ultron/security/policy.py`): deleting, replacing and closing always ask. One yes is for one action, and no answer means no. Deleted files go to the Recycle Bin.
- Action log (`ultron/security/audit.py`): every action is written down, hash-chained so changes are noticed. If an action can't be logged, it doesn't happen. Secrets are hidden.
- Only what the user said can be remembered (`ultron/memory/grounded.py`).
- Desktop window: "Allow once / Don't allow" box and an Activity page.
- Memory and agent practice, frozen tests `config/eval/memory_test_v1.json` and `agent_test_v1.json`, and `scripts/evaluate_memory.py` and `evaluate_agent.py` (real tools in a throwaway folder).
- Chat model v4 (memory practice; missed its chat pass mark, never the default) and **chat model v5, now the default**. Reports: `documentation/training_runs/micro_chat_v4.md`, `micro_chat_v5.md`.
- Sandbox runtime: Python 3.12.10 embeddable from python.org, signature checked.
- 66 tests (336 total).
### Fixed
- The memory rule refused "my sister's name is Priya" saved as "Your sister is called Priya": "sister's" now counts as "sister", and curly apostrophes are read too.
### Measured
- v3 to v5: agent test 6.1% (v4) to 65.9%; memory 31.5% to 87.1% (48 of 60 complete runs across conversations); reasoning 53.0% to 84.3%; chat test 81.3% to 86.4%. SVAMP 8.2% to 12.2%, GSM8K 1.1% to 2.4%. Facts 0/8 (v4: 3/8).
- Close and delete in wordings never practised: 0 of 35.

## [0.7.0] - 2026-12-09 (Phase 7, and the first desktop window)
### Added
- Calculator: ULTRON asks for it while replying (`ultron.agents.tools`, own parser, exact, no `eval`).
- Reasoning practice and the frozen `config/eval/reasoning_test_v1.json`; `scripts/evaluate_reasoning.py`, also for GSM8K and SVAMP.
- Chat model v3, now the default; `documentation/training_runs/micro_chat_v3.md`.
- Desktop window (`ULTRON.bat`, `scripts/app.py`): chat, memory, training, status.
- Long-term memory store with search, replacement and real deletion (`ultron.memory`); `/memory` and `/forget` in `scripts/chat.py`. The model does not use it by itself yet.
- 106 tests (270 total).
### Measured
- Reasoning test: v2 49/485 (10.1%), v3 257/485 (53.0%). Chat test: 72.6% to 81.3%, all of it from counting. SVAMP 1.4% to 8.2%. GSM8K 0.8% to 1.1%.

## [0.6.1] - 2026-12-09 (Phase 6, round 2)
### Added
- Chat model v2, now the default in `scripts/chat.py`; `documentation/training_runs/micro_chat_v2.md`.
- Practice data: more wordings, mixed conversations, and "You haven't told me … yet." answers.
- Frozen tests `config/eval/chat_test_v1.json` and `chat_test_v2.json`.
- 5 tests (164 total), including checks that test wordings stay out of training.
### Changed
- `evaluate_chat.py` needs `--test` or `--trained-phrasing`; `prepare_chat.py` needs `--out`.
### Fixed
- A blank line no longer quits `scripts/chat.py`.
### Measured
- New test: v1 158/632 (25.0%), v2 459/632 (72.6%). First test: 63.1% to 85.7%. Facts and open questions did not improve; counting in new wordings scores 0/60.

## [0.6.0] - 2026-12-08 (Phase 6)
### Added
- `ultron.core.inference.chat`: chat format, streaming replies and multi-turn sessions. Typed text cannot forge a speaker's turn.
- `ultron.training.instruction_tuning`: Dolly and OASST1 conversations, ULTRON's own generated and automatically marked tasks, and a trainer that learns only from assistant replies.
- `scripts/prepare_chat.py`, `sft.py`, `chat.py` and `evaluate_chat.py` (`--trained-phrasing` separates skill from wording).
- 28 tests (159 total); `documentation/training_runs/micro_chat_v1.md`.
### Measured
- Fixed instruction test: 43/279 (15.4%) before, 176/279 (63.1%) after 1.08 h of chat training. Facts and open questions did not meaningfully improve.

## [0.5.0] - 2026-12-07 (Phase 5)
### Added
- `ultron.training`: licensed dataset registry with resumable downloads, cleaning, exact + MinHash dedup, parallel tokenization to shards, deterministic loader, and a trainer with bf16, gradient accumulation, warmup + cosine LR, per-source validation, exact resume and verified backups.
- `scripts/download_data.py`, `prepare_data.py`, `pretrain.py`, `benchmark_training.py`, and `evaluate_checkpoint.py` (independent check of a trained model).
- Fused AdamW option; the training process opts out of Windows power throttling.
- 16 tests (131 total); `documentation/training_runs/micro_v1.md`.
### Measured
- ULTRON-micro (13.8M params) trained from random weights on 450M tokens in 33.1 h: validation perplexity 14.5 (a random model scores ~8,192).

## [0.4.0] - 2026-12-06 (Phase 4)
### Added
- `ultron.core.language_model`: `ModelConfig` with nano/micro/small/base presets, `UltronLM` decoder-only Transformer with next-token loss and ignore-index, atomic checksummed checkpoints with tokenizer lock, exact training resume and verified backups.
- `ultron.core.inference`: temperature, top-k, top-p, repetition penalty, seeded sampling, KV-cache generation with sliding context window, stop tokens, streaming text.
- `scripts/overfit_check.py` (Phase 4 gate), `scripts/generate.py` (CLI).
- 40 tests (115 total); `documentation/LANGUAGE_MODEL.md`.
### Measured
- Gate: nano (1.38M params) memorised a 138-token paragraph in 160 steps / 3.5 s and reproduced it exactly, before and after reload.

## [0.3.0] - 2026-12-06 (Phase 3)
### Added
- `ultron.core.neural_network`: Linear, Embedding, LayerNorm, RMSNorm, GELU, SiLU, softmax, MLP and SwiGLU feed-forward networks, residual init scaling.
- `ultron.core.transformer`: sinusoidal and rotary (RoPE) positions, step-by-step and fused causal attention, multi-head attention with grouped-query option, KV cache, padding-safe masks, pre-norm Transformer block, LM head with weight tying.
- 38 tests including gradient checks, causality, KV-cache equivalence, padding safety, bf16 and a memorisation test.
- `documentation/COMPONENTS.md`.
### Fixed
- Norms, attention and RoPE no longer downcast float64 inputs to float32 (caught by gradcheck).
### Measured
- Micro-sized stack: ~4,000 tokens/s training (bf16, 16 threads). Fused attention is 2.2× faster than step-by-step.

## [0.2.0] - 2026-12-06 (Phase 2)
### Added
- `ultron.core.tokenizer`: byte-level BPE tokenizer written from scratch: normalizer, pre-tokenizer (digit-by-digit), incremental BPE trainer, encoder/decoder, 10 special tokens with forgery protection, JSON save/load with fingerprint.
- `scripts/build_tokenizer_corpus.py`, `scripts/train_tokenizer.py`, `scripts/evaluate_tokenizer.py`.
- Development vocabularies (4k/8k/16k) trained on Europarl English + CPython stdlib.
- 37 pytest tests; `documentation/TOKENIZER_REPORT.md`.
### Measured
- 8k vocab on held-out text: English 4.39 bytes/token (1.37 tokens/word), code 3.47 bytes/token, exact round-trip everywhere.

## [0.1.0] - 2026-12-06 (Phase 1)
### Added
- `C:\ULTRON_DATA\` data root and two Python 3.12 environments: `cpu` (torch 2.15 CPU) and `dml` (torch-directml for the Radeon 780M). Exact versions are in `config/requirements-*.lock.txt`.
- `scripts/benchmark_hardware.py`: matmul and training-step benchmark covering CPU threads, bf16 autocast, DirectML, and a basic-ops AdamW.
- `config/hardware.yaml`: the selected training backend.
### Measured
- Training backend chosen: CPU, 16 threads, bf16 autocast. micro (14M) trains at 4,958 tokens/s and small (34M) at 1,853 tokens/s.
- DirectML on the 780M trained no faster than CPU fp32 and does not support bf16.

## [0.0.1] - 2026-12-05
### Added
- Hardware inspection report (Ryzen 7 8840HS, Radeon 780M iGPU, 28 GB RAM, no CUDA).
- Architecture design, requirements, development roadmap, progress tracker.
- `ultron` package skeleton (empty modules), `config/paths.yaml`, `.gitignore` for data and checkpoints.
