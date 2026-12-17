# ULTRON Architecture

Status: **design draft, awaiting approval** (2026-12-05). No code has been written or trained yet.

## 1. Guiding principles

1. **Our own brain.** The language model is trained from random initialization by us. No pretrained LLM weights, no hosted AI APIs, no Ollama.
2. **Honest scale.** The model is sized to the hardware we have (see §8). Claims about capability come only from measured benchmarks.
3. **The brain decides; tools do.** The neural model interprets the request and chooses actions. Deterministic, tested tools carry those actions out: file operations, PowerShell, browser automation, UI Automation. This is how reliable agents are built. It is not "faking intelligence", because the tools never decide what to do.
4. **Memory lives outside the weights.** Memory is a SQLite store with retrieval, injected into the model's context.
5. **Permissions sit in front of every action.** Every tool call passes through the permission gate and is written to the audit log. Elevation only ever happens through the real Windows UAC prompt.
6. **Modular and scalable.** The same model code scales from a 1M-parameter debug model to a 100M+ model trained on rented GPUs, with only the config changed.

## 2. System overview

```
                    ┌──────────────────────────── interface (PySide6) ───────────────────────────┐
                    │ chat · voice · system status · memory · agent activity · training · perms │
                    └───────────────┬───────────────────────────────────────────────▲───────────┘
                                    │ user text / speech                              │ events
                     voice/ (STT, wake word, TTS)                                     │
                                    ▼                                                 │
┌─────────────── ULTRON runtime ───────────────────────────────────────────────────────┴────────┐
│                                                                                              │
│  memory/  ──retrieve──►  context builder  ──prompt──►  core/inference (ULTRON LM, our weights) │
│     ▲                                                        │                               │
│     └──────────── write/update ◄───────────── response ◄────┤                               │
│                                                              ▼                               │
│                            agents/intent  (ULTRON LM fine-tuned to emit structured actions)  │
│                                                              ▼                               │
│                            agents/orchestrator: plan → step → observe → evaluate → retry     │
│                                                              ▼                               │
│                            security/: permission gate (NORMAL / PRIVILEGED / HIGH-IMPACT)    │
│                                                              ▼                               │
│        agents/tools: filesystem · shell(PowerShell/cmd) · sandboxed python · process          │
│                      agents/browser · agents/computer_control (UIA, keyboard, mouse)         │
│                      system_awareness · vision/screen_analysis                               │
│                                                              ▼                               │
│                            security/audit log (append-only, every action)                    │
└──────────────────────────────────────────────────────────────────────────────────────────────┘
                     training/  (offline: data → tokenizer → pretrain → SFT → eval → checkpoints)
```

## 3. Package layout

Everything lives in one Python package, `ultron`. Top-level module names such as `core`, `memory` and `security` are common and would collide with other installed packages, so they sit under `ultron/` instead of at the repo root as the original brief suggested.

```
ULTRON/
├── ultron/
│   ├── core/
│   │   ├── tokenizer/        byte-level BPE: trainer, encoder/decoder, special tokens, save/load
│   │   ├── neural_network/   Embedding, RMSNorm/LayerNorm, Linear init, FFN (SwiGLU), dropout
│   │   ├── transformer/      attention, multi-head attention, RoPE / sinusoidal positions, block
│   │   ├── language_model/   UltronLM (decoder-only), LM head, configs (nano/micro/small/base)
│   │   └── inference/        KV-cache generation, temperature, top-k, top-p, repetition penalty
│   ├── training/
│   │   ├── datasets/         downloaders + license manifest
│   │   ├── preprocessing/    cleaning, dedup (exact + MinHash), tokenize → uint16 .bin shards
│   │   ├── trainer/          loop, AdamW, cosine LR + warmup, grad clip, grad accumulation, ckpt
│   │   └── evaluation/       val loss, perplexity, benchmark harness, report generation
│   ├── intelligence/
│   │   ├── instruction_tuning/  chat template, SFT loss masking, dialogue data builders
│   │   ├── reasoning/        math/logic/code eval sets, scratchpad training experiments
│   │   └── planning/         plan-format training data, plan evaluator
│   ├── memory/
│   │   ├── short_term/       rolling conversation window, summarization
│   │   ├── long_term/        SQLite store: facts, preferences, episodes; CRUD
│   │   └── retrieval/        BM25 keyword retrieval → optional embeddings from our own model
│   ├── agents/
│   │   ├── intent/           LM → structured action JSON (constrained decoding)
│   │   ├── orchestrator/     task graph, step loop, error recovery, final report
│   │   ├── tools/            tool registry + typed tools (fs, shell, python sandbox, process, git)
│   │   ├── browser/          Playwright automation
│   │   └── computer_control/ Windows UI Automation tree, keyboard/mouse, app launch/close
│   ├── system_awareness/     hardware, storage, processes, network, installed software, logs
│   ├── voice/                speech_to_text, text_to_speech, wake_word
│   ├── vision/               image_processing, screen_analysis (screenshot + OCR + UIA fusion)
│   ├── interface/            PySide6 desktop app
│   └── security/             permission modes, policy rules, UAC elevation broker, audit log
├── config/                   YAML model/training/runtime configs, paths
├── scripts/                  CLI entry points (train_tokenizer, pretrain, sft, eval, chat)
├── tests/                    pytest suite
├── documentation/            reports: hardware, tokenizer eval, training runs, benchmarks
└── main.py                   launches the desktop app
```

**Large artifacts stay outside the repo.** This repo is in a OneDrive-synced folder. Datasets, token shards and checkpoints (tens of GB) go to `C:\ULTRON_DATA\` (configurable in `config/paths.yaml`) and are git-ignored. Checkpoint backups are a deliberate copy step, not a side effect of OneDrive sync.

## 4. The language model

### 4.1 Tokenizer: byte-level BPE, written by us
- It starts from the 256 byte values, so any input (code, Unicode, emoji) round-trips losslessly with no `<unk>`.
- Pre-tokenization splits text on a regex (letters, digits, whitespace runs, punctuation) so merges never cross word boundaries. Digits are split one at a time, which helps arithmetic.
- Merges are learned on a data sample. Vocab sizes are 4k (nano), 8k (micro), 16k (small) and 32k (base).
- Special tokens: `<|pad|> <|bos|> <|eos|> <|system|> <|user|> <|assistant|> <|tool_call|> <|tool_result|> <|memory|> <|end_turn|>`.
- The tokenizer is saved as JSON (vocab + merges + specials) and versioned with its hash, which every checkpoint records.
- Evaluation (Phase 2): round-trip exactness, compression ratio (bytes/token) on English, numbers, punctuation and code, and a vocab-utilisation histogram.

### 4.2 Network: decoder-only Transformer
Each component is implemented by hand in PyTorch, using only `nn.Parameter` and tensor ops. We do not use `nn.Transformer` or `nn.MultiheadAttention`.

| Component | Choice | Why |
|---|---|---|
| Token embedding | learned `V×d`, tied with LM head | saves params; standard in small LMs |
| Positions | RoPE (sinusoidal absolute also implemented for comparison) | better length behaviour, no extra params |
| Normalisation | pre-norm RMSNorm (LayerNorm also implemented) | more stable training at small scale |
| Attention | causal multi-head self-attention, our own masked softmax; optional `scaled_dot_product_attention` fast path toggled by config | readable reference + fast path; outputs tested for equality |
| FFN | SwiGLU, hidden ≈ 8/3·d | better quality per FLOP than GELU MLP |
| Residuals | `x + Attn(Norm(x))`, `x + FFN(Norm(x))` | pre-norm residual stream |
| Init | normal(0, 0.02), output projections scaled by 1/√(2L) | GPT-2 style stable init |
| Head | final RMSNorm → tied linear → logits | next-token prediction |

### 4.3 Model ladder

| Config | Layers | d_model | Heads | Context | Vocab | Params | Purpose |
|---|---|---|---|---|---|---|---|
| nano | 4 | 128 | 4 | 256 | 4k | ~1.3M | pipeline debugging, overfit tests, CI |
| micro | 6 | 384 | 6 | 512 | 8k | ~14M | first real model, trained on this laptop |
| small | 8 | 512 | 8 | 1024 | 16k | ~34M | upper bound for local training (days) |
| base | 12 | 768 | 12 | 1024 | 32k | ~110M | needs rented GPU time (see §8) |

### 4.4 Inference engine
- KV cache for O(1)-per-token decoding.
- Sampling: temperature, top-k, top-p (nucleus), repetition penalty, max tokens, stop sequences.
- **Constrained decoding** for tool calls: a JSON grammar mask makes the agent's action output syntactically valid. This only restricts the format of what our model generates. It never generates content on the model's behalf.
- Checkpoints are `safetensors`-style state dicts plus `config.json`, tokenizer hash, training step, metrics and git commit.

## 5. Training pipeline

```
download (licensed) → clean → dedup (exact hash + MinHash near-dup) → train tokenizer on sample
  → tokenize to uint16 shards → train/val split → pretrain → eval → SFT → eval → release checkpoint
```

- Optimiser: AdamW (β=0.9/0.95, wd=0.1 on matrices only), cosine LR with linear warmup, grad clip 1.0, gradient accumulation to reach the target batch size in tokens.
- Mixed precision: bf16 autocast where the backend supports it. fp32 on CPU otherwise.
- Logging: JSONL per step (loss, lr, grad-norm, tokens/s), eval every N steps (val loss, perplexity, fixed sample generations), plotted into the training dashboard.
- Checkpoint policy: `latest`, `best-val` and every-N milestones. A resumable state includes optimiser + RNG + data cursor. `scripts/backup_checkpoint.py` copies a chosen checkpoint to a backup location.

### Candidate datasets (licenses to be re-verified at download time)
| Stage | Dataset | License | Notes |
|---|---|---|---|
| Pretrain (start) | TinyStories | CDLA-Sharing-1.0 | proven to teach small models fluent English. It was generated by GPT-3.5/4, see decision D2 |
| Pretrain | Wikipedia (EN) dump | CC BY-SA 4.0 | factual prose |
| Pretrain | FineWeb-Edu (sample shards) | ODC-BY | high-quality educational web text |
| Pretrain (code) | permissively licensed code subset (e.g. The Stack v2 smol, MIT/Apache files only) | per-file permissive | code understanding |
| SFT | Dolly-15k | CC BY-SA 3.0 | human-written instructions |
| SFT | OpenAssistant OASST1 | Apache-2.0 | human multi-turn dialogue |
| SFT (agent) | **our own** tool-call dataset, written from templates + hand-checked | ours | maps commands → actions |
| Eval | GSM8K | MIT | math reasoning |
| Eval | our own logic/planning/command suites | ours | reproducible, versioned |

## 6. Instruction following, reasoning, memory

- **SFT** uses a chat template built from our special tokens. Loss is computed on assistant tokens only. It starts from our own pretrained checkpoint.
- **Preference optimisation** (DPO) comes later, and only after SFT works. Preference pairs come from our own model's samples, ranked by you or by automatic checks (tests pass, JSON valid).
- **Reasoning** is measured, never hardcoded. Fixed benchmark suites run with fixed seeds and their results are recorded in `documentation/benchmarks/`. Experiments include scratchpad training (writing intermediate steps), verifier-based rejection sampling for math and code, and tool use (a calculator or the Python sandbox), so the model can offload arithmetic it cannot do internally.
- **Memory** (SQLite):
  - `conversations(id, started_at, title)`, `messages(id, conv_id, role, text, ts)`
  - `memories(id, kind[fact|preference|episode|task], text, importance, created, last_used, source_msg)`
  - retrieval: SQLite FTS5 / BM25 first; later, embeddings from our own model's hidden states with cosine search
  - create / read / update / delete, all exposed in the memory dashboard. Nothing is stored silently: new long-term memories appear in the UI and can be deleted.

## 7. Agent and Windows computer control (Phase 9 + Phase 13)

### 7.1 Loop
```
understand (LM → intent JSON) → plan (LM → ordered steps) → for each step:
   select tool → permission gate → execute → observe result → evaluate (success? error?)
   → on error: retry with error text in context (bounded) / re-plan / ask user
→ final report (what was done, files changed, commands run)
```
Task state is persisted in SQLite, so a long task survives a restart and can be resumed.

### 7.2 Tool preference order
The agent picks the most reliable interface that can do the job:
1. **Direct API / library** (Python `pathlib`, `psutil`, `winreg`, `git`, package managers)
2. **Command line** (PowerShell / cmd, `winget`, `npm`, `pip`, `code` CLI, `gh`)
3. **Accessibility tree** (Windows UI Automation via `pywinauto`/`uiautomation`: read controls by name, invoke them)
4. **Browser automation** (Playwright) for web pages
5. **Screenshot + OCR + mouse/keyboard**, used only as a last resort

### 7.3 Permission modes
| Mode | Examples | Gate |
|---|---|---|
| NORMAL | open apps, read files, create files/folders in approved roots, write code, run code in the sandbox, read system info | runs; logged |
| PRIVILEGED | system-wide installs, services, machine env vars, firewall rules, admin PowerShell | user approval in ULTRON's UI, **then** the genuine Windows UAC prompt (`Start-Process -Verb RunAs` via a small elevation broker). ULTRON never suppresses or auto-accepts UAC. |
| HIGH-IMPACT | delete/overwrite important data, format drives, change security settings or account permissions, send messages, purchases | explicit per-action confirmation that shows exactly what will happen; never batched approval |

- The policy is a rule table that classifies each tool call by tool, arguments, path and command. For example, a `Remove-Item` under `C:\Users\…\Documents` is HIGH-IMPACT. An unknown shell command defaults to PRIVILEGED until it is classified.
- Deletions go to the Recycle Bin by default.
- **Sandbox:** generated programs run as a separate process inside a per-task working directory, with a timeout, resource limits (Windows Job Object: memory and CPU time) and a restricted environment. Network access is off by default and enabled per task.
- **Audit log:** an append-only JSONL plus SQLite table recording timestamp, task, tool, arguments, permission mode, approval, result and files changed. Shown in the Agent Activity panel. ULTRON cannot disable or edit it.
- **Out of scope:** UAC bypasses, disabling Defender or other protections, credential harvesting, hidden activity. The existing EDITH project's v3.3.0 ("admin commands without UAC prompts") is not a pattern ULTRON will copy.

### 7.4 What "build anything I request" means here
The project-building workflow (plan → scaffold → write → install → run → debug → test) is an agent capability. **Its quality depends almost entirely on the model's coding ability.** A 14M–110M model trained from scratch will not write a working full-stack e-commerce site. Models that can do that are thousands of times larger and trained on trillions of tokens. The realistic path:
- **Near term:** our model handles intent recognition and planning over a growing library of tested **project templates and procedures** (React app, FastAPI service, Python CLI, etc.). Deterministic tools create, install, run and test. The model fills in variable parts and reads errors.
- **Longer term:** scale the model and its code training data (§8) and measure code-generation benchmarks. Free-form code writing becomes trustworthy only when the benchmark numbers say so.

Templates are reusable tools, the way a human developer uses `npm create vite`. They are not hardcoded answers to questions.

## 8. Voice and vision
- **Speech-to-text:** an open-source speech model is allowed by the brief, for example whisper.cpp / faster-whisper small, running locally. It only transcribes and never reasons. Training our own small STT model is a later research task.
- **Wake word:** a small model we train on our own recordings of "ULTRON" (MFCC + tiny CNN). This is very feasible on this laptop.
- **Text-to-speech:** an open-source local TTS engine (e.g. Piper) or Windows SAPI voices.
- **Vision:** screen understanding relies first on UI Automation, then on reading the text in a picture: our own reader trained from random weights, and the one built into Windows (decided 2026-12-18). Object detection: we train our own small CNN detector on a licensed dataset as a research track. Any open-source vision model we adopt will be named in `REQUIREMENTS.md` and approved by you first. Nothing gets substituted silently.

## 9. Hardware reality and scaling path
See `documentation/HARDWARE_REPORT.md` for measurements and estimates. In summary:
- This laptop can train **nano and micro in hours** and **small in days**. Base (~110M) would take weeks to months locally.
- Scaling beyond small requires rented GPU time. The same code runs on CUDA, so moving to a cloud GPU is a config change. It needs your approval because it costs money.
- Expect micro/small to produce fluent simple English, follow narrow trained instruction formats, and map common commands to tools. Do **not** expect open-ended GPT/Claude-level reasoning or coding at these sizes.

## 10. Open decisions (need your input)
- **D1. Compute backend:** CPU only, or also try the Radeon 780M via DirectML. Phase 1 benchmarks both.
- **D2. Synthetic data from other LLMs** (TinyStories was written by GPT-3.5/4). Training on it does not put a foreign model "inside" ULTRON, but it is a form of distillation. Allow, or human-written data only?
- **D3. Cloud GPU budget** for the base model: none / later / amount.
- **D4. Open-source speech models** (Whisper-family STT, Piper TTS). **Speech part decided 2026-12-09:** the user chose Phase 10 with Whisper-family speech-to-text and Piper text-to-speech. The wake word stays our own model. Reading text in pictures (Phase 11) was decided 2026-12-18: our own reader plus the one built into Windows, no Tesseract. See `documentation/PHASE10_PLAN.md` and `PHASE11_PLAN.md`.
