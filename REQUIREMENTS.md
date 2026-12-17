# ULTRON Requirements

## 1. Hard rules (non-negotiable)
- R1. The language model is trained from **randomly initialized weights** by this project.
- R2. No OpenAI / Claude / Gemini / other hosted AI APIs. No Ollama. No pretrained LLM weights (GPT, Llama, Qwen, Mistral, or any other) used as ULTRON's brain.
- R3. No third-party AI service generates answers on ULTRON's behalf.
- R4. Every external model or dataset is listed in §4 with its license, and is approved before use.
- R5. No capability claims without reproducible evaluation evidence.
- R6. No bypassing Windows UAC or security controls. No hidden activity. No credential collection.
- R7. Sensitive operations (delete, security changes, installs, external communications, purchases) require explicit user approval.
- R8. Every agent action is written to an audit log that ULTRON cannot modify.

## 2. Functional requirements by phase
| Phase | Requirement summary |
|---|---|
| 1 Environment | Hardware benchmark, Python 3.12 venv, backend selection, data dir outside OneDrive |
| 2 Tokenizer | Byte-level BPE: train, encode, decode, special tokens, save/load, lossless round-trip, eval report |
| 3 Neural network | Embedding, positions (RoPE + sinusoidal), attention, MHA, FFN, norms, residuals, blocks, LM head; each unit-tested |
| 4 Language model | Decoder-only LM, configs nano→base, generation with temperature/top-k/top-p/repetition penalty, KV cache, checkpoints |
| 5 Training | Download, clean, dedup, tokenize, split, train loop, AdamW, cosine LR, grad clip, checkpoints, loss/perplexity logs, reports |
| 6 Instruction tuning | Chat template, SFT with assistant-only loss, multi-turn data; DPO only after SFT works |
| 7 Reasoning | Math/logic/code/planning benchmarks with fixed seeds; no hardcoded answers |
| 8 Memory | SQLite short/long-term memory, CRUD, retrieval (BM25 → optional embeddings), UI visibility |
| 9 Agent | Own framework: intent, plan, tool select/execute, evaluate, recover, report; permission gate; sandbox |
| 10 Voice | Mic input, STT, wake word, TTS, voice commands |
| 11 Vision | Image input/preprocessing, screenshot analysis, OCR, camera, own small detector (research) |
| 12 Interface | PySide6 dark/red control centre: chat, voice, status, memory, agent activity, tasks, training, settings, permissions |
| 13 Computer control | Apps, keyboard/mouse, UI Automation, files, shell, installs, settings, processes, browser, VS Code, git/GitHub, dev servers; three permission modes; legitimate UAC elevation; system awareness |

## 3. Non-functional requirements
- Runs offline. Network is used only for dataset downloads, browsing tasks, and installs you approve.
- Training is resumable after crash, sleep or thermal shutdown.
- Each module is testable on its own (`pytest`). CI-sized tests use the nano model.
- Config-driven: model size, device and paths come from YAML, not code edits.
- Data and checkpoints live outside the OneDrive-synced repo.

## 4. Software dependencies (planned; installed in Phase 1+ only)
| Package | Purpose | AI model? |
|---|---|---|
| Python 3.12 | runtime | no |
| Python 3.12.10 embeddable (python.org, signature checked) in `C:/ULTRON_DATA/sandbox/python` | runs ULTRON's code in a Windows AppContainer, no network, no files | no |
| torch (CPU), torch-directml (optional) | tensor math, autograd | no (framework only) |
| numpy | arrays, token shards | no |
| pyyaml | configs | no |
| pytest | tests | no |
| tqdm / rich | progress & logs | no |
| regex | tokenizer pre-tokenization | no |
| datasets / pyarrow (download helpers only) | fetching licensed datasets | no |
| psutil | system awareness | no |
| pywinauto 0.6.9 + comtypes, pywin32 (installed, Phase 13) | Windows UI control: reading windows, pressing, typing | no |
| playwright | browser automation | no |
| PySide6-Essentials 6.8.3 (LGPL; newer versions clash with Anaconda's C++ runtime) | desktop UI | no |
| fastapi + uvicorn (optional) | local API | no |
| opencv-python-headless (Apache 2.0) | one photo from the camera (Phase 11) | no; download asked for first |
| Windows.Media.Ocr (part of Windows) | reading text in pictures, beside our own reader | text reader, not an LLM; approved 2026-12-18 (D4) |
| faster-whisper 1.2.1 (MIT) + Systran Whisper base.en (MIT) | speech-to-text | open-source speech model; approved 2026-12-09 (D4) |
| piper-tts 1.9.0 (GPL-3.0, own environment, run as a separate program) with voices norman (public domain) / joe (CC0); Windows voices as fallback | text-to-speech | open-source voice model; approved 2026-12-09 (D4) |
| sounddevice, soundfile | microphone, reading audio files | no |

## 5. Datasets (planned; licenses re-checked at download)
| Dataset | License | Use | Status |
|---|---|---|---|
| TinyStories | CDLA-Sharing-1.0 | first pretraining, story requests | used (Phases 5–6; LLM-generated, approved in D2) |
| Wikipedia EN | CC BY-SA 4.0 | pretraining | used (Phase 5) |
| LibriSpeech dev-clean, test-clean | CC BY 4.0 | voice tests, wake-word practice (dev-clean only) | used (Phase 10) |
| Piper voice libritts_r (LibriTTS-R speakers) | CC BY 4.0 | "Hey ULTRON" practice (704 speakers) and test (200 others) | used (Phase 10) |
| Piper voice arctic, the 7 CMU ARCTIC speakers only | CMU license (any use) | "Hey ULTRON" test only | used (Phase 10) |
| Simple English Wikipedia | CC BY-SA 4.0 | offline encyclopedia for the `lookup` tool, and lookup practice | used (knowledge work) |
| FineWeb-Edu sample | ODC-BY | pretraining | used (Phase 5) |
| Permissive code subset | MIT/Apache per file | pretraining | planned |
| Dolly-15k | CC BY-SA 3.0 | SFT | used (Phase 6) |
| OASST1 | Apache-2.0 | SFT | used (Phase 6) |
| GSM8K (test part) | MIT | scoring only | used (Phase 7) |
| SVAMP | MIT | scoring only | used (Phase 7) |
| Our tool-call / command dataset | ours | agent SFT | to build |

Excluded: datasets with non-commercial or unclear licenses, and datasets whose terms forbid training competing models (for example, Alpaca-style data generated under OpenAI's terms).
