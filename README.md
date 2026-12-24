# ULTRON

An independent AI system built from the ground up. It has its own tokenizer, its own Transformer, its own training pipeline, and weights trained from random initialization. Around that model sit a memory system, an agent framework and a Windows desktop control centre.

> **Status:** Phases 1–9 complete (625 tests), plus a first desktop window. Phase 10 (voice) meets 6 of its 7 pass marks: you can talk to ULTRON and it talks back, offline ([report](documentation/PHASE10_PLAN.md#result-2026-12-10)); spoken commands still lose words that typed ones keep (62.2% against 76.0% typed), so what ULTRON heard waits a moment in the message box for you to correct. "Hey ULTRON" is trained on the user's own voice. Phase 11 (vision) meets its pass marks: a Vision page reads the text in windows and pictures with ULTRON's own text reader, trained from random weights. It gets 0.12% of characters wrong on the frozen screen test and 0.33% on 96 real windows it had never seen, against 5.07% and 5.02% for the reader built into Windows; a second network of our own names 10 everyday things in photos, right for 80.1% of 1,000 test photos ([plan and results](documentation/PHASE11_PLAN.md)). Phase 13 (using the computer) is done: chat v8, now the model in use, passed every mark, including 67.6% on the computer test and 50% on knowledge questions by looking them up ([v8 report](documentation/training_runs/micro_chat_v8.md)). A bigger base model, ULTRON-small (33M parameters, 1B tokens), is prepared and will be trained after Phase 10. ULTRON-micro (13.8M parameters) was trained from random weights on 450M tokens, then taught to chat, reason a little, remember what you tell it, and use tools: files in its own folder, a to-do list, a fixed list of programs, a calculator and a sandbox for code. Deleting, replacing and closing always ask you first, and every action is logged. It is not reliable for facts, open questions, longer word problems or commands worded in ways it never practised. See the [pretraining report](documentation/training_runs/micro_v1.md), [latest chat report](documentation/training_runs/micro_chat_v8.md) and [PROGRESS.md](PROGRESS.md).

## What makes it ULTRON's own
- No hosted AI APIs (OpenAI, Claude, Gemini…), no Ollama, no pretrained LLM weights.
- PyTorch is used only as a tensor/autograd library. Every model component is written in this repo.
- Each external model (speech, OCR) and dataset is listed with its license in [REQUIREMENTS.md](REQUIREMENTS.md).

## Chat with it
Double-click `ULTRON.bat`.

![ULTRON's chat window](documentation/images/app_chat.png)

Or in a terminal:
```
C:/ULTRON_DATA/envs/cpu/Scripts/python.exe scripts/chat.py
```
`/new` starts a new conversation, `/memory` and `/forget` manage what ULTRON remembers, and `/quit` leaves.

## Documents
- [ARCHITECTURE.md](ARCHITECTURE.md): system design, model, training, agent, security
- [DEVELOPMENT_ROADMAP.md](DEVELOPMENT_ROADMAP.md): phases and gates
- [REQUIREMENTS.md](REQUIREMENTS.md): rules, functional requirements, dependencies, datasets
- [PROGRESS.md](PROGRESS.md): status and open decisions
- [CHANGELOG.md](CHANGELOG.md)
- [documentation/HARDWARE_REPORT.md](documentation/HARDWARE_REPORT.md): hardware, model sizing, storage
- [documentation/TOKENIZER_REPORT.md](documentation/TOKENIZER_REPORT.md), [documentation/COMPONENTS.md](documentation/COMPONENTS.md), [documentation/LANGUAGE_MODEL.md](documentation/LANGUAGE_MODEL.md): phase reports

## Layout
`ultron/` is the Python package (core model, training, memory, agents, voice, vision, interface, security). `config/` holds YAML configs, `scripts/` CLI entry points, `tests/` pytest, and `documentation/` reports.

Datasets and checkpoints live in `C:\ULTRON_DATA\`, outside this OneDrive-synced repo.
