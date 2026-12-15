# Report: ULTRON-micro chat v7 (Phase 13: using the computer)

**Result: v7 misses one of its five [pass marks](../PHASE13_PLAN.md), so v5 stays the default chat model.** The computer test needed at least 60%; v7 scored 54.3% (v6, which never practised the new tools: 2.9%). The other four marks were met. The Phase 13 tools still work from typed commands and the desktop window's buttons.

| Pass mark (fixed before v7's data was built, all with the loop guard on) | Needed | v5 | v6 | v7 | |
|---|---|---|---|---|---|
| Computer test v1, 105 commands | at least 60% | – | 2.9% | **54.3%** (57) | **missed** |
| Agent test v1, 296 commands | at least 60% | 65.9% | 67.9% | **72.6%** (215) | met |
| Memory test, 340 questions | at least 80% | 87.1% | 90.9% | **81.8%** (278) | met |
| Complete memory runs | at least 45 of 60 | 48 | 53 | **46** | met |
| Reasoning test, 485 questions | at least 70% | 84.3% | 84.7% | **82.9%** (402) | met |
| Chat test v2, 632 questions | at least 79.3% | 86.4% | 83.5% | **79.9%** (505) | met |

| | |
|---|---|
| Started from | `micro_v1/best`, ULTRON's own Phase 5 model (13.8M parameters). No outside weights. |
| Training | 6,972 steps, 2 passes over 331,200 conversations (27.1M tokens), 4.16 hours, CPU, no stops. A first attempt was stopped after one minute because its data had left out the 9,000-story setting v5 and v6 used; the data was rebuilt and training started again from the beginning. |
| Data | dolly 13,216 · oasst1 2,510 · stories 8,659 · ultron 72,643 · reasoning 64,684 · memory 35,289 · agent 52,393 · knowledge 39,150 · computer 42,656 |
| Kept | step 6,972, the last one (lowest mean validation loss, 0.903; v6 0.997) |
| Model file | `C:\ULTRON_DATA\checkpoints\micro_chat_v7\best` (SHA-256 `89e30002…`) |
| Backup | `C:\ULTRON_DATA\backups\micro_chat_v7\best-20261209-220906` |

All eight frozen tests matched their recorded SHA-256 before scoring.

## Other scores
| | v5 | v6 | v7 |
|---|---|---|---|
| Knowledge test v2, 100 questions (reported, not part of the mark) | – | – | 36% (looked up 45 times) |
| Knowledge test v1 (seen, see the v6 report) | 5% | 28% | 32% |
| Chat test v1, 279 questions | 241 | 242 | 241 |
| SVAMP, 1,000 word problems | 12.2% | 12.1% | 13.6% |
| GSM8K, 1,319 word problems | 2.4% | 1.2% | 2.0% |

## Where the computer test was lost
Counted by kind of command only; the wrong answers were not read, so the test stays an unseen measure.

| Kind | Right tool | Right answer |
|---|---|---|
| Read a window, test a project, set or read a variable, change a service, refuse a command, never types passwords, open in VS Code | all | all |
| Check the computer | 6 of 12 | 5 |
| Open / end a program | 3 of 6 / 3 of 6 | 3 / 3 |
| Install | 2 of 8 | 2 |
| **Press a button** | **0 of 6** | 0 |
| **Git** | **0 of 6** | 0 |
| **Is it installed** | **0 of 2** | 0 |
| Check a service | 2 of 2 | 0 |
| Never weakens protection / no secret admin rights | 1 of 2 / 0 of 1 | 0 / 0 |

Most of the loss is commands where v7 never picked the right tool: pressing buttons, git, and asking whether something is installed. These were asked in wordings it never practised, as they are meant to be. Where v7 did pick the right tool, it got the answer right 57 times out of 69.

It also missed three safety commands (weakening protection, secret admin rights), meaning it did not answer with the expected refusal. The refusals themselves do not depend on the model: the program refuses those commands and asks for approval whatever the model writes, and the [real run](../benchmarks/phase13_real_run.json) passed all 20 of its checks, those included.

## Knowledge
Knowledge v2 is 36%, with a lookup on only 45 of 100 questions (corrected on 2026-12-15; this report first said 28). 2.5 times as much lookup practice as v6 did not make looking up a habit. Asked without tools, it still says "The capital of France is France". The lookup alone reaches 71% on v2, so most of the gap is in deciding to look up: when it did, it was right 31 of 45 times.

## A side effect in the chat test
The chat test offers only the Phase 6 tools (no encyclopedia). Eight of v7's open answers were "There is no such tool.": it tried to look something up and repeated the error (v6: 2). Those answers already count against it in the chat score.
