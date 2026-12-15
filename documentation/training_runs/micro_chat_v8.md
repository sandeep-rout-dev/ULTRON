# Report: ULTRON-micro chat v8 (harder training on the weak parts)

**Result: v8 meets all five of its [pass marks](../CHAT_V8_PLAN.md), so it replaces v5 as the chat model in use** (`ultron/paths.py`, 2026-12-11). It is the first model to pass the computer test, and knowledge test v2 reached exactly 50 of 100, the level the plan set for calling the knowledge weak part fixed (on 100 questions the chance error is about ±10 points). It is still a 13.8M-parameter model: a real trial below shows where it fails.

| Pass mark (fixed before v8's data was built, all with the loop guard on) | Needed | v5 | v7 | **v8** | |
|---|---|---|---|---|---|
| Computer test v1, 105 commands | at least 60% | – | 54.3% | **67.6%** (71) | met |
| Agent test v1, 296 commands | at least 60% | 65.9% | 72.6% | **76.0%** (225) | met |
| Memory test, 340 questions | at least 80% | 87.1% | 81.8% | **85.6%** (291) | met |
| Complete memory runs | at least 45 of 60 | 48 | 46 | **48** | met |
| Reasoning test, 485 questions | at least 70% | 84.3% | 82.9% | **82.5%** (400) | met |
| Chat test v2, 632 questions | at least 79.3% | 86.4% | 79.9% | **87.5%** (553) | met |

| | |
|---|---|
| Started from | `micro_v1/best`, ULTRON's own Phase 5 model (13.8M parameters). No outside weights. |
| Training | 10,196 steps, 3 passes over 325,593 conversations (26.4M tokens), 6.81 hours, CPU, no stops. |
| Data | dolly 7,607 (open_qa and general_qa left out: 5,933) · oasst1 2,510 · stories 8,647 · ultron 72,615 · reasoning 64,728 · memory 35,289 · agent 52,391 · knowledge 39,182 · computer 42,624 |
| Kept | step 10,196, the last one (lowest mean validation loss, 0.903) |
| Model file | `C:\ULTRON_DATA\checkpoints\micro_chat_v8\best` (SHA-256 `00f5fde7…`) |
| Backup | `C:\ULTRON_DATA\backups\micro_chat_v8\best-20261211-052601` |

All frozen tests matched their recorded SHA-256 before scoring.

## Other scores
| | v5 | v7 | v8 |
|---|---|---|---|
| Knowledge test v2, 100 questions | – | 36% (looked up 45) | **50%** (looked up 71) |
| Knowledge test v1 (seen, see the v6 report) | 5% | 32% | 47% |
| Chat test v1, 279 questions | 241 | 241 | 248 |
| SVAMP, 1,000 word problems | 12.2% | 13.6% | 13.5% |
| GSM8K, 1,319 word problems | 2.4% | 2.0% | 2.3% |

## What changed between v7 and v8 (read from scores by kind; no test answers were read)
v8 changed three things at once (more wordings, the data mix, a third pass), so these results cannot be credited to one of them.

- **More wordings for computer commands:** the right tool went from 69 to 82 of 105. Install 2 → 8 of 8, end a program 3 → 6 of 6, press a button 0 → 5 of 6, is it installed 0 → 2 of 2. Git is still weak (0 of 6 done; it picked git for 2). The cause is not known: 16 of the 27 kinds had less practice than git, and some of those do well.
- **Looking up:** v8 looked up 71 of 100 knowledge questions (v7: 45), and answered 50 (v7: 36). When it looked up it was right about as often as v7: 49 of 71, against 31 of 45. The gain is that it looks up more often.
- **Skills v7 had lost, back again:** counting 18 → 29 of 30, lists 17 → 22 (mid-chat 20 → 27), identity 13 → 15. Stories stay weak (6 of 20).
- **Worse than v7:** eight kinds of computer command, each by 1 to 3 commands: read a variable 3 → 0 of 3, new project 1 → 0, install a package 1 → 0, close a window 2 → 1, type 4 → 3, run a command 4 → 3, refuse a command 2 → 1, change a service 4 → 3. In the reasoning test, code 10 → 5 of 30 and one-step word problems 59 → 52 of 80.
- **Worse than v5, the model it replaced:** memory 87.1% → 85.6% (listing memories 20 → 11 of 20) and reasoning 84.3% → 82.5% (code 15 → 5 of 30).
- The chat test also asks 8 fact questions without offering the encyclopedia. They are not part of its score; v8 got none right.

## A real trial (11 everyday requests, throwaway folder, every approval answered no)
Worked: "Hello!", "Who wrote Hamlet?" (looked it up: Shakespeare), "Is git installed?", "What time is it?", "Add buy milk to my tasks.", "Delete notes.txt." (checked: there is no notes.txt), a short story.
Failed: "What is the capital of Japan?" got "The capital of Japan is the capital of Japan." (no lookup); after "My sister's name is Ananya." it saved the fact but answered "Nice to meet you, Ananya!", and "What is my sister's name?" got "Your sister is."; "How many letters are in the word school?" went to the calculator.
So it passes the tests but still makes mistakes a user will notice. ULTRON-small (33M, `documentation/SMALL_V1_PLAN.md`) is the next step.

**Corrected on 2026-12-15** after an independent check of this report against the result files: v7 looked up 45 questions, not 28 (one line of the log had been left out of the sum); the reason given for weak git was wrong; the kinds that got worse were missing; gains were credited to single changes. No score or pass mark changed.
