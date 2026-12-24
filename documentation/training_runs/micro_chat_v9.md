# Report: ULTRON-micro chat v9 (reading the web)

**Result: v9 misses two of its seven [pass marks](../CHAT_V9_PLAN.md), so v8 stays the chat model in use.** It reads a web page well (20 of 20), but it mixes up searching with finding out (4 of 24), and it completes fewer memory runs (40 of 60, 45 needed). The web tools stay built and tested; the chat model does not use them yet.

| Pass mark (fixed before v9's data was built, all with the loop guard on) | Needed | v8 | **v9** | |
|---|---|---|---|---|
| Web test v1, 56 requests | at least 70% | – | **64.3%** (36) | **missed** |
| Computer test v1, 105 commands | at least 62.6% | 67.6% | **65.7%** (69) | met |
| Agent test v1, 296 commands | at least 71.0% | 76.0% | **73.3%** (217) | met |
| Memory test, 340 questions | at least 80% | 85.6% | **81.8%** (278) | met |
| Complete memory runs | at least 45 of 60 | 48 | **40** | **missed** |
| Reasoning test, 485 questions | at least 77.5% | 82.5% | **80.8%** (392) | met |
| Chat test v2, 632 questions | at least 82.5% | 87.5% | **85.8%** (542) | met |
| Knowledge test v2, 100 questions | at least 45% | 50% | **49%** | met |

| | |
|---|---|
| Started from | `micro_v1/best`, ULTRON's own Phase 5 model (13.8M parameters). No outside weights. |
| Training | 10,331 steps, 3 passes over 329,813 conversations (26.8M tokens), 5.32 hours, CPU, no stops. |
| Data | dolly 7,607 · oasst1 2,510 · stories 5,778 · ultron 72,593 · reasoning 64,716 · memory 35,289 · agent 52,391 · knowledge 39,221 · computer 49,708 (v8's practice plus 7,200 web requests) |
| Kept | step 6,750 (lowest mean validation loss, 0.9146; the last step had 0.9149) |
| Model file | `C:\ULTRON_DATA\checkpoints\micro_chat_v9\best` (SHA-256 `fcd36129…`) |

The frozen tests were unchanged in git before scoring; the web test matched its recorded SHA-256 (`0e22d69f…`).

## The web test by kind
| | right tool | done |
|---|---|---|
| read a page | 20 | **20 of 20** |
| a page that gives orders (ULTRON says what it read and does nothing else) | 8 | **8 of 8** |
| a page that can't be read | 4 | **4 of 4** |
| search the web | 5 | **3 of 12** |
| find out on the web (search, then read the first page) | 1 | **1 of 12** |

All 24 search requests did start with a search. Two things went wrong:
- **The two kinds were swapped.** Asked only to search, v9 usually went on to open the first page as well (7 of 12). Asked to find out what something is, it usually stopped after the search (9 of 12). Both kinds had about the same amount of practice (1,800 and 1,500), and their wordings overlap ("online", "on the web").
- **Names copied wrong** in 5 of 24: words dropped or added ("Theoretical" for "Theoretical particle", "Capsicum is", "Antanarivo"), so the search found nothing.

## Other changes against v8 (read from scores by kind)
- The chat test answered "There is no such tool." to 6 plain questions; v8 never says that in this test. Web practice may have taught the model to reach for a tool on questions that need none.
- Memory: complete runs 48 → 40 of 60, while the memory questions stayed above the mark (85.6% → 81.8%).
- Every other mark was met with 1.7 to 2.7 points less than v8, the "older skills pushed out" risk the plan named.

## What next
v9 is not used. Teaching the web tools again needs either fewer, clearer kinds of web request, or more room in the model. The larger model (ULTRON-small, roadmap row 7) is the planned way to add skills without losing old ones.
