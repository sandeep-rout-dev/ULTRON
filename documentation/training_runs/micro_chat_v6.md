# Report: ULTRON-micro chat v6 (fixing the weak parts)

**Result: v6 misses one of its five [pass marks](../KNOWLEDGE_PLAN.md), so v5 stays the default chat model.** The knowledge test needed at least 50%; v6 scored 28% (v5: 5%). The other four marks were met, and v6 beat v5 on the agent and memory tests. The loop guard stays either way.

| Pass mark (fixed before any score, all with the loop guard on) | Needed | v5 | v6 | |
|---|---|---|---|---|
| Knowledge test v1, 100 questions | at least 50% | 5% | **28%** | **missed** |
| Agent test v1, 296 commands | at least 60% | 65.9% | **67.9%** (201) | met |
| Memory test, 340 questions | at least 80% | 87.1% | **90.9%** (309) | met |
| Complete memory runs | at least 45 of 60 | 48 | **53** | met |
| Reasoning test, 485 questions | at least 70% | 84.3% | **84.7%** (411) | met |
| Chat test v2, 632 questions | at least 79.3% | 86.4% | **83.5%** (528) | met |

| | |
|---|---|
| Started from | `micro_v1/best`, ULTRON's own Phase 5 model (13.8M parameters). No outside weights. |
| Training | 5,582 steps, 2 passes over 265,048 conversations (21.7M tokens), 4.76 hours, CPU. It stopped once at step 2,000 with no error (most likely ended from outside) and resumed from the saved step-2,000 state. Between 13:22 and 15:13 another program took most of the processor, which slowed it but changed nothing else. |
| Data | dolly 13,216 · oasst1 2,510 · stories 8,659 · ultron 72,643 · reasoning 64,684 · memory 35,289 · agent 52,403 · knowledge 15,644 |
| Kept | step 5,582, the last one (lowest mean validation loss, 0.997; v5 1.129) |
| Model file | `C:\ULTRON_DATA\checkpoints\micro_chat_v6\best` (SHA-256 `a888565a…`) |
| Backup | `C:\ULTRON_DATA\backups\micro_chat_v6\best-20261209-165626` |

All frozen tests matched their recorded SHA-256 before scoring.

## Other scores
| | v5 | v6 |
|---|---|---|
| Chat test v1, 279 questions | 241 | 242 |
| SVAMP, 1,000 word problems | 12.2% | 12.1% |
| GSM8K, 1,319 word problems | 2.4% | 1.2% |
| Computer test v1 (Phase 13 tools, not practised by v6) | – | 2.9% (3/105) |

## Why knowledge missed
- **ULTRON looked things up for only 36 of the 100 questions.** For the rest it answered from its own weights, which know almost nothing: "The capital of Japan is the capital", "A spider has 10 legs". Practice had 15,644 lookup conversations out of 265,048; that was not enough to make looking up the habit for every fact question.
- **When it looked up, it was right 22 times out of 36.** Two of the misses were the encyclopedia's fault, not the model's:
  - Country infoboxes write `largest_city = capital`, meaning the capital is also the largest city. The index turned that into "The largest city of France is capital.", and the lookup then picked that sentence over "The capital of France is Paris." (175 articles had it.)
  - "Germany's" was not read as "Germany", so "What's Germany's capital?" found a song called "What's Your Name".
- Both bugs are fixed (`ultron/knowledge/wikitext.py`, `encyclopedia.py`, with tests) and the index has been rebuilt. They were found by reading v6's wrong answers on the frozen test, so **knowledge test v1 is no longer an unseen measure of the lookup.** A new frozen test, `config/eval/knowledge_test_v2.json` (100 new questions on other subjects, SHA-256 `c582e477…`), was written before any lookup or model saw it. It is the knowledge measure from now on. v1 is still reported, marked as seen.
- With the fixed index, the lookup alone (no model) answers **71 of 100** questions on test v2 and 65 on v1 (was 61). The dev set used for tuning the lookup stays at 25 of 40. So a model that always looks up and copies the answer well could reach about 71% on v2.

## Commands in wordings never practised
The extra practice wordings for closing and deleting barely helped. Close an app: 0 of 15 (v5: 0). Delete a file: 2 of 20 (v5: 0). The test asks with idioms ("Get rid of the Excel window", "I am finished with paint, close it", "Trash summer.md", "The file budget.doc can go"), and v6 maps them to other tools: lookup, finish_task, write_file. Those idioms stay out of practice so the test keeps measuring something real.

## What changes next
Chat v7 (Phase 13) practises the new computer tools, more lookups, and everything v6 practised. Its pass mark is in [PHASE13_PLAN.md](../PHASE13_PLAN.md).
