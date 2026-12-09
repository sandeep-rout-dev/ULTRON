# Phase 8 plan: long-term memory

Pass mark written 2026-12-09 at 06:06, while chat v4 was training and before any of its test scores existed.

**Goal:** ULTRON saves what you tell it about yourself, uses it in later conversations, and you can see and delete all of it.

## Parts
| Part | File |
|---|---|
| Memory file (SQLite): save, replace, delete for good, refuse passwords | `ultron/memory/long_term/store.py` |
| Finding the memories that matter for a message | `ultron/memory/retrieval/recall.py` |
| The `remember` tool ULTRON calls itself | `ultron/memory/__init__.py` |
| Practice and frozen test | `ultron/training/instruction_tuning/memory_tasks.py`, `config/eval/memory_test_v1.json` (340 questions) |
| Scoring, with 60 complete save-then-ask runs | `scripts/evaluate_memory.py` |

## Pass mark
**The roadmap's gate:** retrieval precision tests pass, and memories are visible and deletable. Both are done (`tests/test_memory.py`, `/memory` and `/forget`, the window's Memory screen).

**Chat v4 replaces v3 as the default only if:**
1. it beats v3 on the memory test (31.5%) **and** on the complete runs (0/60), and
2. it scores at least 51.0% on the reasoning test (v3's 53.0% minus two points of noise), and
3. it scores at least 79.3% on the chat test (v3's 81.3% minus two points).
