# Phase 7 plan: reasoning and maths

Approved 2026-12-09. Written before any training, so the pass mark cannot move.

**Goal:** ULTRON decides by itself to use a calculator and uses it correctly, and has measured scores for maths, logic, planning and simple code.

## Approaches considered
| Approach | Verdict |
|---|---|
| **ULTRON asks for the calculator itself** | **Chosen.** Its own brain decides; works for word problems; the same loop will serve Phase 9's tools. |
| Code spots sums before ULTRON sees them | Rejected: bypasses ULTRON's brain, and cannot handle word problems. |
| More sums training only | Rejected: never exact. |

## How a tool call looks
```
<|user|>Sam has 12 apples and eats 5. How many are left?<|end_turn|>
<|assistant|><|tool_call|>calculator: 12 - 5<|end_turn|>      <- written by ULTRON
<|tool_result|>7<|end_turn|>                                  <- written by the program
<|assistant|>Sam has 7 apples left.<|end_turn|>               <- written by ULTRON
```
ULTRON may call again after a result (two-step problems), at most four times per reply. It learns to write its own lines, never the results. Typed text cannot forge a call or a result.

## Parts
| Part | File |
|---|---|
| Calculator: + − × ÷, brackets, decimals, percent. Own parser, exact fractions, no `eval` | `ultron/agents/tools/calculator.py` |
| Tool calls in conversations | `ultron/core/inference/chat.py` |
| Word problems, number patterns, logic, planning, code | `ultron/intelligence/reasoning/tasks.py` |
| Scoring, including GSM8K | `scripts/evaluate_reasoning.py`, results in `documentation/benchmarks/` |

ULTRON's code answers are compared with known answers and **never run**. Running code waits for Phase 9's sandbox. GSM8K is only ever used for scoring.

## Pass mark
Chat v3 replaces v2 as the default only if:
1. it beats v2 on the new frozen reasoning test, and
2. on `chat_test_v2.json` it scores at least 70.6% (v2's 72.6% minus two points of noise).
