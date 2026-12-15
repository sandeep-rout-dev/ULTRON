# Chat v8 plan: harder training on the weak parts

Written 2026-12-10, before v8's data was built, trained or scored. The user asked for "vigorous training on ULTRON's weak side" after Phase 10.

## The weak parts, from scores already published
| Weak part | Evidence (no test answers were read for this plan) |
|---|---|
| Commands worded in ways it never practised | Computer test v7 54.3%: the right tool was picked for only 69 of 105 commands. Press a button 0/6, git 0/6, is it installed 0/2, install 2/8, check the computer 6/12. |
| Looking things up | Knowledge test v2 36%: it looked up only 45 of 100 questions (corrected on 2026-12-15; first written as 28). The lookup alone answers 71. |
| Older skills fading as practice grows | Chat test v2 fell from 86.4% (v5) to 79.9% (v7): counting 29 → 18 of 30, identity 16 → 13, lists mid-chat 26 → 20. Memory fell from 87.1% to 81.8%. |

## What changes in v8
1. **Many more wordings for every computer command.** Practice wordings so far were 6 to 10 per kind of command, so v7 learned those sentences rather than the request behind them. v8 adds new train-only wordings per kind (at least 15 more for each of the weakest: press, git, is it installed, install, check the computer, open, end a program) and wraps every request in everyday openings and endings ("hey ULTRON,", "quick one:", "for me", "now", "thanks"). The test half of each wording list and agent test v1's held-out phrases stay out, and a new guard test also refuses any new practice wording that shares three words in a row with a test wording of the same kind.
2. **Looking up becomes the only way to answer a fact.** Dolly's open_qa and general_qa conversations (5,933: facts answered from memory, with no text given) are left out, so v8 never practises answering a fact from its own weights. Knowledge practice gets the same everyday openings and more question shapes ("who wrote", "where is", "how many", "what language", ...), each still answered from what the encyclopedia really returned.
3. **More training, from the same start.** Still `micro_v1/best` (our own Phase 5 model), but 3 passes over the data instead of 2, so the older skills get more practice too.

Everything else stays as in v7: the same data sources otherwise, the same tests, the loop guard on.

## Pass mark (the same as v7's, so the two compare directly)
**Chat v8 replaces v5 only if all of these hold** (all scored with the loop guard on):
1. computer test v1 (105 commands, SHA-256 `ee117f99…`): at least 60% done from start to finish
2. agent test v1 at least 60% (v5: 65.9%)
3. memory test at least 80% (v5: 87.1%) and at least 45 of 60 complete runs (v5: 48)
4. reasoning test at least 70% (v5: 84.3%)
5. chat test v2 at least 79.3% (v5: 86.4%)

Knowledge test v2 (`c582e477…`) is reported, not part of the mark; at 50% or more the knowledge weak part counts as fixed. If v8 misses any mark, v5 stays, and v8's scores say which change helped.

## Known risk
A 13.8M-parameter model has little room. More practice of new wordings may again push out older skills; the third pass is meant to pay for that, but it may not be enough.

## Result (2026-12-11)
All five marks met: computer 67.6%, agent 76.0%, memory 85.6% with 48 of 60 complete runs, reasoning 82.5%, chat v2 87.5%. **v8 replaces v5.** Knowledge v2 50.0% (exactly 50 of 100; looked up 71): by this plan's measure the knowledge weak part counts as fixed. Report: [training_runs/micro_chat_v8.md](training_runs/micro_chat_v8.md).

**Where the recipe differed from this plan** (checked 2026-12-15): the new wordings were fewer than the "at least 15" promised for most kinds: press 12, is it installed 14, install 12, open 8, end a program 14; git 40 over four requests, check the computer 22 over six facts. And "never practises answering a fact from its own weights" was too strong: most of Dolly's fact questions are gone, but several hundred short fact-like questions remain in Dolly's other categories and OASST1.
