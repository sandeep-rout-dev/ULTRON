# Phase 6 report, round 2: ULTRON-micro chat v2

**Result:** better practice data, same model size. On a new fixed test of 632 questions, v2 scores **72.6%** against v1's **25.0%**. On round 1's test it scores **85.7%** against 63.1%. It now handles requests in the middle of a chat and says when you have not told it something. Facts and real questions did not improve.

| | |
|---|---|
| Started from | `micro_v1/best`, ULTRON's own Phase 5 model (13.8M parameters), not from chat v1. No outside weights. |
| Training | 2,876 steps, 3 passes over 95,941 conversations, 1.77 hours, CPU |
| Validation loss | 3.304 → **1.880** (mean of four sources; not comparable with v1's 1.867, the data differs) |
| Model file | `C:\ULTRON_DATA\checkpoints\micro_chat_v2\best` (SHA-256 `53ed6fdb…`) |
| Backup | `C:\ULTRON_DATA\backups\micro_chat_v2\best-20261208-230827` (same SHA-256) |

## What changed in the practice data
- More wordings per skill (usually 10 or more, up from 3–8).
- 12,000 conversations that mix several requests.
- A new skill: "You haven't told me … yet."
- More subtraction, more reading questions, and lists in a fixed order so items do not repeat.

Sources: ULTRON's own tasks 74,438, Dolly 13,216, TinyStories 5,777, OASST1 2,510. Licenses are as in [round 1](micro_chat_v1.md).

## Scores on the new test (the gate)
Unseen content **and** unseen wording. "Mid-chat" asks the same questions after three unrelated exchanges.

| Skill | v1 fresh | v2 fresh | v1 mid-chat | v2 mid-chat |
|---|---|---|---|---|
| Remember what I said | 16/30 | **30/30** | 10/30 | **28/30** |
| Say "you haven't told me" | 1/30 | **30/30** | 1/30 | **30/30** |
| Repeat these words | 13/30 | **30/30** | 9/30 | **30/30** |
| Which number is bigger or smaller | 0/30 | **26/30** | 0/30 | **28/30** |
| Pick a word from a list | 5/30 | **25/30** | 1/30 | **22/30** |
| Read two sentences, answer a question | 22/30 | 23/30 | 14/30 | **20/30** |
| Sums | 13/30 | **22/30** | 5/30 | **22/30** |
| Identity and small talk | 15/26 | **21/26** | 13/26 | **20/26** |
| Name N things | 2/30 | **15/30** | 0/30 | **15/30** |
| Story about a given thing | 16/20 | 11/20 | 1/20 | **11/20** |
| Count from A to B | 1/30 | **0/30** | 0/30 | **0/30** |
| **Total** | 104/316 (32.9%) | **233/316 (73.7%)** | 54/316 (17.1%) | **226/316 (71.5%)** |

Overall: v1 158/632 (25.0%), v2 459/632 (72.6%). On unseen content in familiar wording, v2 scores 1000/1100 (90.9%).

Full answers: [v1 on this test](micro_chat_v2_before.json), [v2](micro_chat_v2_after.json), [v2 on round 1's test](micro_chat_v2_on_v1_test.json), [v2, familiar wording](micro_chat_v2_trained_phrasing.json).

## How far to trust these numbers
- **The test is harsh on v1.** v1 was never taught "you haven't told me" or some of the list categories. Without the "you haven't told me" questions: v1 27.3%, v2 69.8%.
- **Round 1's test flatters v2.** Its failures were studied while designing v2, though its wordings and content were kept out of training.
- **Few wordings.** Most skills have only two or three test wordings, so one misunderstood wording moves a score a lot. Count 0/60 and Name N things 15/30 are both this effect.
- **Few unseen memory values**, so the memory score partly reflects familiar answers.
- **Story marking is crude:** at least 40 words, with the subject mentioned twice.

## Sums
Asked as "What is A + B?". "Held out" sums were kept out of training. One-off check, saved in [micro_chat_v2_sums.json](micro_chat_v2_sums.json) (named "unseen" there).

| | v1 | v2 |
|---|---|---|
| Held-out additions | 155/200 | **169/200** |
| Held-out subtractions | 123/200 | **175/200** |
| A number minus itself (0–99) | 67/100 | **43/100 (worse)** |

## Weaknesses found
1. **New wording still breaks some skills.** "Count from 6 to 8" works. "Show me every number from 6 until 8" gives "6 + 8 = 14".
2. **Two facts in one message.** After "my name is Sam and I live in Delhi" it remembers Sam, then says you haven't told it where you live.
3. **Stories often ignore the subject**, and asking fresh got worse (16/20 → 11/20, a small sample).
4. **"4 − 4 = 1".** See the table above.
5. **Real questions.** On 40 unseen Dolly questions, 22 answers get stuck repeating (20 for v1) and 24 finish (24 for v1).
6. **Facts.** 3/8 (2/8 for v1). All three correct answers (Paris, Washington, 1945) were in the training conversations, so this is recall, not general knowledge.

## Cost: some plain-text ability was lost
| Validation loss | Phase 5 model | Chat v1 | Chat v2 |
|---|---|---|---|
| TinyStories | 1.411 | 1.744 | 1.768 |
| FineWeb-Edu | 3.473 | 3.930 | 4.001 |
| Wikipedia | 3.139 | 3.678 | 3.758 |
| **Mean** | **2.674** | **3.118** | **3.176** |

Slightly more than round 1. The Phase 5 model is unchanged. Details: [micro_chat_v2_forgetting.json](micro_chat_v2_forgetting.json).

## Next step
**Recommended: Phase 7 (reasoning and maths), starting with a calculator tool.** Code can do sums exactly, which is better than training for them. Facts and open questions need a larger model or a way to look things up, not another round of this training.

## Reproduce
```
python scripts/prepare_chat.py --out C:/ULTRON_DATA/shards/chat_v2
python scripts/sft.py config/train/micro_chat_v2.yaml
python scripts/evaluate_chat.py --checkpoint C:/ULTRON_DATA/checkpoints/micro_chat_v2/best --test config/eval/chat_test_v2.json --out documentation/training_runs/micro_chat_v2_after.json
python scripts/evaluate_chat.py --checkpoint C:/ULTRON_DATA/checkpoints/micro_chat_v2/best --test config/eval/chat_test_v1.json --out documentation/training_runs/micro_chat_v2_on_v1_test.json
python scripts/evaluate_chat.py --checkpoint C:/ULTRON_DATA/checkpoints/micro_chat_v2/best --trained-phrasing --per-task 100 --out documentation/training_runs/micro_chat_v2_trained_phrasing.json
python scripts/evaluate_checkpoint.py --checkpoint C:/ULTRON_DATA/checkpoints/micro_chat_v2/best --data C:/ULTRON_DATA/shards/micro_v1_450m --out documentation/training_runs/micro_chat_v2_forgetting.json
```
