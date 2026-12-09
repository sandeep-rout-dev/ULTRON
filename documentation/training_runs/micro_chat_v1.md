# Phase 6 report: ULTRON-micro chat v1

> Replaced by [chat v2](micro_chat_v2.md).

**Result:** ULTRON now holds a simple conversation. On a fixed test of 279 unseen questions it went from **15.4% to 63.1%** correct. It knows who it is, follows short instructions and remembers what you said earlier in the chat. It still cannot be trusted for facts, real questions or sums, and unfamiliar wording often confuses it.

| | |
|---|---|
| Started from | `micro_v1/best`, ULTRON's own Phase 5 model (13.8M parameters). No outside weights. |
| Training | 2,182 steps, 3 passes over 86,612 conversations, 1.08 hours, CPU |
| Validation loss | 3.289 → **1.867** (mean of four sources) |
| Model file | `C:\ULTRON_DATA\checkpoints\micro_chat_v1\best` (SHA-256 `69ce8ead…`) |
| Backup | `C:\ULTRON_DATA\backups\micro_chat_v1\best-20261208-204948` (verified) |

## Training data
| Source | Conversations | License |
|---|---|---|
| ULTRON's own generated tasks | 65,105 | ours |
| Dolly-15k (written by people) | 13,216 | CC BY-SA 3.0 |
| TinyStories as "tell me a story" requests | 5,781 | CDLA-Sharing-1.0 (GPT-4-written, approved 2026-12-06) |
| OpenAssistant OASST1 (written by people) | 2,510 | Apache-2.0 |

The model learns only from the assistant's side of each conversation.

## Scores
- **Before / After:** the gate. Unseen content **and** unseen wording. "Before" is the Phase 5 model, asked in plain text because it had never seen chat markers.
- **Familiar wording:** a separate, larger test. Unseen content, worded as in training.

| Skill | Before | After | Familiar wording |
|---|---|---|---|
| Identity and small talk | 3/25 | **21/25** | 64/64 (recall only) |
| Repeat these words | 0/30 | **30/30** | 100/100 |
| Remember what I said | 14/30 | **26/30** | 100/100 |
| Read two sentences, answer a question | 11/30 | **21/30** | 78/100 |
| Which number is bigger or smaller | 4/30 | **21/30** | 99/100 |
| Pick a word from a list | 0/30 | **19/30** | 100/100 |
| Story about a given thing | 11/20 | **13/20** | 45/70 |
| Sums | 0/30 | **12/30** | 63/100 |
| Count from A to B | 0/30 | **8/30** | 100/100 |
| Name N things | 0/24 | **5/24** | 21/60 |
| **Total** | **43/279 (15.4%)** | **176/279 (63.1%)** | 770/894 (86.1%) |

Full answers: [before](micro_chat_v1_before.json), [after](micro_chat_v1_after.json), [familiar wording](micro_chat_v1_trained_phrasing.json).

**How far to trust the marking:** it is automatic. A hand check of identity, memory and pick found two wrong passes (such as "How are things?" → "There are many things that are good for you") and two wrong fails (`The second word is "mirror."`, marked wrong for not being one word). These cancel out, so the score was left alone. With 20–30 questions per skill, differences of a few points mean little; the story score did not really change.

## What did not improve
- **Real questions.** On 40 unseen Dolly questions, 20 answers get stuck repeating themselves (21 before) and 24 finish (19 before). Most are wrong or empty. Loss on this kind of text only fell from 3.41 to 2.97.
- **Facts.** 2/8, up from 0/8, but both correct answers (Paris, 1945) were in the training conversations. That is recall of those examples, not general knowledge.

## Weaknesses found
1. **New wording.** "Count from 6 to 8" works; "Please count from 6 up to 8" gives "6 up to 8". Each task had only 3–8 wordings in training.
2. **Mid-conversation requests.** With 20 questions per skill, asked fresh and then after three ordinary exchanges: pick 20 → 5, count 20 → 7, sums 11 → 5. Repeating, comparing, reading and stories held up. The tasks were almost always trained as single questions.
3. **Sums are partly memorised.** On 200 sums in familiar wording: 88% for sums seen in training, 68% for new ones. New additions 80%, new subtractions 52%. Typical errors are off by one or ten ("4 − 4 = 1").
4. **Lists repeat items** ("potato, pumpkin, potato").
5. **It never says it doesn't know.** Asked your name before you give it, it invents one.

Points 2 and 3 come from one-off checks and are not in the saved results.

## Cost: some plain-text ability was lost
| Validation loss | Phase 5 model | Chat model |
|---|---|---|
| TinyStories | 1.411 | 1.744 |
| FineWeb-Edu | 3.473 | 3.930 |
| Wikipedia | 3.139 | 3.678 |
| **Mean (perplexity)** | **2.674 (14.5)** | **3.118 (22.6)** |

This is expected, since the chat model is no longer trained to continue web text. The Phase 5 model is unchanged and stays the starting point for future tuning. Details: [micro_chat_v1_forgetting.json](micro_chat_v1_forgetting.json).

## Next step
**Recommended: one more round of chat training (v2), about an hour.** Weaknesses 1, 2 and 5 come from the practice data and are cheap to fix: more wordings, tasks mixed into longer conversations, and "I don't know" answers. v2 needs **new test wordings**, because these ones have now been inspected.

It will not fix facts or open questions; those need a larger model and, for reliable sums, a calculator tool (Phase 7).

## Reproduce
The task generator was rewritten for v2, so the first and last commands no longer give v1's exact data. The original training data is kept in `C:\ULTRON_DATA\shards\chat_v1`, and the test in `config/eval/chat_test_v1.json`.
```
python scripts/prepare_chat.py --out C:/ULTRON_DATA/shards/chat_v1_rebuilt
python scripts/sft.py config/train/micro_chat_v1.yaml
python scripts/evaluate_chat.py --checkpoint C:/ULTRON_DATA/checkpoints/micro_v1/best --plain --test config/eval/chat_test_v1.json --out documentation/training_runs/micro_chat_v1_before.json
python scripts/evaluate_chat.py --checkpoint C:/ULTRON_DATA/checkpoints/micro_chat_v1/best --test config/eval/chat_test_v1.json --out documentation/training_runs/micro_chat_v1_after.json
python scripts/evaluate_chat.py --checkpoint C:/ULTRON_DATA/checkpoints/micro_chat_v1/best --trained-phrasing --per-task 100 --out documentation/training_runs/micro_chat_v1_trained_phrasing.json
```
A first attempt stopped at about step 75 without a checkpoint when its session ended on battery power. This run started again from step 0.
