# Phase 2: Tokenizer Evaluation Report

Date: 2026-12-06 · Code: `ultron/core/tokenizer/` · Tests: `tests/test_tokenizer.py` (37 passing) · Raw results: `documentation/benchmarks/tokenizer_eval.json`

## 1. What was built
A **byte-level BPE tokenizer written from scratch**. No tokenizer library and no pretrained vocabulary are used. The only third-party piece is the `regex` package, which provides Unicode character classes like `\p{L}` for the pre-tokenizer.

| Requirement | Where | How |
|---|---|---|
| Text preprocessing | `normalize.py` | NFC Unicode + `\r\n`/`\r` → `\n`. Nothing else is changed, so case, tabs and spacing survive for code. |
| Pre-tokenization | `pretokenize.py` | Regex splits text into words, single digits, punctuation runs and whitespace. Merges never cross these boundaries. |
| Vocabulary creation | `bpe_trainer.py` | Starts from 256 byte tokens and repeatedly merges the most frequent adjacent pair. Pair counts are updated incrementally, with a lazy max-heap and deterministic tie-breaks. |
| Token→ID / ID→token | `tokenizer.py` | `token_to_id`, `id_to_token`, `token_strings`. IDs 0–255 are bytes, then merges, then special tokens. |
| Special tokens | `tokenizer.py` | `<\|pad\|> <\|bos\|> <\|eos\|> <\|system\|> <\|user\|> <\|assistant\|> <\|tool_call\|> <\|tool_result\|> <\|memory\|> <\|end_turn\|>` |
| Encoding / decoding | `tokenizer.py` | `encode(text, allowed_special, add_bos, add_eos)`, `decode(ids, skip_special)`, `decode_bytes` for streaming |
| Save / load | `tokenizer.py` | JSON with merges, pattern, specials and a SHA-256 **fingerprint**. Loading rejects corrupted files or files built with a different split pattern. |

### Design decisions
- **Byte-level, so nothing is ever "unknown".** Any input (Hindi, emoji, binary junk) encodes losslessly. Text the vocabulary has never seen simply costs more tokens.
- **Every digit is its own token.** "2026" is always `2|0|2|6`, so the model sees numbers the same way in every context. Arithmetic becomes far easier to learn than when "2026" is one token and "2027" is two. Cost: numbers use ~1.2 bytes/token.
- **Special tokens can't be forged.** By default `<|system|>` typed by a user, or found on a web page or in a file, is encoded as ordinary characters. Only ULTRON's own prompt-building code may request the real control tokens. This blocks a class of prompt-injection attacks before the model exists. It is tested.
- **The fingerprint ties model to tokenizer.** Every checkpoint will record it, so a model can never silently be paired with the wrong vocabulary.

## 2. Training corpus (development)
Built by `scripts/build_tokenizer_corpus.py` from data already on this laptop. It is stored at `C:\ULTRON_DATA\datasets\tokenizer_dev\`.

| Source | License | Train | Held out |
|---|---|---|---|
| Europarl English sample (NLTK data), de-tokenized back to normal spacing | statmt.org: no known copyright restrictions | 2.64 MB (9 files) | 0.37 MB (1 file) |
| CPython standard library | PSF License v2 | 3.00 MB (201 files, capped) | 1.14 MB (74 files) |

**Limitation:** formal parliamentary English plus Python only. This is a **development vocabulary** to prove the tokenizer works. The production vocabulary will be retrained on the Phase 5 pretraining mix (one command: `scripts/train_tokenizer.py --corpus <phase5 sample>`).

## 3. Results on held-out text (never seen in training)

| Vocab | Train time | EN bytes/token | EN tokens/word | Code bytes/token | Vocab used on held-out | Encode speed | Exact round-trip |
|---|---|---|---|---|---|---|---|
| 4,096 | 2.4 s | 3.88 | 1.55 | 3.15 | 92% | 3.8 MB/s | ✅ |
| **8,192** | 2.6 s | **4.39** | **1.37** | **3.47** | 86% | 3.8 MB/s | ✅ |
| 16,384 | 2.9 s | 4.78 | 1.26 | 3.72 | 69% | 3.2 MB/s | ✅ |

Higher bytes/token = better compression = more text fits in the model's context window. Raw bytes would be 1.0.

### Per text type (bytes/token, hand-written samples)
| Sample | 4k | 8k | 16k | Note |
|---|---|---|---|---|
| English statement | 3.70 | 4.25 | 4.47 | |
| Question | 3.32 | 4.20 | 4.50 | |
| Command ("Open VS Code…") | 3.14 | 3.45 | 3.63 | tech names not in corpus |
| Passive voice | 3.80 | 4.22 | 5.07 | |
| Conditional | 3.41 | 3.75 | 4.41 | |
| Numbered list | 2.66 | 3.06 | 3.48 | |
| Numbers | 1.21 | 1.21 | 1.25 | digit-by-digit by design |
| Punctuation | 1.80 | 2.02 | 2.26 | |
| Python | 2.67 | 2.74 | 2.89 | |
| JavaScript | 1.63 | 1.92 | 2.14 | not in corpus |
| C | 1.75 | 2.06 | 2.12 | not in corpus |
| JSON | 1.89 | 2.12 | 2.25 | |
| PowerShell | 2.03 | 2.28 | 2.81 | not in corpus |
| Whitespace/tabs | 2.64 | 2.90 | 3.05 | |
| Unicode (CJK, Devanagari, Cyrillic, emoji) | 1.07 | 1.09 | 1.09 | byte fallback, still lossless |

Every sample, including the empty string, round-trips exactly on all three vocabularies.

### How the 8k tokenizer splits text
```
ULT|RON|,| open| my| V|S| Code| and| create| a| Re|act| project|.
The| committee| doesn|'t| accept| the| proposal|;| it|'s| un|pre|ced|ent|ed|.
T|otal|:| |1|,|3|4|5|.|5|0| d|oll|ars| on| |2|0|2|6|-|1|2|-|0|6|.
   | for| i|,| item| in| enumerate|(|items|):\n|       | print|(f|"{|i|}|:| {|item|}|")
```
First merges learned: `"  "`, `"    "`, `" t"`, `" a"`, `"in"`, `" th"`, `"re"`, `"on"`, `" the"`: indentation and the most common English fragments, as expected. Longest tokens include 32-space indentation and `" Intergovernmental"`.

## 4. Findings
1. **Correctness: passed.** Lossless round-trip on 1.5 MB of held-out text and every sample, including random Unicode (300 seeded random strings in the tests).
2. **8k is the right size for micro.** Moving 4k → 8k gains 13% English compression; 8k → 16k gains only 9% more. At 16k, the last merges were seen only ~7 times and 31% of the vocab went unused on held-out text: the corpus is too small to fill 16k usefully.
3. **Domain gaps are visible**: "VS Code", "React", "dollars" and JavaScript/PowerShell split into small pieces. Europarl says "euro", not "dollars". The Phase 5 corpus (web text, Wikipedia, multi-language code) and the agent command data will fix this. Compression on those categories should be re-measured after retraining.
4. **Known trade-off:** the space before a number becomes its own token (`" "` then `"1"`). Folding it into the first digit would make that digit look different from the others, so the split is kept consistent.
5. **Speed:** ~3.8 MB/s in one process with a cold cache. Tokenizing a 1 GB pretraining corpus takes ~4–5 min, or about 1 min across 8 processes. Adequate; no optimisation needed yet.

## 5. Artefacts
| File | Vocab | Fingerprint |
|---|---|---|
| `config/tokenizers/ultron-dev-4096.json` | 4,096 | `0a53e0ea0406082e` |
| `config/tokenizers/ultron-dev-8192.json` | 8,192 | `0e05094a1d66d548` |
| `config/tokenizers/ultron-dev-16384.json` | 16,384 | `87602d4536d68544` |

Reproduce:
```
python scripts/build_tokenizer_corpus.py
python scripts/train_tokenizer.py --vocab-size 4096,8192,16384
python scripts/evaluate_tokenizer.py
python -m pytest
```
