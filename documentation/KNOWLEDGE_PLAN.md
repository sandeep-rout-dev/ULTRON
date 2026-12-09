# Plan: fixing the weak parts (before Phase 13)

Written 2026-12-09, before chat v6 was trained and before any lookup result on the test was seen.

v5's weak parts (see [its report](training_runs/micro_chat_v5.md)): facts 0/8, open questions that loop, and commands in wordings it never practised. Training a bigger model on a rented GPU would help all three, but that costs money and was turned down for now (decision D3). These are the free fixes.

## 1. Loop guard (program, done)
`looping()` in `ultron/core/inference/chat.py` stops a reply when the same few words repeat in a row, when the same 5 words come a third time, or when a whole sentence is said again. ULTRON then says "… I'm not sure about that." It is off when the user asks for repeats ("say it 5 times").

Checked on v5 with the frozen tests: chat 546/632, first chat test 241/279, reasoning 409/485, memory 296/340 and 48 of 60. All identical to v5 without the guard. Open questions that end properly: 17 of 40 before, 40 of 40 after. The answers are no more correct, only shorter and honest.

## 2. Encyclopedia lookup
- Source: Simple English Wikipedia, dump of 2026-12-01 (`simplewiki-20261201-pages-articles.xml.bz2`, 362 MB, SHA-1 `45d9dbd7…` matches Wikimedia's). Text CC BY-SA 4.0. No AI model.
- `ultron/knowledge/`: own markup cleaner and lookup rules over SQLite's built-in full-text index. Only each article's opening part is kept. Built by `scripts/build_encyclopedia.py` into `C:/ULTRON_DATA/knowledge/simplewiki.db`.
- New tool `lookup: capital of Japan` → `Japan: Its capital is Tokyo.` Reading changes nothing, so it is NORMAL (no yes needed) and logged like every tool.
- Chat v6 practises: fact questions → `lookup` → an answer taken from the result; and "I couldn't find that" when it finds nothing. Practice questions never use a subject from the test below.

## 3. More command wordings
More ways to ask for each tool: synonyms, sentence shapes, polite and short forms, lowercase and missing full stops. **The held-out wordings of agent test v1 stay unseen, and so do their key words** ("trash", "get rid of", "can go", "finished with", "leave … closed", "must not"). So agent test v1 still measures wordings ULTRON never practised. A test checks this.

## Frozen test
`config/eval/knowledge_test_v1.json`: 100 general-knowledge questions with answer words (capitals 20, space and science 20, people 20, places 15, history 10, things 15), SHA-256 `b329d77f…`. Written before the encyclopedia was searched for any of them. It includes chat test v2's 8 fact questions. A reply is right if it contains an answer word.

Two scores: ULTRON's reply (the real measure), and the lookup alone given the question (how good the search is, with no model).

## Pass mark
**Chat v6 replaces v5 only if all of these hold** (all scored with the loop guard on):
1. knowledge test at least 50%
2. agent test v1 at least 60% (v5: 65.9%)
3. memory test at least 80% (v5: 87.1%) and at least 45 of 60 complete runs (v5: 48)
4. reasoning test at least 70% (v5: 84.3%)
5. chat test v2 at least 79.3% (v5: 86.4%)

If v6 misses, v5 stays. The loop guard stays either way.

## Known limits
The encyclopedia answers only what its articles' opening paragraphs say, and the lookup can pick the wrong article or sentence. Simple English Wikipedia is smaller than the full one. ULTRON will still not *know* things; it will read them.

## Result (2026-12-09)
**v6 missed the knowledge mark (28%, needed 50%) and met the other four, so v5 stays.** Full report: [training_runs/micro_chat_v6.md](training_runs/micro_chat_v6.md). ULTRON looked things up for only 36 of 100 questions, and two of its misses came from lookup bugs, now fixed: "largest city = capital" in country infoboxes, and possessives like "Germany's". Finding them meant reading the frozen test's wrong answers, so this test is no longer unseen for the lookup. `config/eval/knowledge_test_v2.json` (SHA-256 `c582e477…`) replaces it as the measure.
