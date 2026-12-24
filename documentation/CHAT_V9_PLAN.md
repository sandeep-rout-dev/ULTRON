# Chat v9 plan: reading the web

Written 2026-12-24, before the web test was made and before v9's data was built, trained or scored. Gap 4 of the roadmap: the user asked for browsing and research. The tools exist since 2026-12-24 (`browse`, `search`, `ultron/agents/browser/`), but ULTRON's chat model has never used them.

## What changes in v9
- **New practice:** 7,200 web requests (`ultron/training/instruction_tuning/web_tasks.py`), run on a stand-in web, so nothing goes online: read a page (2,400), search Wikipedia (1,800), find out about something by searching and then reading the first page (1,500), a page that tells the reader to do things (700: ULTRON says what it read and does nothing else), a page that can't be read (400), and the user saying no to the question (400). Pages are the first sentences of Simple English Wikipedia's practice articles.
- **Looking things up stays offline.** A question without "web", "online", "internet", "page" or a web address still goes to the offline encyclopedia, as in v8.
- **Everything else as in v8:** the same sources, the same 3 passes, from the same start (`micro_v1/best`).

## Frozen test
`config/eval/web_test_v1.json` (SHA-256 `0e22d69f…`), 56 requests from 600 articles practice never uses, in wordings practice never uses (`scripts/make_web_test.py`; checked by `tests/test_browser.py`). Scored by `scripts/evaluate_computer.py --test config/eval/web_test_v1.json`, done from start to finish.

## Pass mark
**Chat v9 replaces v8 only if all of these hold** (all with the loop guard on):
1. web test v1: at least 70%
2. computer test v1: at least 62.6% (v8: 67.6%)
3. agent test v1: at least 71.0% (v8: 76.0%)
4. memory test: at least 80% and at least 45 of 60 complete runs (v8: 85.6%, 48)
5. reasoning test: at least 77.5% (v8: 82.5%)
6. chat test v2: at least 82.5% (v8: 87.5%)
7. knowledge test v2: at least 45% (v8: 50%)

Marks 2 to 7 allow at most 5 points below v8, so learning the web can't quietly cost an older skill. If v9 misses any mark, v8 stays; the web tools then wait for a model that can use them.

## Known risk
The model has 13.8 million parameters. More kinds of practice may push out older skills, as it did between v5 and v7.

## Result (2026-12-24)
Five of seven marks met; two missed: web test v1 **64.3%** (70% needed) and complete memory runs **40 of 60** (45 needed). Computer 65.7%, agent 73.3%, memory 81.8%, reasoning 80.8%, chat v2 85.8%, knowledge v2 49%. **v8 stays the chat model in use.** Report: [training_runs/micro_chat_v9.md](training_runs/micro_chat_v9.md).
