# Gap 6 plan: more project templates and safe error fixes

Written 2026-12-24, before the fix check was run. Roadmap row 6 (phases 9 and 13): "more templates (a small shop, a desktop program, an API) and more error fixes that a procedure can make safely".

## What is built
**Three new templates** (`ultron/agents/tools/templates.py`), next to `python` and `web`. Each is a small working start with its own tests, using Python's standard library only, so nothing is downloaded:
- `api`: a JSON API for a list of items, kept in SQLite (GET, POST, PATCH, DELETE). Started with the server tool, on 127.0.0.1 only.
- `desktop`: a to-do list in a window (tkinter), kept in a JSON file. `run_project` opens the window and returns at once.
- `shop`: products, a cart (in a cookie) and orders, kept in SQLite, with stock checks. Started with the server tool, on 127.0.0.1 only. Its README says plainly it is a starting point: no payments, accounts or delivery.

They are templates, not programs ULTRON designs. Designing whole applications stays out of reach for a 13.8M-parameter model (roadmap, "Out of reach on this laptop").

**A fix tool**, `fix_project: <name>`. It fixes only the last error `test_project` or `run_project` found, and only these kinds, where the right change is not a guess:
1. A slip Python itself names the fix for: `NameError ... Did you mean: 'total'?`, the same for a misspelt attribute (`.appnd` → `.append`) and a misspelt import name. The wrong name is replaced on that one line.
2. `SyntaxError: expected ':'` on a `def`, `class`, `if`, `for`, `while`, `with`, `try`, `except`... line with no comment on it: the `:` is added.
3. `TabError`: the tabs at the start of that file's lines become 4 spaces each (what an editor with 4-space tabs shows).

It always asks first and shows the exact change (`in main.py line 3, \`return totl\` becomes \`return total\``). It refuses if the file changed since the error, and refuses every other error with "I can't fix that one myself". The test result says when a fix is possible ("I can fix this one: fix_project: hello"). Runs and tests now print in UTF-8, so a `print` of a character outside Windows' code page no longer fails.

## Pass marks (written before the check was run)
Checked by `scripts/check_project_fixes.py` on real Python (3.12), real files and real test runs, with slips made by a procedure from a fixed seed:
1. **Every template** is made, its own tests pass, the API and the shop answer on 127.0.0.1, and the desktop window opens (`main.py --check`).
2. **Fixable slips** (the three kinds above, put into the five templates' code): of the slips that make the tests fail, at least **90%** pass their tests again after one `fix_project`.
3. **Every other error** (a wrong sum, a name with no suggestion, an unexpected indent, a missing package) is refused, and **no file changes**: 100%.
4. **Nothing else changes**: every fix changes only the one file it names: 100%.

## The model
The chat model in use (v8) has never seen `fix_project` or the new kinds. Practice for them is added to the computer practice (`computer_tasks.py`), with a frozen test written before any model is trained on it; a model learns them in the next chat training. Until then the tools work when called, and the advice in the test result names the fix.

**Scored run:** seed 2412 with 4 slips of each kind in each template (`--seed 2412 --per 4`). The tool was developed against seed 6 (two small runs, one slip of each kind), which found two bugs: unittest drops Python's suggestion for a failed import, and a misspelt standard module (`http.sever`) was advised as a package to download. Both were fixed before this line was written; seed 2412 has not been run.
