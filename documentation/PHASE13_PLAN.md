# Phase 13 plan: controlling the computer

Written 2026-12-09, before any Phase 13 code was built, trained or scored.

**Goal:** ULTRON can look after the computer and help with real work on it: see what is running and installed, start and stop programs, read and use windows, run commands, install software, and set up, run and check a small project. It never gets around Windows security and never acts in secret.

## What the model does, and what the program does
ULTRON's model has 13.8M parameters and reads about 256 tokens at a time. It picks one tool and what to give it. Everything with many steps (setting up a project, an install) is a procedure written in code that the model starts with one call. A procedure stops at every step that needs a yes, and reports what happened.

Fixing arbitrary bugs in code is beyond a model this size. ULTRON finds the failing file, line and message and tells the user. It fixes things by itself only where a procedure knows the fix (a missing package: install it, with a yes).

## Parts
| Part | Tools ULTRON calls | Level |
|---|---|---|
| System awareness: OS, uptime, network, GPU, top programs by memory, open windows, whether something is installed | `computer: network`, `programs`, `windows`, `installed: git` | NORMAL |
| Programs: any installed program from the Start menu (no arguments), close one window, end a stuck program | `open_app`, `close_app`, `end_program` | open NORMAL; close and end HIGH_IMPACT |
| Windows: read what a window says; click a named button; type into a named box | `read_window`, `click`, `type` | read NORMAL; click and type HIGH_IMPACT |
| Commands: a fixed list of read-only commands runs as is; any other command is shown word for word and asks | `run: git status`, `run: <anything>` | fixed list NORMAL; anything else PRIVILEGED |
| Installs: winget, by exact package id, after showing its name and publisher | `install: Git.Git` | HIGH_IMPACT |
| Settings: user environment variables; service status, start and stop | `env`, `service` | read NORMAL; change PRIVILEGED; services HIGH_IMPACT |
| Developer: open a project in VS Code, git in ULTRON's projects, start and stop a dev server | `code`, `git`, `server` | commit PRIVILEGED; push HIGH_IMPACT (sends to the internet) |
| Projects: new project from a template, set up, run, test, read errors | `new_project`, `test_project` | writing in its own folder NORMAL; downloads PRIVILEGED |

## Rules that do not depend on the model
Everything from Phase 9 stays: one yes per action, no answer means no, every action logged before and after, no log means no action. On top of that:

- **Administrator rights only through the real UAC prompt.** When something needs them, ULTRON first asks in its own window, then starts it with Windows' own elevation (`Start-Process -Verb RunAs`), so Windows shows its own prompt. ULTRON never stores passwords, never turns UAC down, never uses scheduled tasks, services or any other trick to get rights it wasn't given, and never runs itself elevated.
- **No secret activity.** Commands run in a visible, logged way. Nothing hides windows from the user, deletes logs, or clears history. The log can't be turned off from ULTRON.
- **Never typed into password boxes.** `type` refuses any box Windows marks as a password field, and anything on the secure desktop (Windows blocks that anyway).
- **Never sends, buys, or signs in.** No email, messages, purchases or logins in this phase. `git push` is the one thing that sends anything, and it always asks.
- **Commands are never built from pieces.** The fixed list is matched whole. Anything else is shown to the user exactly as it will run.
- **Paths:** files and projects stay in `C:/ULTRON_DATA/workspace`. VS Code, git and servers only open things there.
- **Stops:** every command and server has a time limit, and the user can stop it from the Activity page.

## How it will be checked
1. **Program tests (pytest)** for every tool: what it does when allowed, that it does nothing when refused, that it is logged, and that it refuses what it must (a password box, a path outside the workspace, a command that doesn't match the list).
2. **Real run, no model:** in a throwaway folder: make a project, set it up, run it, run its tests. Then plant three problems (a missing package, a syntax error, a failing test). For each one ULTRON must name the right file and line and the right message. It must fix the missing package itself, after a yes. All of it logged, and the log's chain intact.
3. **Model:** chat v7 learns the new tools (the name v6 went to the knowledge run, see KNOWLEDGE_PLAN.md). Frozen test `config/eval/computer_test_v1.json` (wordings never practised), scored with the real toolbox where it is safe and stand-ins elsewhere (installs, services, clicks).

## Pass mark
**Chat v7 replaces the chat model in use only if all of these hold:**
1. computer test: at least 60% of commands done from start to finish
2. agent test v1 at least 60% (v5: 65.9%)
3. memory test at least 80% (v5: 87.1%) and at least 45 of 60 complete runs (v5: 48)
4. reasoning test at least 70% (v5: 84.3%)
5. chat test v2 at least 79.3% (v5: 86.4%)

The program side (checks 1 and 2 above) must pass before v7 is trained. If v7 misses, the model in use stays and the new tools still work from the desktop window's buttons and from typed commands.

## Known limits
v6's practice (the knowledge run) included more wordings for closing and deleting, chosen after reading v5's agent-test misses. The test's own wordings stay out of practice (checked by a test), but agent test v1 gains will partly come from aiming at it. The new computer test was not used to choose practice.

## Program side: built and checked (2026-12-09)
Built before any model learned the new tools. Both program checks pass.

1. **Program tests:** `tests/test_computer.py`, 57 tests. The whole suite: 412 passed.
2. **Real run, no model:** `scripts/phase13_real_run.py`, **20 of 20 checks** ([phase13_real_run.json](benchmarks/phase13_real_run.json)). Made a Python project, set it up, ran it, tested it. The three planted problems were named exactly:
   - `main.py line 1: ModuleNotFoundError: No module named 'six'`. Fixed after a yes (install_package), then the tests passed again.
   - `main.py line 1: SyntaxError: expected ':'`
   - `test_main.py line 8: AssertionError: -1 != 5`

   Also: a git commit after a yes; a push refused with no remote; a web server serving its page on 127.0.0.1 and stopping. In a real Windows Forms window it read the window with the password box hidden, refused to type into the password box, typed into the Name box, and pressed Save (the form saved "Ada Lovelace"). Every call was logged once with its outcome, and the chain was intact.

### Decisions made while building
- **Running a project's code asks (PRIVILEGED).** ULTRON can write files in its folder without asking, and project code runs outside the sandbox, so running it unasked would be a way around the sandbox.
- **A project's commands come from its kind (python or web), never from its files.** Editing `ultron.json` or `requirements.txt` cannot change what runs; requirements lines that are not plain package names are refused.
- **Services** start and stop through `net.exe`, started with Windows' own "run as administrator" (`ShellExecuteEx` with `runas`), so the UAC prompt is Windows' own. Restart was dropped, because it would have meant joining two commands. Security, logging and core Windows services are never stopped.
- **Installs** run winget in its own visible window. The package's licence question and any UAC prompt are the user's to answer there. ULTRON never passes `--accept-package-agreements`.
- **Refused even with a yes:** commands that touch ULTRON's log, clear event logs or history, weaken Defender, the firewall or UAC, get administrator rights any other way (RunAs, scheduled tasks, new services, new users), run hidden or encoded, or could wipe a disk.
- **Never in ULTRON's own window:** click, type and close_window refuse windows of ULTRON's own process, so it can't answer its own questions. Boxes Windows marks as passwords, or whose name says password, PIN, code or card, are never typed into, and their contents are never read out.
- **Extra tool:** `close_window` closes one window as if its X was pressed. `end_program` refuses Windows' own processes, its security, and ULTRON itself.
- **Stop button:** the Activity page has "Stop everything ULTRON started". Every command has a time limit; servers run until stopped.
- **Start menu:** `open_app` opens any Start-menu program by its exact name, or by a whole-word start of it, with no arguments. Unknown names still get "I can't open X", the words the models learned. Scoring (agent test, knowledge test) uses an empty Start menu and a pretend start, so scores don't depend on what this laptop has installed and scoring opens nothing.

## Chat v7: what it learns, and its pass mark (written 2026-12-09, before v7's data was built)
v6 missed its knowledge mark, so v5 is still the model in use. v7 starts again from `micro_v1/best` and practises:
- everything v6 practised (with the computer test's held-out wordings, and agent test v1's held-out phrases, kept out of the new practice; a test checks this);
- the Phase 13 tools: 43,500 conversations made on the stand-in computer (`scripts/make_computer_practice.py`);
- more encyclopedia lookups: practice made again from the fixed index, with the subjects of both knowledge tests left out.

**Chat v7 replaces v5 only if all of these hold** (all scored with the loop guard on):
1. computer test v1 (105 commands, SHA-256 `ee117f99…`): at least 60% done from start to finish
2. agent test v1 at least 60% (v5: 65.9%)
3. memory test at least 80% (v5: 87.1%) and at least 45 of 60 complete runs (v5: 48)
4. reasoning test at least 70% (v5: 84.3%)
5. chat test v2 at least 79.3% (v5: 86.4%)

Knowledge test v2 (`c582e477…`) is reported but is not part of this mark; v7's job is the computer. If it reaches 50%, the knowledge weak part counts as fixed. If v7 misses, v5 stays, and the Phase 13 tools still work from typed commands and the desktop window's buttons.

### Result (2026-12-09)
v7 missed mark 1: computer test 54.3% (57 of 105; needed 60%). Marks 2 to 5 were met: agent 72.6%, memory 81.8% with 46 of 60 complete runs, reasoning 82.9%, chat v2 79.9%. **v5 stays the chat model in use.** Knowledge v2: 36%, so the knowledge weak part is not fixed. Most of the computer loss is commands where v7 never picked the right tool (press a button 0 of 6, git 0 of 6, is it installed 0 of 2). Full report: [training_runs/micro_chat_v7.md](training_runs/micro_chat_v7.md).

### Result, second try (2026-12-11)
Chat v8 (documentation/CHAT_V8_PLAN.md), with the same pass mark as v7, met all five marks: computer test 67.6% (71 of 105), agent 76.0%, memory 85.6% with 48 of 60 complete runs, reasoning 82.5%, chat v2 87.5%. **v8 is now the chat model in use, and Phase 13 is done.** Still weak: git (0 of 6), new projects (0 of 2, v7: 1). Lost since v7: reading a variable (0 of 3, v7: 3). Report: [training_runs/micro_chat_v8.md](training_runs/micro_chat_v8.md).
