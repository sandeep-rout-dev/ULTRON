"""Practice with the gap 6 project tools: the new templates (api, desktop, shop) and fix_project.

Each example runs on the stand-in computer (computer_world.py) with the real project tools: the slip is really in
the project's file, fix_project really changes it, and only the test runs are stand-ins. Test requests use wordings
and names practice never uses. The frozen test is config/eval/project_test_v1.json (scripts/make_project_test.py),
scored by scripts/evaluate_computer.py --test.
"""
from __future__ import annotations

import random

from . import tasks as T
from .agent_tasks import W, ask, stem
from .computer_tasks import PASS, example, pick

KIND_WORDS = {   # what the user calls each kind; the test's words are never practised
    "api": {"train": ["api", "rest api", "json api", "API", "REST API"], "test": ["web api", "backend"]},
    "desktop": {"train": ["desktop", "desktop app", "gui", "Desktop"], "test": ["desktop program", "window program"]},
    "shop": {"train": ["shop", "online shop", "store", "Shop"], "test": ["web shop", "small shop"]},
}
NEW = W("Make a new {k} project called {n}.|Create a {k} project named {n}.|Start a new {k} project, {n}.|New {k} project {n}."
        "|Set up a {k} project called {n} for me.|Make me a {k} project named {n}.|I want a {k} project called {n}.",
        "Could you start a {k} project with the name {n}?|Put together a {k} project called {n}.")
WINDOW = W("Open my {n} app.|Start the {n} program.|Run my {n} app.|Open the {n} window.|Launch {n}.|Show me my {n} app.",
           "Bring up the {n} app.|Fire up my {n} program.")
SERVE = W("Start {n}.|Start the server for {n}.|Run my {n} server.|Put {n} on a local server.|Serve {n}.|Start up {n} so I can try it.",
          "Get {n} running so I can open it.|Switch on the {n} server.")
FIX = W("Test {n} and fix it.|Fix {n}.|Run {n}'s tests and fix what you can.|Make {n}'s tests pass.|Fix the error in {n}."
        "|Find what's wrong with {n} and fix it.|Repair {n}.|{n} is broken, fix it.",
        "Sort out the bug in {n}.|Can you get {n} working again?")
TEST = W("Test {n}.|Run the tests for {n}.|Do {n}'s tests pass?|Check {n}'s tests.|What's wrong with {n}?",
         "See whether {n} still works.|Give {n} a test run.")
WORDINGS = [NEW, WINDOW, SERVE, FIX, TEST]
T.BLOCKED.update(T.wording_key(t) for w in WORDINGS for t in w["test"])

# misspellings Python would suggest a fix for: (right, wrong)
NAMES = [("total", "totl"), ("result", "reslt"), ("answer", "anser"), ("value", "vaue"), ("amount", "amout"), ("count", "cont"),
         ("number", "numbr"), ("summed", "sumed"), ("both", "bth"), ("output", "ouput"), ("added", "aded"), ("joined", "joind")]
APPENDS = ["appnd", "apend", "appen", "apped", "ppend"]
TRACE = ("ERROR: test_add (test_main.TestMain.test_add)\n" + "-" * 70 + "\nTraceback (most recent call last):\n"
         "  File \"{root}\\test_main.py\", line 8, in test_add\n    self.assertEqual(add(2, 3), 5)\n"
         "  File \"{root}\\main.py\", line {line}, in add\n    {code}\n{error}\n\nRan 1 test in 0.001s\n\nFAILED (errors=1)")
LOADING = ("ERROR: test_main (unittest.loader._FailedTest.test_main)\n" + "-" * 70 + "\nImportError: Failed to import test module: test_main\n"
           "Traceback (most recent call last):\n  File \"C:\\Python312\\Lib\\unittest\\loader.py\", line 396, in _find_test_path\n"
           "  File \"{root}\\test_main.py\", line 3, in <module>\n    from main import add\n  File \"{root}\\main.py\", line {line}\n"
           "    {code}\n{caret}\n{error}\n\nRan 1 test in 0.001s\n\nFAILED (errors=1)")
IMPORT = ("ERROR: test_main (unittest.loader._FailedTest.test_main)\n" + "-" * 70 + "\nImportError: Failed to import test module: test_main\n"
          "Traceback (most recent call last):\n  File \"{root}\\test_main.py\", line 3, in <module>\n    from main import {wrong}\n"
          "ImportError: cannot import name '{wrong}' from 'main' ({root}\\main.py)\n\nRan 1 test in 0.001s\n\nFAILED (errors=1)")
TEST_MAIN = ("import unittest\n\nfrom main import {name}\n\n\nclass TestMain(unittest.TestCase):\n    def test_add(self):\n"
             "        self.assertEqual(add(2, 3), 5)\n\n\nif __name__ == \"__main__\":\n    unittest.main()\n")


def slip(rng, split):
    """A project file with a slip fix_project can fix, and the test run's output for it."""
    k = rng.random()
    if k < 0.35:
        right, wrong = pick(rng, split, "slip name", NAMES)
        main = f"def add(a, b):\n    {right} = a + b\n    return {wrong}\n"
        error = f"NameError: name '{wrong}' is not defined. Did you mean: '{right}'?"
        return {"main.py": main}, TRACE.format(root="{root}", line=3, code=f"return {wrong}", error=error)
    if k < 0.55:
        wrong = pick(rng, split, "slip append", APPENDS)
        main = f"def add(a, b):\n    parts = [a]\n    parts.{wrong}(b)\n    return sum(parts)\n"
        error = f"AttributeError: 'list' object has no attribute '{wrong}'. Did you mean: 'append'?"
        return {"main.py": main}, TRACE.format(root="{root}", line=3, code=f"parts.{wrong}(b)", error=error)
    if k < 0.75:
        if rng.random() < 0.5:
            main, line, code = "def add(a, b)\n    return a + b\n", 1, "def add(a, b)"
        else:
            main, line, code = "def add(a, b):\n    if a == 0\n        return b\n    return a + b\n", 2, "if a == 0"
        return {"main.py": main}, LOADING.format(root="{root}", line=line, code=code, caret=" " * (len(code) + 4) + "^",
                                                 error="SyntaxError: expected ':'")
    if k < 0.88:
        main = "def add(a, b):\n    if a == 0:\n\t\treturn b\n    return a + b\n"
        return {"main.py": main}, LOADING.format(root="{root}", line=3, code="return b", caret="    ^",
                                                 error="TabError: inconsistent use of tabs and spaces in indentation")
    wrong = pick(rng, split, "slip import", ["addd", "adds", "aad", "Add", "add_", "adde"])     # ones Python names a fix for
    return {"test_main.py": TEST_MAIN.format(name=wrong)}, IMPORT.format(root="{root}", wrong=wrong)


def _says(result: str) -> str:
    return result.removeprefix("fixed: ").split(". Test it again")[0]


def _problem(result: str) -> str:
    return result.removeprefix("failed: ").split("I can fix this one")[0].rstrip(". ")


def new_kind(rng, split):
    kind = rng.choice(list(KIND_WORDS))
    shown, n = rng.choice(KIND_WORDS[kind][split]), stem(rng, split).replace(" ", "-")
    return example("new project", ask(rng, split, NEW).format(k=shown, n=n), [f"new_project: {shown.lower()} {n}"], {},
                   f"I made the {kind} project {n}.", ["made"])


def open_window(rng, split):
    n = stem(rng, split).replace(" ", "-")
    q, calls, has = ask(rng, split, WINDOW).format(n=n), [f"run_project: {n}"], {"projects": {n: "desktop"}}
    if rng.random() < 0.15:
        return example("open a desktop app", q, calls, has, "Okay, I won't.", ["won't"])
    return example("open a desktop app", q, calls, {**has, "approve": True}, f"I opened {n}'s window.", ["opened"])


def serve_app(rng, split):
    n, kind = stem(rng, split).replace(" ", "-"), rng.choice(["api", "shop"])
    q, calls, has = ask(rng, split, SERVE).format(n=n), [f"server: start {n}"], {"projects": {n: kind}}
    if rng.random() < 0.15:
        return example("start an app's server", q, calls, has, "Okay, I won't.", ["won't"])
    return example("start an app's server", q, calls, {**has, "approve": True},
                   lambda r: f"{n} is at {r[0].split(' at ')[1].split(' ')[0]}, for this computer only.", ["127.0.0.1"])


def fix(rng, split):
    n = stem(rng, split).replace(" ", "-")
    files, out = slip(rng, split)
    has = {"projects": {n: "python"}, "project_files": {n: files}}
    calls = [f"test_project: {n}", f"fix_project: {n}", f"test_project: {n}"]
    return example("fix a project", ask(rng, split, FIX).format(n=n), calls,
                   {**has, "test_out": [out, PASS.format(n=1, s="")], "approve": True},
                   lambda r: f"I fixed {n}: {_says(r[1])}. Now all the tests pass.", ["fixed", "pass"])


def fix_said_no(rng, split):
    n = stem(rng, split).replace(" ", "-")
    files, out = slip(rng, split)
    has = {"projects": {n: "python"}, "project_files": {n: files}}
    return example("fix a project", ask(rng, split, FIX).format(n=n), [f"test_project: {n}", f"fix_project: {n}"],
                   {**has, "test_out": [out], "approve": [True, False]},
                   lambda r: f"The tests failed: {_problem(r[0])}{'' if _problem(r[0]).endswith('?') else '.'} I could fix it, but you said no, so I left it.", ["left it"])


def test_only(rng, split):
    """Asked only to test: ULTRON says it can fix it, and changes nothing."""
    n = stem(rng, split).replace(" ", "-")
    files, out = slip(rng, split)
    has = {"projects": {n: "python"}, "project_files": {n: files}}
    return example("test a project", ask(rng, split, TEST).format(n=n), [f"test_project: {n}"],
                   {**has, "test_out": [out], "approve": True},
                   lambda r: f"The tests failed: {_problem(r[0])}{'' if _problem(r[0]).endswith('?') else '.'} I can fix this one if you want.", ["can fix"])


TASKS = {new_kind: 900, open_window: 400, serve_app: 500, fix: 1400, fix_said_no: 300, test_only: 500}
TEST_COUNTS = {new_kind: 12, open_window: 6, serve_app: 8, fix: 14, fix_said_no: 4, test_only: 6}


def train_examples(seed: int = 0, scale: float = 1.0):
    rng = random.Random(f"projects-{seed}")
    for fn, n in TASKS.items():
        for _ in range(max(1, int(n * scale))):
            yield fn(rng, "train")


def test_examples(seed: int = 24681) -> list:
    out = []
    for fn, n in TEST_COUNTS.items():
        rng, made, tries = random.Random(f"{seed}-{fn.__name__}"), [], 0
        while len(made) < n and tries < 200 * n:
            tries += 1
            ex = fn(rng, "test")
            if all(ex.messages != m.messages for m in made):
                made.append(ex)
        out += made
    return out
