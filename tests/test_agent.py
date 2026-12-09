import json
import os

import pytest

from ultron.agents.toolbox import LONGEST, Toolbox, toolbox
from ultron.agents.tools.base import ToolError
from ultron.agents.tools.computer import APPS, close_app, computer, open_app
from ultron.agents.tools.files import Files
from ultron.agents.tools.todo import ToDo
from ultron.memory import MemoryStore
from ultron.security.audit import AuditLog
from ultron.security.policy import Action, Level, allowed


class Box:
    def __init__(self, tmp_path):
        self.asked, self.answer, self.binned = [], False, []
        self.files = Files(tmp_path / "work", recycle=self._bin)
        self.log, self.store, self.todo = AuditLog(tmp_path / "log" / "a.jsonl"), MemoryStore(":memory:"), ToDo(":memory:")
        self.run = toolbox(self.store, self.files, self.todo, self.log, self._approve)

    def _bin(self, p):
        self.binned.append(p)
        p.rename(p.with_name(p.name + ".binned"))

    def _approve(self, action):
        self.asked.append(action.summary)
        return self.answer


@pytest.fixture
def box(tmp_path):
    return Box(tmp_path)


# ------------------------------------------------------------------ permission
def test_only_normal_actions_run_unasked():
    act = Action("x", lambda: "", Level.HIGH_IMPACT)
    assert allowed(Action("x", lambda: ""))
    assert not allowed(act) and not allowed(act, lambda a: None) and not allowed(act, lambda a: "yes please")
    assert allowed(act, lambda a: True)
    assert not allowed(Action("x", lambda: "", Level.PRIVILEGED))


def test_deleting_asks_first(box):
    assert box.run("write_file: a.txt | hello") == "saved" and not box.asked
    assert box.run("delete_file: a.txt") == "error: you said no"
    assert len(box.asked) == 1 and "a.txt" in box.asked[0] and "Recycle Bin" in box.asked[0] and not box.binned
    box.answer = True
    assert box.run("delete_file: a.txt") == "deleted" and len(box.asked) == 2 and len(box.binned) == 1


def test_replacing_asks_first(box):
    box.run("write_file: a.txt | one")
    assert box.run("write_file: a.txt | two") == "error: you said no"
    assert box.run("read_file: a.txt") == "one"
    box.answer = True
    assert box.run("write_file: a.txt | two") == "saved" and box.run("read_file: a.txt") == "two"


def test_a_file_that_appears_late_is_not_replaced(box):
    act = box.files.write("a.txt | mine")
    (box.files.root / "a.txt").write_text("yours")
    with pytest.raises(ToolError):
        act.do()
    assert (box.files.root / "a.txt").read_text() == "yours"


def test_one_yes_is_for_one_action(box):
    box.run("write_file: a.txt | x"), box.run("write_file: b.txt | x")
    box.answer = True
    box.run("delete_file: a.txt")
    box.answer = False
    assert box.run("delete_file: b.txt") == "error: you said no" and (box.files.root / "b.txt").exists()


# ------------------------------------------------------------------ files
@pytest.mark.parametrize("name", ["../x.txt", "a/../../x.txt", "C:/x.txt", "C:\\Windows\\x.txt", "/x.txt", "\\\\host\\share\\x", "..",
                                  "", ".", "a.txt:hidden", "nul", "con.txt", "a?.txt", "x.", "a\x00b", "~/../../x", "\"../x\""])
def test_no_way_out_of_the_folder(box, name):
    for tool in (f"write_file: {name} | x", f"read_file: {name}", f"delete_file: {name}", f"make_folder: {name}"):
        box.answer = True
        assert box.run(tool).startswith("error"), tool
    assert not box.binned and not any(box.files.root.iterdir())


def test_a_link_is_not_a_way_out(box, tmp_path):
    import subprocess
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")
    subprocess.run(["cmd", "/c", "mklink", "/J", str(box.files.root / "link"), str(outside)], check=True, capture_output=True)
    for call in ("read_file: link/secret.txt", "write_file: link/new.txt | x", "list_files: link", "delete_file: link"):
        box.answer = True
        assert box.run(call).startswith("error: that is outside"), call


def test_files_work(box):
    assert box.run("list_files:") == "nothing"
    assert box.run("make_folder: school") == "made" and box.run("write_file: school/notes.txt | learn maths") == "saved"
    assert box.run("list_files: school") == "notes.txt" and box.run("read_file: school/notes.txt") == "learn maths"
    assert box.run("read_file: nope.txt") == "error: there is no nope.txt"
    assert box.run("write_file: nothing") == "error: say the file and what to write"
    box.run("write_file: long.txt | " + "x" * 5000)
    assert len(box.run("read_file: long.txt")) <= LONGEST + 1


# ------------------------------------------------------------------ the rest
def test_apps():
    started = []
    assert open_app("Notepad", started.append).do() == "opened" and started == ["notepad.exe"]
    for bad in ("cmd", "powershell", "notepad & calc", "notepad.exe C:/x", "regedit", ""):
        with pytest.raises(ToolError):
            open_app(bad, started.append)
    closed = []
    act = close_app("notepad", closed.append, lambda: {"notepad.exe"})
    assert act.level is Level.HIGH_IMPACT and not closed
    assert act.do() == "closing" and closed == ["notepad.exe"]
    for bad in ("paint", "file explorer", "explorer.exe"):
        with pytest.raises(ToolError):
            close_app(bad, closed.append, lambda: {"notepad.exe", "explorer.exe"})
    assert not {"cmd", "powershell", "terminal", "registry"} & set(APPS)


def test_the_computer():
    for what in ("time", "date", "battery", "disk", "ram", "processor"):
        assert computer(what).do()
    with pytest.raises(ToolError):
        computer("password")


def test_to_do(box):
    assert box.run("list_tasks:") == "nothing"
    assert box.run("add_task: buy milk") == "added" and box.run("add_task: Buy milk.") == "added"
    box.run("add_task: call mom")
    assert box.run("list_tasks:") == "buy milk, call mom"
    assert box.run("finish_task: Buy Milk") == "done" and box.run("list_tasks:") == "call mom"
    assert box.run("finish_task: fly") == "error: that is not on the list"


# ------------------------------------------------------------------ the door and the log
def test_a_bad_call_never_raises(box):
    for call in ("", ":", "nope: x", "calculator", "calculator: 1/0", "format_disk: c", "write_file:"):
        assert box.run(call).startswith("error"), call
    box.run.tools["broken"] = lambda text: Action("x", lambda: 1 / 0)
    assert box.run("broken: x") == "error: it did not work (ZeroDivisionError)"


def test_everything_is_logged(box):
    box.run("calculator: 2 + 2")
    box.run("write_file: a.txt | x")
    box.run("delete_file: a.txt")
    assert [(r["event"], r["tool"]) for r in box.log.read()] == [
        ("started", "calculator"), ("done", "calculator"), ("started", "write_file"), ("done", "write_file"), ("refused", "delete_file")]
    assert box.log.check() is None


def test_nothing_happens_if_it_cannot_be_logged(box, monkeypatch):
    def fail(*a, **k):
        raise PermissionError
    monkeypatch.setattr(box.log, "add", fail)
    assert box.run("write_file: a.txt | x").startswith("error") and not any(box.files.root.iterdir())


def test_a_changed_log_is_noticed(box):
    for i in range(4):
        box.run(f"calculator: {i} + 1")
    lines = box.log.path.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[3])
    row["summary"] = "nothing to see"
    for bad in (lines[:3] + [json.dumps(row)] + lines[4:], lines[:3] + lines[4:], lines[:3] + ["rubbish"] + lines[4:]):
        box.log.path.write_text("\n".join(bad) + "\n", encoding="utf-8")
        assert box.log.check() == 4


def test_private_things_stay_out_of_the_log(box):
    assert box.run("remember: Your name is Sam.") == "saved"
    box.run("remember: Your password is hunter2.")
    box.run("add_task: use password hunter2")
    text = box.log.path.read_text(encoding="utf-8")
    assert "Sam" not in text and "hunter2" not in text


def test_the_door_asks_nobody_by_default(box):
    run = Toolbox(box.run.tools, box.log)
    box.run("write_file: a.txt | x")
    assert run("delete_file: a.txt") == "error: you said no"


def test_the_real_paths_are_apart():
    from ultron.paths import AUDIT, MEMORY, SANDBOX, WORKSPACE
    for p in (AUDIT, MEMORY, SANDBOX):
        assert not os.path.abspath(p).startswith(os.path.abspath(WORKSPACE))


# ------------------------------------------------------------------ only what the user said is remembered
def test_invented_memories_are_refused(box):
    said = [""]
    run = toolbox(box.store, box.files, box.todo, box.log, heard=lambda: said[0])
    for text, memory, ok in [
            ("Remind me which food I like most.", "Your favorite food is cheese.", False),
            ("Pune is where I live.", "You live in London.", False), ("Pune is where I live.", "You live in Pune.", True),
            ("I could eat curry all day", "Your favorite food is curry.", True), ("I became nine years old", "You are 9 years old.", True),
            ("I'm sam", "Your name is Sam.", True), ("my aunt is called Kai.", "Your aunt is called Kai.", True),
            ("Susan is my name. Keep in mind that", "Your name is Susan.", True), ("What is my name?", "Your name is.", False),
            ("My sister's dog is Rex", "Your sister's dog is Rex.", True),
            ("Remember that my sister's name is Priya.", "Your sister is called Priya.", True),
            ("My brother’s name is Arjun", "Your brother is called Arjun.", True),
            ("My sister's name is Priya.", "Your sister is called Meera.", False)]:
        said[0] = text
        assert (run("remember: " + memory) == "saved") is ok, (text, memory)


def test_every_trained_memory_is_allowed():
    import random

    from ultron.memory.grounded import grounded
    from ultron.training.instruction_tuning import memory_tasks
    rng, bad = random.Random(3), set()
    for split in ("train", "test"):
        for _ in range(4000):
            t = memory_tasks.thing(rng, split)
            if not grounded(t["saved"], t["tell"]):
                bad.add((t["tell"], t["saved"]))
    assert not bad, sorted(bad)[:20]


# ------------------------------------------------------------------ practice and test
def practice(split, n, seed=0):
    import random

    from ultron.training.instruction_tuning import agent_tasks as A
    rng = random.Random(seed)
    for fn in A.TASKS:
        for _ in range(n):
            yield fn(rng, split)


def test_practice_shows_what_the_tools_really_do(tmp_path):
    """Every result ULTRON learns from is the one it would really get."""
    from scripts.evaluate_agent import world
    for i, ex in enumerate([*practice("train", 25), *practice("test", 25)]):
        if any(c.startswith("python") for c in ex.calls):
            continue                                     # the sandbox has its own tests
        box = world(ex.expect["setup"], tmp_path / str(i))
        assert [box(c) for c in ex.calls] == ex.results, (ex.messages, ex.calls)


def test_the_right_answers_would_score_full_marks():
    from scripts.evaluate_agent import score
    for ex in practice("test", 25):
        assert score(ex.expect, ex.calls, ex.answer)["success"], (ex.messages, ex.calls, ex.answer, ex.expect)


def test_practice_never_uses_test_wordings():
    from ultron.training.instruction_tuning import agent_tasks as A
    test = {T for w in (A.OPEN, A.CLOSE, A.WRITE, A.READ, A.DELETE, A.ADD, A.FINISH, A.CANT, A.DONT) for T in w["test"]}
    for ex in practice("train", 150, seed=5):
        q = ex.messages[-1]["content"]
        assert not any(q.startswith(t.split("{")[0]) and len(t.split("{")[0]) > 11 for t in test), q


def test_the_frozen_agent_test_fits():
    from pathlib import Path

    from ultron.training.instruction_tuning import tasks as T
    test = T.load_test(Path(__file__).parents[1] / "config" / "eval" / "agent_test_v1.json")
    assert len(test) > 250
    seen = {ex.messages[-1]["content"] for ex in practice("train", 300, seed=9)}
    assert not [ex.messages[-1]["content"] for ex in test if ex.messages[-1]["content"] in seen]


def test_new_wordings_keep_the_test_unseen():
    """The wordings added for chat v6 use no phrase from agent test v1's held-out wordings."""
    from ultron.training.instruction_tuning import agent_tasks as A
    from ultron.training.instruction_tuning import tasks as T
    for name, more in A.MORE.items():
        for w in more.split("|"):
            assert T.wording_key(w) not in T.BLOCKED, w
            assert not any(p in w.lower() for p in A.HELD_OUT_PHRASES), w
