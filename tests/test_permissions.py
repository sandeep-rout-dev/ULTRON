"""Phase 12: the user's own rules for what ULTRON may do without asking (security/rules.py)."""
import json

import pytest

from ultron.agents.toolbox import Toolbox, toolbox
from ultron.agents.tools.files import Files
from ultron.agents.tools.todo import ToDo
from ultron.security.audit import AuditLog
from ultron.security.policy import Action, Level
from ultron.security.rules import ALLOW, ASK, BY_TOOL, DEFAULT, KINDS, OFF, OUTSIDE, RUNS, Rules, choices, reads_outside


class Asker:
    def __init__(self, answer=False):
        self.answer, self.asked = answer, []

    def __call__(self, action):
        self.asked.append(action.summary)
        return self.answer


def door(tmp_path, answer=False, **extra):
    """A toolbox with one tool of each level, and the user's rules."""
    done = []

    def tool(level, name):
        return lambda text: Action(f"{name}: {text}", lambda: done.append(name) or "ok", level)
    tools = {"calculator": tool(Level.NORMAL, "calculator"), "env": tool(Level.PRIVILEGED, "env"),
             "close_app": tool(Level.HIGH_IMPACT, "close_app"), "delete_file": tool(Level.HIGH_IMPACT, "delete_file"),
             "git": tool(Level.HIGH_IMPACT, "git"), "read_file": tool(Level.NORMAL, "read_file"), **extra}
    rules, ask = Rules(tmp_path / "permissions.json"), Asker(answer)
    box = Toolbox(tools, AuditLog(tmp_path / "log.jsonl"), ask, rules)
    box.new_turn(spoken=False)
    return box, rules, ask, done


def test_with_no_rules_nothing_changes(tmp_path):
    box, rules, ask, done = door(tmp_path)
    assert box("calculator: 1") == "ok" and box("env: x") == "error: you said no" and box("close_app: x") == "error: you said no"
    assert len(ask.asked) == 2 and done == ["calculator"]


def test_every_tool_has_a_rule_and_nothing_else_does(tmp_path):
    box = toolbox(None, Files(tmp_path / "work"), ToDo(":memory:"), AuditLog(tmp_path / "log.jsonl"))
    named = {k.tool for k in KINDS}
    assert set(box.tools) - {"remember", "lookup"} <= named and named <= set(box.tools) | {"remember", "lookup"}
    assert len(named) == len(KINDS) and OUTSIDE <= named


def test_what_the_brief_requires_can_never_be_loosened():
    for tool in ["delete_file", "write_file", "install", "install_package", "setup_project", "run", "run_project",
                 "test_project", "service", "end_program", "click", "type"]:
        assert ALLOW not in choices(tool), tool
    assert choices("env") == [DEFAULT, ALLOW, OFF] and choices("calculator") == [DEFAULT, ASK, OFF]
    assert choices("no_such_tool") == [DEFAULT, OFF]


def test_a_loosened_rule_skips_the_question_and_says_so_in_the_log(tmp_path):
    box, rules, ask, done = door(tmp_path)
    rules.set("env", ALLOW)
    rules.set("close_app", ALLOW)
    assert box("env: PATH") == "ok" and box("close_app: Notepad") == "ok" and ask.asked == []
    rows = [r for r in AuditLog(tmp_path / "log.jsonl").read() if r["event"] == "started"]
    assert [r["result"] for r in rows] == ["allowed without asking, by the user's rule"] * 2


def test_loosening_stops_at_its_limit(tmp_path):
    """A commit may be loosened; a push (git at its high-impact level) may not."""
    box, rules, ask, done = door(tmp_path)
    rules.set("git", ALLOW)
    assert box("git: push") == "error: you said no" and ask.asked == ["git: push"]


def test_a_rule_the_page_could_never_set_is_ignored(tmp_path):
    box, rules, ask, done = door(tmp_path)
    (tmp_path / "permissions.json").write_text(json.dumps({"delete_file": "allow", "env": "maybe", 3: "x"}), encoding="utf-8")
    assert box("delete_file: a.txt") == "error: you said no" and box("env: x") == "error: you said no" and len(ask.asked) == 2
    with pytest.raises(ValueError):
        rules.set("delete_file", ALLOW)


@pytest.mark.parametrize("content", ["{not json", "[1, 2]", ""])
def test_a_damaged_file_means_the_safe_defaults(tmp_path, content):
    box, rules, ask, done = door(tmp_path)
    (tmp_path / "permissions.json").write_text(content, encoding="utf-8")
    assert box("env: x") == "error: you said no" and box("calculator: 1") == "ok"
    assert rules.read() == {} and rules.damaged


def test_a_spoken_request_always_asks(tmp_path):
    box, rules, ask, done = door(tmp_path)
    rules.set("env", ALLOW)
    box.new_turn(spoken=True)
    assert box("env: x") == "error: you said no" and ask.asked == ["env: x"]
    box.new_turn(spoken=False)
    assert box("env: x") == "ok"


def test_after_reading_outside_text_it_asks_again_until_the_next_request(tmp_path):
    """A file or a window could hold words meant to make ULTRON act."""
    box, rules, ask, done = door(tmp_path)
    rules.set("env", ALLOW)
    assert box("read_file: notes.txt") == "ok"
    assert box("env: x") == "error: you said no" and ask.asked == ["env: x"]
    box.new_turn()
    assert box("calculator: 1") == "ok" and box("env: x") == "ok"


def test_what_counts_as_reading_outside_text():
    read, write = Action("x", lambda: ""), Action("x", lambda: "", Level.PRIVILEGED)
    assert reads_outside("read_file", read) and reads_outside("env", read) and reads_outside("git", read)
    assert not reads_outside("env", write) and not reads_outside("git", write) and not reads_outside("server", write)
    assert all(reads_outside(t, write) for t in RUNS) and not reads_outside("calculator", read)


def test_a_toolbox_nobody_told_about_the_request_never_loosens(tmp_path):
    box, rules, ask, done = door(tmp_path)
    box.trusted = False
    rules.set("env", ALLOW)
    assert box("env: x") == "error: you said no"


def test_stricter_rules(tmp_path):
    box, rules, ask, done = door(tmp_path, answer=True)
    rules.set("calculator", ASK)
    rules.set("delete_file", OFF)
    assert box("calculator: 1") == "ok" and ask.asked == ["calculator: 1"]
    assert box("delete_file: a.txt") == "error: the user has turned this off" and ask.asked == ["calculator: 1"]
    assert "delete_file" not in done
    rows = AuditLog(tmp_path / "log.jsonl").read()
    assert rows[-1]["event"] == "refused" and "Permissions page" in rows[-1]["result"]
    rules.set("delete_file", DEFAULT)
    assert box("delete_file: a.txt") == "ok" and rules.read() == {"calculator": ASK}


def test_every_kind_is_explained():
    for k in KINDS:
        assert k.what and (k.group == "free" or k.why), k.tool
        assert (k.loosen_up_to is not None) == (k.group == "loosen")
    assert BY_TOOL["git"].loosen_up_to is Level.PRIVILEGED
