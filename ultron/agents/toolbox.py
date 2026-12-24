"""Everything ULTRON can do, behind one door.

ULTRON writes "write_file: notes.txt | milk". The toolbox works out what that would
do, asks the user if it needs to, logs it, does it, and logs how it went. There is no
other way for ULTRON to act.
"""
from __future__ import annotations

from typing import Callable

from ..memory import MemoryStore, remember_tool
from ..memory.grounded import grounded
from ..security.audit import AuditLog
from ..security.policy import Action, Approve, Level, nobody
from ..security.rules import ALLOW, OFF, Rules, reads_outside
from .browser import Browser
from .tools import calculate
from .tools.base import ToolError
from .tools.commands import run
from .tools.computer import close_app, computer, end_program, installed, open_app
from .tools.files import Files
from .tools.installs import install
from .tools.projects import Projects
from .tools.settings import env, service
from .tools.windows import click, close_window, read_window, type_text
from .tools.todo import ToDo

LONGEST = 240           # characters of a result; ULTRON's whole window is about 2,000
Tool = Callable[[str], Action]


def simple(name: str, fn: Callable[[str], str], private: bool = False) -> Tool:
    """A tool that only ever does harmless things. A private one's text is kept out of the log."""
    return lambda text: Action(name if private else f"{name}: {text}", lambda: fn(text))


def python(text: str) -> Action:
    from .tools.sandbox import python as run             # only loads on Windows
    return run(text)


class Toolbox:
    def __init__(self, tools: dict[str, Tool], log: AuditLog, approve: Approve = nobody, rules: Rules | None = None):
        self.tools, self.log, self.approve, self.rules = tools, log, approve, rules
        self.trusted = False                             # until new_turn() says the request was typed

    def new_turn(self, spoken: bool = False) -> None:
        """A new request from the user. The user's loosened rules count only for typed ones (see security/rules.py)."""
        self.trusted = not spoken

    def __call__(self, call: str) -> str:
        """Never raises: ULTRON is told what went wrong, and so is the user."""
        name, _, text = call.partition(":")
        name, text = name.strip().lower(), text.strip()
        make = self.tools.get(name)
        if make is None:
            return "error: there is no such tool"
        action = Action(name, lambda: "")                # until we know more
        try:
            action = make(text)
            if self.rules is not None:
                rule = self.rules.decide(name, action, self.trusted)
            else:
                rule = ALLOW if action.level is Level.NORMAL else "ask"
            if rule == OFF:
                self.log.add("refused", name, action.level.value, action.summary, "turned off on the Permissions page")
                return "error: the user has turned this off"
            asked = rule != ALLOW
            ok = not asked or self.approve(action) is True
            loosened = not asked and action.level is not Level.NORMAL
            self.log.add("started" if ok else "refused", name, action.level.value, action.summary,
                         "allowed without asking, by the user's rule" if loosened else "the user said yes" if asked and ok else "")
            if not ok:
                return "error: you said no"
            if reads_outside(name, action):
                self.trusted = False                     # what comes back may be anybody's words
            result = action.do()
        except ToolError as e:
            result = f"error: {e}"
        except Exception as e:                           # a fault in a tool must not end the conversation
            result = f"error: it did not work ({type(e).__name__})"
        if len(result) > LONGEST:
            result = result[:LONGEST] + "…"
        private = name == "remember"
        try:
            self.log.add("failed" if result.startswith("error") else "done", name, action.level.value, action.summary,
                         "" if private else result)
        except OSError:
            return "error: the log could not be written"
        return result


def toolbox(store: MemoryStore | None, files: Files, todo: ToDo, log: AuditLog, approve: Approve = nobody,
            heard: Callable[[], str] | None = None, book=None, projects: Projects | None = None, rules: Rules | None = None,
            web: Browser | None = None) -> Toolbox:
    """heard gives what the user has said; only that can be remembered. book is the encyclopedia, if there is one.
    Projects live in a projects folder inside files' folder unless given."""
    projects = projects or Projects(files.root / "projects")
    web = web or Browser(files.root / "research")
    tools = {
        "calculator": simple("calculator", calculate),
        "computer": computer, "open_app": open_app, "close_app": close_app,
        "list_files": files.list, "read_file": files.read, "write_file": files.write, "make_folder": files.folder,
        "delete_file": files.delete,
        "add_task": todo.add, "list_tasks": todo.list, "finish_task": todo.finish,
        "python": python,
        # Phase 13: the computer itself
        "installed": installed, "end_program": end_program,
        "read_window": read_window, "click": click, "type": type_text, "close_window": close_window,
        "run": lambda text: run(text, files.root), "install": install, "env": env, "service": service,
        "new_project": projects.new, "setup_project": projects.setup, "run_project": projects.run,
        "test_project": projects.test, "install_package": projects.install_package, "fix_project": projects.fix,
        "code": projects.code, "git": projects.git, "server": projects.server,
        "browse": web.browse, "search": web.search,                     # the web, one page at a time
    }
    if store:
        save = remember_tool(store)

        def remember(text: str) -> str:
            if heard and not grounded(text, heard()):
                raise ToolError("the user did not say that")
            return save(text)
        tools["remember"] = simple("remember", remember, private=True)       # so deleting a memory really deletes it
    if book is not None:
        from ..knowledge import lookup_tool
        tools["lookup"] = lookup_tool(book)
    return Toolbox(tools, log, approve, rules)
