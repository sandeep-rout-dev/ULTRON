"""The user's own rules for what ULTRON may do without asking, set on the Permissions page (Phase 12).

Every kind of action can be made stricter: asked about although it is harmless, or turned off. Only a few can be made
looser, and only up to a limit, because the user's brief requires an explicit yes for deleting or replacing data,
installing software, sending anything over the internet, changing Windows' services and pressing or typing in other
programs, where a purchase or a message could be sent. Running any command or a project's own code outside the
sandbox can do all of those, so it always asks too. Windows' own administrator prompt is never touched.

A loosened rule counts only for a request the user typed, and only until ULTRON has read text from outside in that
turn (a file, a window, the encyclopedia, a command's output): that text, or a misheard word, must never be able to
act without the user's yes. ULTRON itself cannot change these rules; only the page writes them.
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path

from .policy import Action, Level

ORDER = {Level.NORMAL: 0, Level.PRIVILEGED: 1, Level.HIGH_IMPACT: 2}
DEFAULT, ASK, ALLOW, OFF = "default", "ask", "allow", "off"


@dataclass(frozen=True)
class Kind:
    tool: str
    what: str                        # in plain words, for the page
    group: str                       # "free": runs without asking; "loosen": asks, may be loosened; "always": always asks
    loosen_up_to: Level | None = None
    why: str = ""                    # why it always asks, or what loosening means


KINDS = [
    Kind("calculator", "Work out sums", "free"),
    Kind("lookup", "Look things up in the offline encyclopedia", "free"),
    Kind("remember", "Remember what you tell it", "free"),
    Kind("computer", "Check this computer: memory, disk, network, programs", "free"),
    Kind("installed", "Check whether a program is installed", "free"),
    Kind("open_app", "Open a program from the Start menu", "free"),
    Kind("list_files", "List the files in its own folder", "free"),
    Kind("read_file", "Read a file in its own folder", "free"),
    Kind("make_folder", "Make a folder in its own folder", "free"),
    Kind("add_task", "Add to the to-do list", "free"),
    Kind("list_tasks", "Read the to-do list", "free"),
    Kind("finish_task", "Tick off a to-do", "free"),
    Kind("python", "Run Python code in the sandbox", "free"),
    Kind("read_window", "Read what another program's window says", "free"),
    Kind("new_project", "Make a new project from a template", "free"),
    Kind("code", "Open a project in VS Code", "free"),
    Kind("env", "Set one of your environment variables (reading them is free)", "loosen", Level.PRIVILEGED,
         "The old value is shown and logged, so it can be put back."),
    Kind("git", "Commit a project's changes on this computer (sending them over the internet always asks)", "loosen", Level.PRIVILEGED,
         "A commit stays on this computer and can be undone."),
    Kind("server", "Start a project's web server, visible to this computer only", "loosen", Level.PRIVILEGED,
         "Nobody else can reach it, and it can be stopped."),
    Kind("close_app", "Close a program's windows", "loosen", Level.HIGH_IMPACT, "The program can still offer to save."),
    Kind("search", "Search Wikipedia", "loosen", Level.PRIVILEGED, "Wikipedia sees the words searched for and this computer's internet address."),
    Kind("browse", "Read a web page and keep its text with its source", "loosen", Level.PRIVILEGED,
         "The site sees the address and this computer's internet address. Nothing is sent but the address."),
    Kind("close_window", "Close one window", "loosen", Level.HIGH_IMPACT, "The program can still offer to save."),
    Kind("write_file", "Create a file in its own folder (replacing one always asks)", "always", None, "Replacing a file deletes what was in it."),
    Kind("delete_file", "Move a file to the Recycle Bin", "always", None, "Your brief: deleting data needs a yes."),
    Kind("run", "Run a PowerShell command (a fixed list of read-only ones is free)", "always", None,
         "A command can do anything, deleting and installing included."),
    Kind("run_project", "Run a project's own code", "always", None, "It runs outside the sandbox and can do anything."),
    Kind("test_project", "Run a project's tests", "always", None, "They run outside the sandbox and can do anything."),
    Kind("setup_project", "Download a project's packages", "always", None, "Your brief: installing software needs a yes."),
    Kind("install_package", "Download and install a package into a project", "always", None, "Your brief: installing software needs a yes."),
    Kind("fix_project", "Change a project's code to fix a slip Python names the fix for", "always", None,
         "It changes the project's code; the exact change is shown first."),
    Kind("install", "Install a program with winget", "always", None, "Your brief: installing software needs a yes."),
    Kind("service", "Start or stop a Windows service (checking one is free)", "always", None, "Your brief: system and security settings need a yes."),
    Kind("end_program", "End a program at once", "always", None, "Anything unsaved in it is lost."),
    Kind("click", "Press a button in another program", "always", None, "Your brief: it could buy, send or delete something there."),
    Kind("type", "Type into another program", "always", None, "Your brief: it could buy, send or delete something there."),
]
BY_TOOL = {k.tool: k for k in KINDS}
# tools that can bring text from outside ULTRON into the conversation when they read something; running code always can
OUTSIDE = {"lookup", "computer", "installed", "list_files", "read_file", "list_tasks", "read_window", "run", "run_project",
           "test_project", "git", "env", "service", "server", "browse", "search"}
RUNS = {"run", "run_project", "test_project"}
WEB = {"browse", "search"}


def reads_outside(tool: str, action: Action) -> bool:
    """After this, loosened rules stop counting for the rest of the request. Setting a variable, a quiet commit and
    starting a server answer only in ULTRON's own words; reading, the web, and running code do not."""
    return tool in RUNS or tool in WEB or (tool in OUTSIDE and action.level is Level.NORMAL)


def choices(tool: str) -> list[str]:
    """What the page may set for this kind of action."""
    k = BY_TOOL.get(tool)
    if k is None or k.group == "always":
        return [DEFAULT, OFF]
    if k.group == "free":
        return [DEFAULT, ASK, OFF]
    return [DEFAULT, ALLOW, OFF]


class Rules:
    """Kept in a small JSON file. A damaged or unknown entry counts as the default, which is the safe side."""

    def __init__(self, path: str | Path):
        self.path, self._lock = Path(path), threading.Lock()
        self.damaged = False

    def read(self) -> dict[str, str]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
            self.damaged = not isinstance(raw, dict)
        except (OSError, ValueError):
            raw, self.damaged = {}, True
        if not isinstance(raw, dict):
            raw = {}
        return {t: v for t, v in raw.items() if isinstance(t, str) and v in choices(t) and v != DEFAULT}

    def set(self, tool: str, value: str) -> None:
        if value not in choices(tool):
            raise ValueError(f"{value!r} is not possible for {tool}")
        with self._lock:
            rules = self.read()
            rules.pop(tool, None)
            if value != DEFAULT:
                rules[tool] = value
            self.path.parent.mkdir(parents=True, exist_ok=True)
            new = self.path.with_name(self.path.name + ".new")
            with new.open("w", encoding="utf-8") as f:
                json.dump(rules, f, indent=1, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            new.replace(self.path)

    def decide(self, tool: str, action: Action, trusted: bool) -> str:
        """ALLOW (go ahead), ASK (the user's yes first) or OFF (refused)."""
        rule = self.read().get(tool, DEFAULT)
        if rule == OFF:
            return OFF
        if action.level is Level.NORMAL:
            return ASK if rule == ASK else ALLOW
        k = BY_TOOL.get(tool)
        if rule == ALLOW and trusted and k and k.loosen_up_to and ORDER[action.level] <= ORDER[k.loosen_up_to]:
            return ALLOW
        return ASK
