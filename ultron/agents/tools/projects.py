"""Small projects in ULTRON's own folder: make one, set it up, run it, test it, read its errors.

Projects live in C:/ULTRON_DATA/workspace/projects and nowhere else. Each one has its own
Python environment (.venv). What runs is fixed by the project's kind; nothing in the
project's files can change the command.

Making files there is ULTRON's own business. Running a project's code (it is not
sandboxed), downloading packages, committing and starting a server ask first. Sending
commits to the internet (git push) is high-impact.

Fixing arbitrary bugs is beyond ULTRON's model. test_project finds the file, line and
message of the first problem and says so. It fixes only what a procedure can fix safely, and asks first:
a missing package (install_package), and, with fix_project, a slip Python itself names the fix for
("Did you mean: 'total'?"), a missing ':' after def, if, for and the like, and tabs mixed with spaces.
"""
from __future__ import annotations

import ast
import difflib
import importlib
import json
import os
import pkgutil
import re
import shutil
import socket
import subprocess
import sys
import traceback
import types
from dataclasses import dataclass
from pathlib import Path

from ...paths import WORKSPACE
from ...security.policy import Action, Level
from .base import ToolError
from .jobs import JOBS
from .templates import ALSO, KINDS, SERVED, WINDOWED, fill

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,40}")
PACKAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,80}")
# a module's name -> the package that provides it, where they differ
PROVIDES = {"yaml": "PyYAML", "PIL": "Pillow", "cv2": "opencv-python", "sklearn": "scikit-learn", "bs4": "beautifulsoup4",
            "dateutil": "python-dateutil", "dotenv": "python-dotenv", "serial": "pyserial", "Crypto": "pycryptodome"}

@dataclass
class Problem:
    file: str            # relative to the project
    line: int
    message: str         # "SyntaxError: invalid syntax"
    package: str = ""    # set when the problem is a missing package
    fixable: bool = False  # fix_project can fix it

    def __str__(self) -> str:
        return f"{self.file} line {self.line}: {self.message}"


FRAME = re.compile(r'^\s*File "([^"]+)", line (\d+)', re.M)
ERROR_LINE = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Warning|Exit)\b.*)$", re.M)
# a syntax error in the file Python was asked to run has no "Traceback" line before it
BARE = re.compile(r'^\s*File "[^"]+", line \d+\n(?:.*\n){0,3}?(?:SyntaxError|IndentationError|TabError)\b', re.M)


def diagnose(output: str, root: Path) -> Problem | None:
    """The first problem in a Python run's output: the deepest place in the project's own files, and its message."""
    start = output.find("Traceback (most recent call last):")
    if start < 0:
        bare = BARE.search(output)
        if not bare:
            return None
        start = bare.start()
    block = output[start:]
    end = ERROR_LINE.search(block, block.find("\n") + 1)
    if not end:
        return None
    root = Path(root).resolve()
    message = end.group(1).strip().replace(str(root) + os.sep, "")       # the project's own paths, shortly
    ours = []
    for m in FRAME.finditer(block, 0, end.start()):
        try:
            p = Path(m.group(1)).resolve()
        except OSError:
            continue
        if p.is_relative_to(root) and ".venv" not in p.relative_to(root).parts:
            ours.append((p.relative_to(root).as_posix(), int(m.group(2))))
    if not ours:
        return None
    file, line = ours[-1]
    problem = Problem(file, line, message)
    problem.fixable = plan_fix(problem, root) is not None
    missing = re.match(r"ModuleNotFoundError: No module named '([\w.]+)'", message)
    if missing and not problem.fixable:
        top = missing.group(1).split(".")[0]
        # a misspelt standard module or one of the project's own is not a package to download: a package with
        # that name on PyPI would be someone else's
        own = {q.stem for q in root.glob("*.py")} | {q.name for q in root.iterdir() if q.is_dir()}
        if top not in sys.stdlib_module_names and not difflib.get_close_matches(top, own, n=1, cutoff=0.75):
            problem.package = PROVIDES.get(top, top)
    return problem


@dataclass
class Fix:
    file: str
    says: str            # what changes, in plain words
    before: bytes
    after: bytes


BLOCK = re.compile(r"\s*(?:async\s+)?(?:def|class|if|elif|else|for|while|try|except|finally|with|match|case)\b")
SUGGESTED = [   # Python's own "Did you mean" suggestions; the pattern finds the wrong name in the line
    (re.compile(r"^NameError: name '(\w+)' is not defined\. Did you mean: '(\w+)'\?$"), r"(?<![\w.]){}\b"),
    (re.compile(r"^AttributeError: .* has no attribute '(\w+)'\. Did you mean: '(\w+)'\?$"), r"(?<=\.){}\b"),
    (re.compile(r"^ImportError: cannot import name '(\w+)' from .*\. Did you mean: '(\w+)'\?$"), r"(?<![\w.]){}\b"),
]


NO_IMPORT = {"antigravity", "this", "__hello__", "__phello__", "idlelib", "turtledemo"}     # importing these does things


def suggest(wrong: str, names) -> str | None:
    """Python's own "Did you mean" for a wrong name among these names (its suggestion code, nothing run)."""
    room = types.SimpleNamespace(**{n: None for n in set(names) if n.isidentifier() and n != wrong})
    text = "".join(traceback.format_exception_only(AttributeError(wrong, name=wrong, obj=room)))
    m = re.search(r"Did you mean: '(\w+)'\?", text)
    return m.group(1) if m else None


def _own_names(path: Path) -> set[str] | None:
    """The names a project file of ours defines at the top, read without running it."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError, ValueError):
        return None
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                names |= {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split(".")[0] for a in node.names}
    return names


def _module_names(module: str, root: Path) -> set[str] | None:
    """What a module offers: read from the project's own file, or, for Python's standard library, imported."""
    own = Path(root) / (module.replace(".", "/") + ".py")
    if own.is_file():
        return _own_names(own)
    top = module.split(".")[0]
    if top in sys.stdlib_module_names and top not in NO_IMPORT:
        try:
            return set(dir(importlib.import_module(module)))
        except Exception:                                    # noqa: BLE001 - a standard module that won't import here
            return None
    return None


def _modules_near(module: str, root: Path) -> tuple[str, str] | None:
    """For 'No module named x.y': the part that is misspelt and what it should be, if Python's suggestion finds one
    among the project's own modules, or the submodules of a standard package."""
    parts = module.split(".")
    if len(parts) == 1:
        if module in sys.stdlib_module_names:
            return None
        own = {p.stem for p in Path(root).glob("*.py")} | {p.name for p in Path(root).iterdir()
                                                          if p.is_dir() and (p / "__init__.py").is_file()}
        right = suggest(module, own)
        return (module, right) if right else None
    parent, wrong = ".".join(parts[:-1]), parts[-1]
    if parts[0] not in sys.stdlib_module_names or parts[0] in NO_IMPORT:
        return None
    try:
        where = importlib.import_module(parent).__path__
    except Exception:                                        # noqa: BLE001
        return None
    right = suggest(wrong, [m.name for m in pkgutil.iter_modules(where)])
    return (wrong, right) if right else None


def plan_fix(problem: Problem, root: Path) -> Fix | None:
    """The change that fixes the problem, if a procedure can make it safely; None if not."""
    path = Path(root) / problem.file
    try:
        before = path.read_bytes()
        text = before.decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    lines = text.splitlines(keepends=True)
    if problem.message.startswith("TabError"):
        fixed = [re.sub(r"^[ \t]+", lambda m: m.group(0).replace("\t", "    "), ln) for ln in lines]
        if fixed == lines:
            return None
        return Fix(problem.file, f"in {problem.file}, the tabs at the start of lines become 4 spaces each",
                   before, "".join(fixed).encode("utf-8"))
    if not 1 <= problem.line <= len(lines):
        return None
    old = lines[problem.line - 1]
    body = old.rstrip("\r\n")
    end = old[len(body):]
    new = None
    message = problem.message
    if message == "SyntaxError: expected ':'":
        if BLOCK.match(body) and "#" not in body and not body.rstrip().endswith(":"):
            new = body.rstrip() + ":"
    else:
        # unittest drops Python's suggestion for an import that fails while loading a test file: ask Python's
        # suggestion code the same question
        unsaid = re.match(r"^ImportError: cannot import name '(\w+)' from '([\w.]+)'", message)
        if unsaid and "Did you mean" not in message:
            right = suggest(unsaid.group(1), _module_names(unsaid.group(2), root) or ())
            if right:
                message = f"{message}. Did you mean: '{right}'?"
        missing = re.match(r"^ModuleNotFoundError: No module named '([\w.]+)'", message)
        if missing:
            near = _modules_near(missing.group(1), root)
            if near and re.match(r"\s*(from|import)\s", body):
                changed, n = re.subn(r"(?<![\w]){}\b".format(re.escape(near[0])), near[1], body)
                new = changed if n else None
        for pattern, find in SUGGESTED:
            m = pattern.match(message)
            if m:
                wrong, right = m.groups()
                changed, n = re.subn(find.format(re.escape(wrong)), right, body)
                if n:
                    new = changed
                break
    if new is None or new == body:
        return None
    lines[problem.line - 1] = new + end
    return Fix(problem.file, f"in {problem.file} line {problem.line}, `{body.strip()}` becomes `{new.strip()}`",
               before, "".join(lines).encode("utf-8"))


def _utf8() -> dict:
    """A project's code prints in UTF-8, so a print can't fail on Windows' console code page."""
    return {**os.environ, "PYTHONUTF8": "1"}


def _free_port(first: int = 8000) -> int:
    for port in range(first, first + 100):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise ToolError("no port is free")


class Projects:
    def __init__(self, root: str | Path = WORKSPACE / "projects", jobs=JOBS, python: str = sys.executable):
        self.root, self.jobs, self.python = Path(root).resolve(), jobs, python     # made with the first project
        self.servers: dict[str, int] = {}
        self.last: dict[str, Problem] = {}          # the last error each project stopped with, for fix_project

    # ---- finding ----
    def _name(self, text: str) -> str:
        name = text.strip().strip("\"'")
        if not NAME.fullmatch(name):
            raise ToolError("project names use letters, numbers, - and _")
        return name

    def folder(self, text: str) -> Path:
        p = self.root / self._name(text)
        if not (p / "ultron.json").is_file():
            raise ToolError(f"there is no project called {text.strip()}")
        return p

    def kind(self, folder: Path) -> str:
        kind = json.loads((folder / "ultron.json").read_text(encoding="utf-8")).get("kind")
        if kind not in KINDS:
            raise ToolError("I don't know how to work with that project")
        return kind

    def venv_python(self, folder: Path) -> Path:
        p = folder / ".venv" / "Scripts" / "python.exe"
        if not p.is_file():
            raise ToolError(f"{folder.name} has no environment yet; set it up first")
        return p

    def _two(self, text: str) -> tuple[Path, str]:
        name, bar, rest = text.partition("|")
        if not bar:
            name, _, rest = text.strip().partition(" ")
        return self.folder(name), rest.strip()

    # ---- tools ----
    def new(self, text: str) -> Action:
        """'python hello', 'web my-site', 'api notes', 'desktop todo' or 'shop corner-shop'"""
        words = text.split()
        if len(words) < 2:
            raise ToolError("say the kind (python, web, api, desktop or shop) and a name, like 'python hello'")
        kind = " ".join(words[:-1]).lower()
        kind = ALSO.get(kind, kind)
        if kind not in KINDS:
            raise ToolError("I can make python, web, api, desktop or shop projects")
        name = self._name(words[-1])
        folder = self.root / name
        if folder.exists():
            raise ToolError(f"there is already a project called {name}")

        def do():
            folder.mkdir(parents=True)
            for file, body in KINDS[kind].items():
                (folder / file).write_text(fill(body, name), encoding="utf-8")
            (folder / "ultron.json").write_text(json.dumps({"kind": kind}), encoding="utf-8")
            code, out = self.jobs.run([self.python, "-m", "venv", ".venv"], cwd=folder, timeout=300)
            if code:
                raise ToolError("the project was made, but its environment was not: " + out.strip()[-120:])
            return f"made {kind} project {name}"
        return Action(f"Make a new {kind} project called {name} in {self.root}", do)

    def setup(self, text: str) -> Action:
        """Make its environment if it has none, and install what requirements.txt lists."""
        folder = self.folder(text)
        wanted = [line.strip() for line in (folder / "requirements.txt").read_text(encoding="utf-8").splitlines()
                  if line.strip() and not line.startswith("#")] if (folder / "requirements.txt").is_file() else []
        bad = [w for w in wanted if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*([<>=!~]=?[\w.*]+)?", w)]
        if bad:
            raise ToolError(f"requirements.txt has a line I won't install: {bad[0]}")

        def do():
            if not (folder / ".venv" / "Scripts" / "python.exe").is_file():
                code, out = self.jobs.run([self.python, "-m", "venv", ".venv"], cwd=folder, timeout=300)
                if code:
                    raise ToolError("the environment could not be made: " + out.strip()[-120:])
            if wanted:
                code, out = self.jobs.run([str(self.venv_python(folder)), "-m", "pip", "install",
                                           "--disable-pip-version-check", *wanted], cwd=folder, timeout=900)
                if code:
                    raise ToolError("installing failed: " + out.strip()[-160:])
            return f"{folder.name} is set up" + (f" with {', '.join(wanted)}" if wanted else "")
        if wanted:
            return Action(f"Download and install {', '.join(wanted)} from PyPI into {folder.name}'s environment",
                          do, Level.PRIVILEGED)
        return Action(f"Set up {folder.name}'s environment", do)

    def run(self, text: str) -> Action:
        folder = self.folder(text)
        kind = self.kind(folder)
        if kind == "web":
            raise ToolError(f"{folder.name} is a web page; start its server instead")
        if kind in SERVED:
            raise ToolError(f"{folder.name} runs as a server; start its server instead")
        python = self.venv_python(folder)
        if kind in WINDOWED:
            def show():
                self.jobs.start(f"app:{folder.name}", [str(python), "main.py"], cwd=folder, log=folder / "app.log")
                return f"opened {folder.name}'s window"
            return Action(f"Open {folder.name}'s window by running its main.py (its code runs outside the sandbox)",
                          show, Level.PRIVILEGED)

        def do():
            code, out = self.jobs.run([str(python), "main.py"], cwd=folder, timeout=60, env=_utf8())
            problem = diagnose(out, folder) if code else None
            if problem:
                self.last[folder.name] = problem
                return f"it stopped with an error: {problem}" + self._advice(folder, problem)
            self.last.pop(folder.name, None)
            return (f"exit code {code}: " if code else "") + (out.strip()[-400:] or "it ran and printed nothing")
        return Action(f"Run {folder.name}'s main.py (its code runs outside the sandbox)", do, Level.PRIVILEGED)

    def test(self, text: str) -> Action:
        folder = self.folder(text)
        python = self.venv_python(folder)

        def do():
            code, out = self.jobs.run([str(python), "-m", "unittest", "-v"], cwd=folder, timeout=300, env=_utf8())
            ran = re.search(r"^Ran (\d+) tests?", out, re.M)
            if code == 0:
                self.last.pop(folder.name, None)
                return f"all {ran.group(1) if ran else 'the'} tests passed"
            problem = diagnose(out, folder)
            self.last.pop(folder.name, None)
            if problem:
                self.last[folder.name] = problem
                return f"failed: {problem}" + self._advice(folder, problem)
            return "failed: " + (out.strip()[-200:] or f"exit code {code}")
        return Action(f"Run {folder.name}'s tests (its code runs outside the sandbox)", do, Level.PRIVILEGED)

    def _advice(self, folder: Path, problem: Problem) -> str:
        stop = " " if str(problem).endswith(("?", ".", "!")) else ". "
        if problem.package:
            return f"{stop}Missing package {problem.package}; to fix: install_package: {folder.name} | {problem.package}"
        if problem.fixable:
            return f"{stop}I can fix this one: fix_project: {folder.name}"
        return ""

    def fix(self, text: str) -> Action:
        """Fix the last error test_project or run_project found, if a procedure can fix it safely. Asks first."""
        folder = self.folder(text)
        problem = self.last.get(folder.name)
        if problem is None:
            raise ToolError(f"I have no error from {folder.name} to fix; test it first")
        if problem.package:
            raise ToolError(f"the problem is the missing package {problem.package}; "
                            f"to fix: install_package: {folder.name} | {problem.package}")
        change = plan_fix(problem, folder)
        if change is None:
            raise ToolError(f"I can't fix that one myself: {problem}")

        def do():
            path = folder / change.file
            if path.read_bytes() != change.before:
                raise ToolError(f"{change.file} has changed since the error; test it again first")
            path.write_bytes(change.after)
            self.last.pop(folder.name, None)
            return f"fixed: {change.says}. Test it again to check"
        return Action(f"Change {folder.name}'s code: {change.says}", do, Level.PRIVILEGED)

    def install_package(self, text: str) -> Action:
        """'hello | requests'"""
        folder, package = self._two(text)
        if not PACKAGE.fullmatch(package):
            raise ToolError("which package?")
        python = self.venv_python(folder)

        def do():
            code, out = self.jobs.run([str(python), "-m", "pip", "install", "--disable-pip-version-check", package],
                                      cwd=folder, timeout=900)
            if code:
                raise ToolError(f"{package} was not installed: " + out.strip()[-160:])
            req = folder / "requirements.txt"
            have = req.read_text(encoding="utf-8").splitlines() if req.is_file() else []
            if package.lower() not in (h.strip().lower() for h in have):
                req.write_text("\n".join([*(h for h in have if h.strip()), package]) + "\n", encoding="utf-8")
            return f"installed {package} in {folder.name} and added it to requirements.txt"
        return Action(f"Download and install the package {package} from PyPI into {folder.name}'s environment",
                      do, Level.PRIVILEGED)

    def code(self, text: str) -> Action:
        """Open a project in VS Code."""
        folder = self.folder(text)

        def do():
            path = shutil.which("code")
            if not path:
                raise ToolError("VS Code is not on this computer")
            subprocess.Popen(["cmd", "/c", path, str(folder)], creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return f"opened {folder.name} in VS Code"
        return Action(f"Open {folder.name} in VS Code", do)

    GIT_LOOK = {"status": ["status", "--short", "--branch"], "log": ["log", "--oneline", "-10"], "diff": ["diff", "--stat"]}

    def git(self, text: str) -> Action:
        """'hello status', 'hello init', 'hello commit fix the sum', 'hello push'"""
        folder, rest = self._two(text)
        verb, _, message = rest.partition(" ")
        verb, message = verb.lower(), message.strip().strip("\"'")

        def git(*args, timeout=120):
            code, out = self.jobs.run(["git", *args], cwd=folder, timeout=timeout)
            if code:
                raise ToolError(out.strip()[-200:] or f"git failed (exit code {code})")
            return out.strip()
        if verb in self.GIT_LOOK:
            return Action(f"git {verb} in {folder.name}", lambda: git(*self.GIT_LOOK[verb]) or "nothing to show")
        if verb == "init":
            return Action(f"Start a git repository in {folder.name}", lambda: git("init", "-q") or "started")
        if verb == "commit":
            if not message or len(message) > 200 or "\n" in message:
                raise ToolError("what should the commit message say?")

            def commit():
                git("add", "-A")
                return git("commit", "-q", "-m", message) or "committed"
            return Action(f"Commit everything in {folder.name} with the message \"{message}\"", commit, Level.PRIVILEGED)
        if verb == "push":
            code, url = self.jobs.run(["git", "remote", "get-url", "origin"], cwd=folder, timeout=30)
            if code or not url.strip():
                raise ToolError(f"{folder.name} has nowhere to push to")
            return Action(f"Send {folder.name}'s commits over the internet to {url.strip()}",
                          lambda: git("push", "origin", "HEAD", timeout=300) or "pushed", Level.HIGH_IMPACT)
        raise ToolError("I can do git status, log, diff, init, commit and push")

    def server(self, text: str) -> Action:
        """'start my-site', 'stop my-site', 'list'"""
        verb, _, name = text.strip().partition(" ")
        verb = verb.lower()
        if verb == "list":
            return Action("List running servers", lambda: ", ".join(
                f"{n} on http://127.0.0.1:{p}" for n, p in self.servers.items() if f"server:{n}" in self.jobs.running())
                or "none")
        if verb not in ("start", "stop"):
            raise ToolError("say start, stop or list")
        folder = self.folder(name)
        key = f"server:{folder.name}"
        if verb == "stop":
            return Action(f"Stop {folder.name}'s server",
                          lambda: "stopped" if self.jobs.stop(key) else f"{folder.name}'s server was not running")
        kind = self.kind(folder)
        if kind not in SERVED:
            raise ToolError(f"{folder.name} has no server; run it instead")
        port = _free_port()
        if kind == "web":
            argv = [self.python, "-m", "http.server", str(port), "--bind", "127.0.0.1"]
        else:                                     # its own app.py, which listens on 127.0.0.1 only
            argv = [str(self.venv_python(folder)), "app.py", str(port)]

        def do():
            self.jobs.start(key, argv, cwd=folder, log=folder / "server.log")
            self.servers[folder.name] = port
            return f"serving {folder.name} at http://127.0.0.1:{port} (only this computer can see it)"
        return Action(f"Start a web server for {folder.name} at http://127.0.0.1:{port}, visible to this computer only",
                      do, Level.PRIVILEGED)


__all__ = ["Projects", "Problem", "Fix", "diagnose", "plan_fix", "suggest", "KINDS", "ALSO"]
