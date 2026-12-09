"""Small projects in ULTRON's own folder: make one, set it up, run it, test it, read its errors.

Projects live in C:/ULTRON_DATA/workspace/projects and nowhere else. Each one has its own
Python environment (.venv). What runs is fixed by the project's kind; nothing in the
project's files can change the command.

Making files there is ULTRON's own business. Running a project's code (it is not
sandboxed), downloading packages, committing and starting a server ask first. Sending
commits to the internet (git push) is high-impact.

Fixing arbitrary bugs is beyond ULTRON's model. test_project finds the file, line and
message of the first problem and says so. The one fix it knows is a missing package.
"""
from __future__ import annotations

import json
import re
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from ...paths import WORKSPACE
from ...security.policy import Action, Level
from .base import ToolError
from .jobs import JOBS

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,40}")
PACKAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,80}")
# a module's name -> the package that provides it, where they differ
PROVIDES = {"yaml": "PyYAML", "PIL": "Pillow", "cv2": "opencv-python", "sklearn": "scikit-learn", "bs4": "beautifulsoup4",
            "dateutil": "python-dateutil", "dotenv": "python-dotenv", "serial": "pyserial", "Crypto": "pycryptodome"}

PYTHON_FILES = {
    "main.py": '''def add(a, b):
    return a + b


if __name__ == "__main__":
    print("Hello from {name}! 2 + 3 =", add(2, 3))
''',
    "test_main.py": '''import unittest

from main import add


class TestMain(unittest.TestCase):
    def test_add(self):
        self.assertEqual(add(2, 3), 5)


if __name__ == "__main__":
    unittest.main()
''',
    "requirements.txt": "",
    "README.md": "# {name}\n\nMade by ULTRON. Run: `python main.py`. Test: `python -m unittest -v`.\n",
    ".gitignore": ".venv/\n__pycache__/\n*.log\n",
}
WEB_FILES = {
    "index.html": '''<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>{name}</title>
  <link rel="stylesheet" href="style.css">
</head>
<body>
  <h1>{name}</h1>
  <p>Made by ULTRON.</p>
</body>
</html>
''',
    "style.css": "body {{ font-family: sans-serif; margin: 3rem; }}\n",
    "test_site.py": '''import unittest
from pathlib import Path


class TestSite(unittest.TestCase):
    def test_page_has_a_title(self):
        self.assertIn("<title>", Path(__file__).with_name("index.html").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
''',
    "requirements.txt": "",
    "README.md": "# {name}\n\nMade by ULTRON. A web page; ULTRON can serve it on this computer only.\n",
    ".gitignore": ".venv/\n__pycache__/\n*.log\n",
}
KINDS = {"python": PYTHON_FILES, "web": WEB_FILES}
ALSO = {"py": "python", "python app": "python", "website": "web", "site": "web", "web page": "web", "html": "web"}


@dataclass
class Problem:
    file: str            # relative to the project
    line: int
    message: str         # "SyntaxError: invalid syntax"
    package: str = ""    # set when the problem is a missing package

    def __str__(self) -> str:
        return f"{self.file} line {self.line}: {self.message}"


FRAME = re.compile(r'^\s*File "([^"]+)", line (\d+)', re.M)
ERROR_LINE = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Warning|Exit)\b.*)$", re.M)


def diagnose(output: str, root: Path) -> Problem | None:
    """The first problem in a Python run's output: the deepest place in the project's own files, and its message."""
    start = output.find("Traceback (most recent call last):")
    if start < 0:
        return None
    block = output[start:]
    end = ERROR_LINE.search(block, block.find("\n") + 1)
    if not end:
        return None
    message = end.group(1).strip()
    root = Path(root).resolve()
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
    package = ""
    missing = re.match(r"ModuleNotFoundError: No module named '([\w.]+)'", message)
    if missing:
        module = missing.group(1).split(".")[0]
        package = PROVIDES.get(module, module)
    return Problem(file, line, message, package)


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
        """'python hello' or 'web my-site'"""
        words = text.split()
        if len(words) < 2:
            raise ToolError("say the kind (python or web) and a name, like 'python hello'")
        kind = " ".join(words[:-1]).lower()
        kind = ALSO.get(kind, kind)
        if kind not in KINDS:
            raise ToolError("I can make python or web projects")
        name = self._name(words[-1])
        folder = self.root / name
        if folder.exists():
            raise ToolError(f"there is already a project called {name}")

        def do():
            folder.mkdir(parents=True)
            for file, body in KINDS[kind].items():
                (folder / file).write_text(body.format(name=name), encoding="utf-8")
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
        if self.kind(folder) != "python":
            raise ToolError(f"{folder.name} is a web page; start its server instead")
        python = self.venv_python(folder)

        def do():
            code, out = self.jobs.run([str(python), "main.py"], cwd=folder, timeout=60)
            problem = diagnose(out, folder) if code else None
            if problem:
                return f"it stopped with an error: {problem}" + self._advice(folder, problem)
            return (f"exit code {code}: " if code else "") + (out.strip()[-400:] or "it ran and printed nothing")
        return Action(f"Run {folder.name}'s main.py (its code runs outside the sandbox)", do, Level.PRIVILEGED)

    def test(self, text: str) -> Action:
        folder = self.folder(text)
        python = self.venv_python(folder)

        def do():
            code, out = self.jobs.run([str(python), "-m", "unittest", "-v"], cwd=folder, timeout=300)
            ran = re.search(r"^Ran (\d+) tests?", out, re.M)
            if code == 0:
                return f"all {ran.group(1) if ran else 'the'} tests passed"
            problem = diagnose(out, folder)
            if problem:
                return f"failed: {problem}" + self._advice(folder, problem)
            return "failed: " + (out.strip()[-200:] or f"exit code {code}")
        return Action(f"Run {folder.name}'s tests (its code runs outside the sandbox)", do, Level.PRIVILEGED)

    def _advice(self, folder: Path, problem: Problem) -> str:
        if problem.package:
            return f". Missing package {problem.package}; to fix: install_package: {folder.name} | {problem.package}"
        return ""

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
        if self.kind(folder) != "web":
            raise ToolError(f"{folder.name} has no server; run it instead")
        port = _free_port()

        def do():
            self.jobs.start(key, [self.python, "-m", "http.server", str(port), "--bind", "127.0.0.1"], cwd=folder,
                            log=folder / "server.log")
            self.servers[folder.name] = port
            return f"serving {folder.name} at http://127.0.0.1:{port} (only this computer can see it)"
        return Action(f"Start a web server for {folder.name} at http://127.0.0.1:{port}, visible to this computer only",
                      do, Level.PRIVILEGED)


__all__ = ["Projects", "Problem", "diagnose", "KINDS"]
