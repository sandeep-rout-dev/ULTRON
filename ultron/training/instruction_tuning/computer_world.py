"""A stand-in computer for Phase 13 practice and scoring.

The tools are the real ones: the real toolbox, the real permission questions, the real
refusals, the real error-reading. Only their surroundings are stand-ins, described by a
setup: which programs and windows exist, what commands print, what winget's catalogue has,
what a project's tests print. Practice results are made by running the calls here, so every
result ULTRON learns from is one the tools would really give.

    setup = {"menu": {"spotify": "Spotify"}, "procs": {"chrome.exe": 3}, "approve": True, ...}
"""
from __future__ import annotations

import json
from pathlib import Path

from ...agents.browser import Browser
from ...agents.toolbox import Toolbox, toolbox
from ...agents.tools import computer as pc
from ...agents.tools.base import ToolError
from ...agents.tools.commands import LOOK_ONLY, run
from ...agents.tools.files import Files
from ...agents.tools.installs import install
from ...agents.tools.projects import KINDS, Projects
from ...agents.tools.templates import fill
from ...agents.tools.settings import env, service
from ...agents.tools.todo import ToDo
from ...agents.tools.windows import Control, Window, click, close_window, read_window, type_text
from ...security.audit import AuditLog
from ...security.policy import Action

COMMAND_OF = {tuple(v): k for k, v in LOOK_ONLY.items()}


class _Proc:
    def __init__(self, pid, name, effects):
        self.pid, self.info, self._effects = pid, {"name": name}, effects

    def kill(self):
        self._effects["ended"].append(self.info["name"])


class _Jobs:
    """Commands and project runs print what the setup says."""

    def __init__(self, setup: dict, effects: dict):
        self.setup, self.effects = setup, effects
        self.tests = list(setup.get("test_out", []))
        self.servers: list[str] = []

    def run(self, argv, cwd=None, timeout=120, env=None):
        argv = list(argv)
        if argv[:1] == ["powershell"]:
            return 0, self.setup.get("outputs", {}).get(" ".join(argv[-1].split()).lower(), "")
        if tuple(argv) in COMMAND_OF:
            return 0, self.setup.get("outputs", {}).get(COMMAND_OF[tuple(argv)], "")
        if argv[1:3] == ["-m", "venv"]:
            (Path(cwd) / ".venv" / "Scripts").mkdir(parents=True, exist_ok=True)
            (Path(cwd) / ".venv" / "Scripts" / "python.exe").write_text("")
            return 0, ""
        if argv[1:3] == ["-m", "pip"]:
            self.effects["pip"].append(argv[-1])
            return 0, "Successfully installed " + argv[-1]
        if argv[1:3] == ["-m", "unittest"]:
            out = (self.tests.pop(0) if self.tests else "Ran 1 test\n\nOK").replace("{root}", str(cwd))
            return (0 if out.rstrip().endswith("OK") else 1), out
        if argv[1:] == ["main.py"]:
            return 0, self.setup.get("run_out", "")
        if argv[0] == "git":
            if argv[1:3] == ["remote", "get-url"]:
                remote = self.setup.get("remote", "")
                return (0, remote) if remote else (2, "error: No such remote 'origin'")
            self.effects["git"].append(" ".join(argv[1:3]))
            return 0, self.setup.get("git_out", {}).get(argv[1], "")
        return 0, ""

    def start(self, key, argv, cwd=None, log=None):
        self.servers.append(key)
        self.effects["started"].append(key)

    def stop(self, key):
        if key in self.servers:
            self.servers.remove(key)
            return True
        return False

    def running(self):
        return list(self.servers)


def world(setup: dict, folder: Path) -> tuple[Toolbox, dict]:
    """(the toolbox, what it did). folder must be empty and throwaway."""
    effects = {k: [] for k in ("ended", "pressed", "typed", "closed", "installed", "pip", "git", "started", "env", "services")}
    files = Files(folder / "files", recycle=lambda p: p.unlink())
    answers = setup.get("approve", False)
    answers = iter(answers) if isinstance(answers, list) else None

    def approve(action):                 # True, False, or one answer per question in turn
        return next(answers, False) if answers is not None else setup.get("approve", False)
    box = toolbox(None, files, ToDo(":memory:"), AuditLog(folder / "log.jsonl"), approve)
    jobs = _Jobs(setup, effects)

    menu = {k.lower(): (v, f"{v}!App") for k, v in setup.get("menu", {}).items()}
    missing = {pc.APPS[a][0] for a in setup.get("missing", []) if a in pc.APPS}

    def start(target):
        if target in missing:
            raise OSError
    box.tools["open_app"] = lambda t: pc.open_app(t, start, lambda: menu)
    running = {pc.APPS[a][1] for a in setup.get("running", []) if a in pc.APPS}
    box.tools["close_app"] = lambda t: pc.close_app(t, lambda p: effects["closed"].append(p), lambda: running)

    def check(text):
        real, what = pc.computer(text), text.strip().lower()
        what = pc.ALSO.get(what, what)
        return Action(real.summary, lambda: setup.get("facts", {}).get(what) or "I can't tell")
    box.tools["computer"] = check
    which = setup.get("which", {})
    box.tools["installed"] = lambda t: pc.installed(t, lambda n: which.get(n), lambda: menu)
    procs = [_Proc(100 + i, name, effects) for name, n in setup.get("procs", {}).items() for i in range(n)]
    box.tools["end_program"] = lambda t: pc.end_program(
        t, lambda n: [p for p in procs if p.info["name"].lower() in (n, n + ".exe")], lambda: set())

    def windows():
        out = []
        for i, w in enumerate(setup.get("windows", [])):
            def controls(w=w):
                return [Control(name, kind, password, value,
                                press=lambda name=name, w=w: effects["pressed"].append((w["title"], name)),
                                type=lambda text, name=name, w=w: effects["typed"].append((w["title"], name, text)))
                        for name, kind, password, value in w.get("controls", [])]
            out.append(Window(w["title"], 5000 + i, 10 + i, controls))
        return out
    box.tools["read_window"] = lambda t: read_window(t, windows)
    box.tools["click"] = lambda t: click(t, windows)
    box.tools["type"] = lambda t: type_text(t, windows)
    box.tools["close_window"] = lambda t: close_window(t, windows, lambda h: effects["closed"].append(h))
    box.tools["run"] = lambda t: run(t, files.root, jobs)

    catalogue = {k: list(v) for k, v in setup.get("catalogue", {}).items()}

    def winget(*args, timeout=120):
        package = args[2]
        hit = next((v for k, v in catalogue.items() if k.lower() == package.lower()), None)
        if args[0] == "show":
            return (0, f"Found {hit[0]} [{package}]\nPublisher: {hit[1]}\n") if hit else (1, "No package found")
        return (0, f"{hit[0]} {package} 1.0 winget") if hit and hit[2] else (1, "No installed package found")

    def installer(package):
        for k, v in catalogue.items():
            if k.lower() == package.lower():
                v[2] = True
        effects["installed"].append(package)
        return 0
    box.tools["install"] = lambda t: install(t, winget, installer)

    variables = dict(setup.get("env", {}))

    class _Env:
        def get(self, name):
            return variables.get(name)

        def set(self, name, value):
            variables[name] = value
            effects["env"].append((name, value))
    box.tools["env"] = lambda t: env(t, _Env())
    services = {k.lower(): list(v) for k, v in setup.get("services", {}).items()}

    def look(name):
        s = services.get(name.lower())
        if not s:
            raise ToolError(f"there is no service called {name}")
        return {"name": s[0], "display_name": s[1], "status": s[2], "start_type": s[3] if len(s) > 3 else "manual"}

    def admin(program, args):
        services[args[1].lower()][2] = "running" if args[0] == "start" else "stopped"
        effects["services"].append(" ".join(args))
        return 0
    box.tools["service"] = lambda t: service(t, look, admin)

    projects = Projects(files.root / "projects", jobs, python="python")
    for name, kind in setup.get("projects", {}).items():
        p = projects.root / name
        p.mkdir(parents=True)
        for file, body in KINDS[kind].items():
            (p / file).write_text(fill(body, name), encoding="utf-8")
        for file, body in setup.get("project_files", {}).get(name, {}).items():      # a project with a slip in it
            (p / file).write_text(body, encoding="utf-8")
        (p / "ultron.json").write_text(json.dumps({"kind": kind}), encoding="utf-8")
        (p / ".venv" / "Scripts").mkdir(parents=True)
        (p / ".venv" / "Scripts" / "python.exe").write_text("")
    for tool, fn in {"new_project": projects.new, "setup_project": projects.setup, "run_project": projects.run,
                     "test_project": projects.test, "install_package": projects.install_package, "fix_project": projects.fix, "code": projects.code,
                     "git": projects.git, "server": projects.server}.items():
        box.tools[tool] = fn
    box.tools["code"] = lambda t: Action(projects.code(t).summary, lambda: f"opened {projects.folder(t).name} in VS Code")
    web = Browser(files.root / "research", public=lambda host: True, opener=_web(setup))     # a stand-in web: nothing goes online
    box.tools["browse"], box.tools["search"] = web.browse, web.search
    return box, effects


class _Page:
    def __init__(self, body: str, kind: str, where: str):
        import email.message
        self.body, self.where, self.headers = body.encode("utf-8"), where, email.message.Message()
        self.headers["Content-Type"] = kind + "; charset=utf-8"

    def read(self, n=-1):
        return self.body[:n] if n > 0 else self.body

    def geturl(self):
        return self.where

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _web(setup: dict):
    """The pages {address: [title, text]} and Wikipedia searches {words: [titles]} of this setup."""
    import html
    import urllib.parse
    pages, hits = setup.get("pages", {}), {k.lower(): v for k, v in setup.get("hits", {}).items()}

    def opener(request, timeout):
        url = request.full_url
        if url.startswith("https://en.wikipedia.org/w/api.php?"):
            words = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)["srsearch"][0].lower()
            return _Page(json.dumps({"query": {"search": [{"title": t} for t in hits.get(words, [])]}}), "application/json", url)
        if url not in pages:
            raise OSError("no such page")
        title, text = pages[url]
        return _Page(f"<html><head><title>{html.escape(title)}</title></head><body><p>{html.escape(text)}</p></body></html>", "text/html", url)
    return opener
