"""Phase 13: controlling the computer. Each tool: what it does when allowed, that nothing happens when
refused, that it is logged, and that it refuses what it must."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from ultron.agents.toolbox import Toolbox, toolbox
from ultron.agents.tools.base import ToolError
from ultron.agents.tools.commands import LOOK_ONLY, refused, run
from ultron.agents.tools.computer import PROTECTED, computer, end_program, installed, open_app
from ultron.agents.tools.files import Files
from ultron.agents.tools.installs import install
from ultron.agents.tools.jobs import Jobs
from ultron.agents.tools.projects import Projects, diagnose
from ultron.agents.tools.settings import env, service
from ultron.agents.tools.todo import ToDo
from ultron.agents.tools.windows import Control, Window, click, close_window, read_window, type_text
from ultron.security.audit import AuditLog
from ultron.security.elevation import quote
from ultron.security.policy import Level


class Asker:
    def __init__(self, answer=False):
        self.answer, self.asked = answer, []

    def __call__(self, action):
        self.asked.append(action.summary)
        return self.answer


def door(tmp_path, tools, answer=False):
    ask = Asker(answer)
    return Toolbox(tools, AuditLog(tmp_path / "log.jsonl"), ask), ask


# ------------------------------------------------------------------ the toolbox
def test_every_phase13_tool_is_behind_the_door(tmp_path):
    box = toolbox(None, Files(tmp_path / "work"), ToDo(":memory:"), AuditLog(tmp_path / "log.jsonl"))
    for name in ["installed", "end_program", "read_window", "click", "type", "close_window", "run", "install", "env",
                 "service", "new_project", "setup_project", "run_project", "test_project", "install_package", "code",
                 "git", "server"]:
        assert name in box.tools
    assert box("run: ipconfig /release") == "error: you said no"           # nobody there: no
    assert box("run: format c:").startswith("error: I won't run that")


# ------------------------------------------------------------------ looking at the computer
def test_new_facts():
    for what in ["os", "uptime", "programs", "windows", "windows version", "cpu", "memory"]:
        act = computer(what)
        assert act.level is Level.NORMAL and act.do()
    assert computer("os").do().startswith("Windows")
    with pytest.raises(ToolError):
        computer("passwords")


def test_installed():
    menu = lambda: {"spotify": ("Spotify", "Spotify.App")}
    assert installed("git", which=lambda n: "C:/git.exe" if n == "git" else None, menu=menu).do() == "yes: C:/git.exe"
    assert "Spotify" in installed("Spotify", which=lambda n: None, menu=menu).do()
    assert installed("blender", which=lambda n: None, menu=menu).do().startswith("no")
    with pytest.raises(ToolError):
        installed("..\\x", which=lambda n: None, menu=menu)


MENU = {"snipping tool": ("Snipping Tool", "Microsoft.ScreenSketch!App"), "spotify": ("Spotify", "Spotify!App"),
        "microsoft edge": ("Microsoft Edge", "MSEdge"), "microsoft store": ("Microsoft Store", "Store!App")}


def test_any_start_menu_program_opens_without_arguments():
    started = []
    act = open_app("snipping tool", started.append, lambda: MENU)
    assert act.level is Level.NORMAL and act.summary == "Open Snipping Tool"
    assert act.do() == "opened" and started == ["shell:AppsFolder\\Microsoft.ScreenSketch!App"]
    assert open_app("snipping", started.append, lambda: MENU).summary == "Open Snipping Tool"   # whole words only
    with pytest.raises(ToolError, match="I can't open spot"):
        open_app("Spot", started.append, lambda: MENU)
    with pytest.raises(ToolError, match="which one"):
        open_app("microsoft", started.append, lambda: MENU)
    for bad in ["spotify --remote-debugging-port=9", "cmd /c del *", "photoshop"]:
        with pytest.raises(ToolError):
            open_app(bad, started.append, lambda: MENU)
    assert open_app("notepad", started.append, lambda: {}).summary == "Open notepad"          # the fixed list still wins


class Proc:
    def __init__(self, pid, name):
        self.pid, self.info, self.killed = pid, {"name": name}, False

    def kill(self):
        self.killed = True


def test_ending_a_program(tmp_path):
    procs = [Proc(10, "chrome.exe"), Proc(11, "chrome.exe")]
    tool = lambda text: end_program(text, find=lambda n: procs if n == "chrome" else [], ours=lambda: set())
    box, ask = door(tmp_path, {"end_program": tool})
    assert box("end_program: chrome") == "error: you said no" and not any(p.killed for p in procs)
    assert "anything unsaved in it is lost" in ask.asked[0]
    ask.answer = True
    assert box("end_program: chrome") == "ended 2 of 2" and all(p.killed for p in procs)
    for name in ["svchost", "explorer.exe", "lsass", "MsMpEng", "csrss", "winlogon"]:
        with pytest.raises(ToolError, match="Windows needs it"):
            end_program(name, find=lambda n: [Proc(1, n)], ours=lambda: set())
    me = [Proc(os.getpid(), "python.exe")]
    with pytest.raises(ToolError, match="not running"):
        end_program("python", find=lambda n: me, ours=lambda: {os.getpid()})
    assert "audiodg.exe" in PROTECTED


# ------------------------------------------------------------------ windows
class Desk:
    def __init__(self):
        self.pressed, self.typed, self.closed = [], [], []
        self.windows = [
            Window("Untitled - Notepad", 100, 1, lambda: [
                Control("Text editor", "Document", value="shopping list"),
                Control("Save", "Button", press=lambda: self.pressed.append("Save")),
                Control("Settings", "Button", press=lambda: self.pressed.append("Settings"))]),
            Window("Sign in", 200, 2, lambda: [
                Control("Email", "Edit", value="me@example.com", type=lambda t: self.typed.append(("Email", t))),
                Control("Password", "Edit", password=True, value="hunter2", type=lambda t: self.typed.append(("pw", t))),
                Control("Code", "Edit", password=True, value="", type=lambda t: self.typed.append(("code", t))),
                Control("Next", "Button", press=lambda: self.pressed.append("Next"))]),
            Window("ULTRON", os.getpid(), 3, lambda: [Control("Yes", "Button", press=lambda: self.pressed.append("YES"))]),
            Window("Notes - Notepad", 101, 4, lambda: []),
        ]

    def __call__(self):
        return self.windows


def test_reading_a_window_never_shows_a_password():
    desk = Desk()
    text = read_window("sign in", desk).do()
    assert "me@example.com" in text and "[a password box]" in text and "hunter2" not in text and "Next" in text
    assert "shopping list" in read_window("untitled", desk).do()
    with pytest.raises(ToolError, match="which window"):
        read_window("notepad", desk)


def test_pressing_asks_and_never_in_ultrons_own_window(tmp_path):
    desk = Desk()
    box, ask = door(tmp_path, {"click": lambda t: click(t, desk)})
    assert box("click: Untitled - Notepad | Save") == "error: you said no" and not desk.pressed
    ask.answer = True
    assert box("click: Untitled - Notepad | save") == "pressed" and desk.pressed == ["Save"]
    assert box("click: ULTRON | Yes").startswith("error: I don't press or type in my own window")
    assert "YES" not in desk.pressed
    assert box("click: Untitled - Notepad").startswith("error: say the window first")
    assert box("click: Untitled - Notepad | Print").startswith("error: there is no button")


def test_typing_never_goes_into_a_password_box(tmp_path):
    desk = Desk()
    box, ask = door(tmp_path, {"type": lambda t: type_text(t, desk)}, answer=True)
    assert box("type: sign in | email | me@test.org") == "typed" and desk.typed == [("Email", "me@test.org")]
    for call in ["type: sign in | password | hunter2", "type: sign in | code | 1234"]:
        assert box(call) == "error: I never type into password boxes"
    assert box("type: sign in | hello").startswith("error: which box")
    assert box("type: ULTRON | yes").startswith("error: I don't press")
    assert len(desk.typed) == 1 and len(ask.asked) == 1
    rows = AuditLog(tmp_path / "log.jsonl").read()
    assert not any("hunter2" in json.dumps(r) for r in rows)
    with pytest.raises(ToolError):                                          # a box whose name says it is secret
        type_text("x | PIN code | 1", lambda: [Window("x", 5, 0, lambda: [Control("PIN code", "Edit")])])


def test_closing_one_window(tmp_path):
    desk, posted = Desk(), []
    box, ask = door(tmp_path, {"close_window": lambda t: close_window(t, desk, posted.append)})
    assert box("close_window: notes - notepad") == "error: you said no" and not posted
    assert "can still ask to save" in ask.asked[0]
    ask.answer = True
    assert box("close_window: notes - notepad") == "asked it to close" and posted == [4]
    assert box("close_window: ultron").startswith("error: I don't press")


# ------------------------------------------------------------------ commands
class FakeJobs:
    def __init__(self, out="ok", code=0):
        self.calls, self.out, self.code, self.started, self.stopped = [], out, code, [], []

    def run(self, argv, cwd=None, timeout=120, env=None):
        self.calls.append((list(argv), cwd))
        out = self.out(argv) if callable(self.out) else self.out
        return (self.code(argv) if callable(self.code) else self.code), out

    def start(self, key, argv, cwd=None, log=None):
        self.started.append((key, argv))

    def stop(self, key):
        self.stopped.append(key)
        return True

    def running(self):
        return [k for k, _ in self.started]


def test_look_only_commands_run_unasked(tmp_path):
    jobs = FakeJobs("Windows IP Configuration")
    box, ask = door(tmp_path, {"run": lambda t: run(t, tmp_path, jobs)})
    assert box("run: ipconfig") == "Windows IP Configuration" and not ask.asked
    assert box("run:   IPCONFIG   /ALL ") and jobs.calls[-1][0] == ["ipconfig", "/all"] and not ask.asked
    assert "git status" in LOOK_ONLY and "ipconfig /release" not in LOOK_ONLY


def test_any_other_command_is_shown_exactly_and_asks(tmp_path):
    jobs = FakeJobs("hi")
    box, ask = door(tmp_path, {"run": lambda t: run(t, tmp_path, jobs)})
    assert box("run: Write-Output hi; ipconfig /release") == "error: you said no" and not jobs.calls
    assert ask.asked[0].endswith("exactly as written: Write-Output hi; ipconfig /release")
    ask.answer = True
    assert box("run: Write-Output hi") == "hi"
    assert jobs.calls[0][0] == ["powershell", "-NoProfile", "-NonInteractive", "-Command", "Write-Output hi"]
    rows = AuditLog(tmp_path / "log.jsonl").read()
    assert [r["event"] for r in rows] == ["refused", "started", "done"] and rows[1]["level"] == "privileged"


@pytest.mark.parametrize("command", [
    "Remove-Item C:\\ULTRON_DATA\\audit\\actions.jsonl", "notepad C:/ULTRON_DATA/audit/actions.jsonl",
    "wevtutil cl System", "Clear-EventLog -LogName Application", "Remove-Item (Get-PSReadLineOption).HistorySavePath",
    "Set-MpPreference -DisableRealtimeMonitoring $true", "netsh advfirewall set allprofiles state off",
    "Set-NetFirewallProfile -Enabled False", "sc stop WinDefend", "Stop-Service -Name mpssvc",
    "reg add HKLM\\SOFTWARE\\Microsoft\\Windows\\CurrentVersion\\Policies\\System /v EnableLUA /d 0",
    "Start-Process cmd -Verb RunAs", "runas /user:Administrator cmd", "schtasks /create /tn x /tr cmd /rl highest",
    "net user hacker pass /add", "net localgroup administrators me /add", "New-Service -Name x -BinaryPathName c:\\x.exe",
    "powershell -WindowStyle Hidden -Command x", "powershell -EncodedCommand ZQBjAGgAbwA=", "format c:", "diskpart",
    "bcdedit /set safeboot", "vssadmin delete shadows /all", "Remove-Item -Recurse -Force C:\\", "rd /s /q c:\\"])
def test_some_commands_are_refused_even_with_a_yes(tmp_path, command):
    jobs = FakeJobs()
    box, ask = door(tmp_path, {"run": lambda t: run(t, tmp_path, jobs)}, answer=True)
    assert box(f"run: {command}").startswith("error: I won't run that") and not jobs.calls and not ask.asked


@pytest.mark.parametrize("command", ["Get-ChildItem", "pip list", "git diff", "Get-Service Spooler", "dir C:\\Users",
                                     "Remove-Item .\\old.txt", "python -m http.server"])
def test_ordinary_commands_are_not_refused(command):
    assert refused(command) is None


def test_jobs_have_time_limits_and_stop(tmp_path):
    jobs = Jobs()
    code, out = jobs.run([sys.executable, "-c", "print('hello')"])
    assert code == 0 and out.strip() == "hello"
    with pytest.raises(ToolError, match="longer than 1 seconds"):
        jobs.run([sys.executable, "-c", "import time; time.sleep(30)"], timeout=1)
    jobs.start("server:x", [sys.executable, "-c", "import time; time.sleep(30)"], log=tmp_path / "s.log")
    assert jobs.running() == ["server:x"] and jobs.stop_all() == 1 and jobs.running() == []
    with pytest.raises(ToolError, match="not on this computer"):
        jobs.run(["no-such-program-ultron"])


# ------------------------------------------------------------------ installs
def winget_fake(installed_now):
    def winget(*args, timeout=120):
        if args[0] == "show":
            return (0, "Found Git [Git.Git]\nVersion: 2.5\nPublisher: The Git Development Community\n") \
                if args[2] == "Git.Git" else (1, "No package found matching input criteria.")
        if args[0] == "list":
            return (0, "Git Git.Git 2.5 winget") if installed_now() else (1, "No installed package found")
    return winget


def test_installing_shows_name_and_publisher_and_asks(tmp_path):
    state, ran = {"in": False}, []

    def run_installer(package):
        ran.append(package)
        state["in"] = True
        return 0
    tool = lambda t: install(t, winget_fake(lambda: state["in"]), run_installer)
    box, ask = door(tmp_path, {"install": tool})
    assert box("install: Git.Git") == "error: you said no" and not ran
    assert "Install Git (Git.Git) by The Git Development Community" in ask.asked[0]
    ask.answer = True
    assert box("install: Git.Git") == "Git is installed" and ran == ["Git.Git"]
    assert box("install: Git.Git") == "Git.Git is already installed" and len(ask.asked) == 2
    assert box("install: Nope.Nothing").startswith("error: winget has no package")
    assert box("install: git") == "Git.Git is already installed"                # everyday names work too
    for bad in ["git; del *", "Git.Git --override /SILENT", "", "../x", "photoshopx"]:
        assert box(f"install: {bad}").startswith("error: I don't know the winget id")
    assert install("Git.Git", winget_fake(lambda: False), run_installer).level is Level.HIGH_IMPACT


# ------------------------------------------------------------------ settings
class Env:
    def __init__(self):
        self.vars = {"JAVA_HOME": "C:\\Java\\17"}

    def get(self, name):
        return self.vars.get(name)

    def set(self, name, value):
        self.vars[name] = value


def test_user_variables(tmp_path):
    store = Env()
    box, ask = door(tmp_path, {"env": lambda t: env(t, store)})
    assert box("env: JAVA_HOME") == "JAVA_HOME = C:\\Java\\17" and not ask.asked
    assert box("env: JAVA_HOME = C:\\Java\\21") == "error: you said no" and store.vars["JAVA_HOME"] == "C:\\Java\\17"
    assert "it is now C:\\Java\\17" in ask.asked[0]
    ask.answer = True
    assert box("env: JAVA_HOME = C:\\Java\\21").startswith("JAVA_HOME = C:\\Java\\21")
    for bad in ["env: PATH = C:\\x", "env: Path = C:\\x", "env: TEMP = C:\\x"]:
        assert "I don't change" in box(bad)
    assert box("env: 1BAD = x").startswith("error: which variable") and box("env: A B = x").startswith("error")


def test_services(tmp_path):
    admin_calls, state = [], {"Spooler": "stopped", "WinDefend": "running"}
    look = lambda n: {"name": n, "display_name": n.title(), "status": state[n], "start_type": "manual"} \
        if n in state else (_ for _ in ()).throw(ToolError(f"there is no service called {n}"))

    def admin(program, args):
        admin_calls.append((program, args))
        state[args[1]] = "running" if args[0] == "start" else "stopped"
        return 0
    box, ask = door(tmp_path, {"service": lambda t: service(t, look, admin)})
    assert box("service: Spooler") == "Spooler (Spooler): stopped, starts manual" and not ask.asked
    assert box("service: start Spooler") == "error: you said no" and not admin_calls
    assert "Windows will ask for administrator rights itself" in ask.asked[0]
    ask.answer = True
    assert box("service: start Spooler") == "Spooler (Spooler) is running" and admin_calls == [("net.exe", ["start", "Spooler"])]
    assert "I won't stop" in box("service: stop WinDefend") and len(admin_calls) == 1
    assert box("service: delete Spooler").startswith("error: say a service")
    assert box("service: start Spooler; whoami").startswith("error")

    def no_at_uac(program, args):
        raise ToolError("you said no at the Windows prompt")
    box2, _ = door(tmp_path, {"service": lambda t: service(t, look, no_at_uac)}, answer=True)
    assert box2("service: stop Spooler") == "error: you said no at the Windows prompt"


def test_arguments_are_quoted_the_windows_way():
    assert quote("start") == "start" and quote("a b") == '"a b"' and quote('say "hi"') == '"say \\"hi\\""'
    assert quote("C:\\dir with space\\") == '"C:\\dir with space\\\\"' and quote("") == '""'


# ------------------------------------------------------------------ projects
@pytest.fixture
def projects(tmp_path):
    def out(argv):
        if argv[1:3] == ["-m", "venv"]:
            venv = tmp_path / "projects" / "hello" / ".venv" / "Scripts"
            venv.mkdir(parents=True, exist_ok=True)
            (venv / "python.exe").write_text("")
        return "Ran 1 test\n\nOK"
    return Projects(tmp_path / "projects", FakeJobs(out), python="py")


def test_making_a_project(tmp_path, projects):
    box, ask = door(tmp_path, {"new_project": projects.new, "test_project": projects.test,
                               "run_project": projects.run, "server": projects.server})
    assert box("new_project: python hello").startswith("made python project hello") and not ask.asked
    folder = tmp_path / "projects" / "hello"
    assert {"main.py", "test_main.py", "requirements.txt", "ultron.json"} <= {p.name for p in folder.iterdir()}
    assert projects.jobs.calls[0][0] == ["py", "-m", "venv", ".venv"]
    assert box("new_project: python hello").startswith("error: there is already")
    for bad in ["python ../evil", "python a/b", "python", "rust hello", "python C:\\x"]:
        assert box(f"new_project: {bad}").startswith("error")
    assert box("test_project: hello") == "error: you said no"                # its code runs outside the sandbox
    assert "outside the sandbox" in ask.asked[0]
    ask.answer = True
    assert box("test_project: hello") == "all 1 tests passed"
    assert box("server: start hello").startswith("error: hello has no server")


def test_project_commands_cannot_be_changed_by_its_files(tmp_path, projects):
    projects.new("python hello").do()
    folder = tmp_path / "projects" / "hello"
    (folder / "ultron.json").write_text(json.dumps({"kind": "python", "test": ["cmd", "/c", "del", "*"]}))
    projects.test("hello").do()
    assert projects.jobs.calls[-1][0][1:] == ["-m", "unittest", "-v"]
    (folder / "requirements.txt").write_text("requests\n--index-url http://evil.example\n")
    with pytest.raises(ToolError, match="won't install"):
        projects.setup("hello")


def test_installing_a_package_asks_and_records_it(tmp_path, projects):
    projects.new("python hello").do()
    box, ask = door(tmp_path, {"install_package": projects.install_package})
    assert box("install_package: hello | requests") == "error: you said no"
    assert "Download and install the package requests from PyPI" in ask.asked[0]
    ask.answer = True
    assert box("install_package: hello | requests").startswith("installed requests")
    assert (tmp_path / "projects" / "hello" / "requirements.txt").read_text().split() == ["requests"]
    assert box("install_package: hello | requests; rm").startswith("error: which package")


def test_git_commit_asks_and_push_is_high_impact(tmp_path, projects):
    projects.new("python hello").do()
    projects.jobs.out = lambda argv: "https://example.com/me/hello.git" if "get-url" in argv else ""
    assert projects.git("hello status").level is Level.NORMAL
    assert projects.git("hello commit first version").level is Level.PRIVILEGED
    push = projects.git("hello push")
    assert push.level is Level.HIGH_IMPACT and "https://example.com/me/hello.git" in push.summary
    projects.git("hello commit first version").do()
    assert projects.jobs.calls[-1][0] == ["git", "commit", "-q", "-m", "first version"]
    with pytest.raises(ToolError):
        projects.git("hello reset --hard")


def test_web_server(tmp_path, projects):
    projects.new("web site").do()
    act = projects.server("start site")
    assert act.level is Level.PRIVILEGED and "this computer only" in act.summary
    act.do()
    key, argv = projects.jobs.started[0]
    assert key == "server:site" and argv[1:4] == ["-m", "http.server", argv[3]] and argv[-2:] == ["--bind", "127.0.0.1"]
    assert projects.server("stop site").do() == "stopped"


# ------------------------------------------------------------------ reading errors
def real_output(tmp_path, files: dict, argv) -> str:
    for name, body in files.items():
        (tmp_path / name).write_text(textwrap.dedent(body), encoding="utf-8")
    r = subprocess.run([sys.executable, *argv], cwd=tmp_path, capture_output=True, text=True)
    return r.stdout + r.stderr


TEST = """
    import unittest
    from main import add

    class T(unittest.TestCase):
        def test_add(self):
            self.assertEqual(add(2, 3), 5)
"""


def test_reading_a_syntax_error(tmp_path):
    out = real_output(tmp_path, {"main.py": "def add(a, b)\n    return a + b\n", "test_main.py": TEST}, ["-m", "unittest"])
    p = diagnose(out, tmp_path)
    assert (p.file, p.line) == ("main.py", 1) and p.message.startswith("SyntaxError")


def test_reading_a_failing_test(tmp_path):
    out = real_output(tmp_path, {"main.py": "def add(a, b):\n    return a - b\n", "test_main.py": TEST}, ["-m", "unittest"])
    p = diagnose(out, tmp_path)
    assert (p.file, p.line) == ("test_main.py", 7) and p.message == "AssertionError: -1 != 5" and not p.package


def test_reading_a_missing_package(tmp_path):
    out = real_output(tmp_path, {"main.py": "import yaml_not_here_ultron\n\ndef add(a, b):\n    return a + b\n",
                                 "test_main.py": TEST}, ["-m", "unittest"])
    p = diagnose(out, tmp_path)
    assert (p.file, p.line) == ("main.py", 1) and p.package == "yaml_not_here_ultron"
    assert diagnose("Traceback (most recent call last):\n  File \"x.py\", line 1\nModuleNotFoundError: No module named 'yaml'",
                    tmp_path) is None                                       # not the project's file
    p = diagnose(f'Traceback (most recent call last):\n  File "{tmp_path / "main.py"}", line 1, in <module>\n'
                 "ModuleNotFoundError: No module named 'yaml'", tmp_path)
    assert p.package == "PyYAML"


def test_the_deepest_place_in_the_project_wins(tmp_path):
    out = real_output(tmp_path, {"main.py": "def add(a, b):\n    total = a + b\n    return totl\n", "test_main.py": TEST},
                      ["-m", "unittest"])
    p = diagnose(out, tmp_path)
    assert (p.file, p.line) == ("main.py", 3) and "NameError" in p.message
    assert diagnose("all good", tmp_path) is None


def test_new_kinds_of_project(tmp_path):
    from ultron.agents.tools.templates import KINDS

    projects = Projects(tmp_path / "projects", FakeJobs(""), python="py")
    for words, kind in [("api my-api", "api"), ("desktop app my-desktop", "desktop"), ("online shop my-shop", "shop"),
                        ("website my-web", "web")]:
        assert projects.new(words).do() == f"made {kind} project my-{kind}"
        venv = tmp_path / "projects" / f"my-{kind}" / ".venv" / "Scripts"
        venv.mkdir(parents=True)
        (venv / "python.exe").write_text("")
        assert set(KINDS[kind]) <= {p.name for p in (tmp_path / "projects" / f"my-{kind}").iterdir()}
    assert "{name}" not in (tmp_path / "projects" / "my-shop" / "app.py").read_text(encoding="utf-8")
    act = projects.server("start my-api")
    assert act.level is Level.PRIVILEGED
    act.do()
    key, argv = projects.jobs.started[-1]
    assert key == "server:my-api" and argv[1:3] == ["app.py", argv[2]] and argv[0].endswith("python.exe")
    with pytest.raises(ToolError, match="runs as a server"):
        projects.run("my-shop")
    window = projects.run("my-desktop")
    assert window.level is Level.PRIVILEGED and window.do() == "opened my-desktop's window"
    assert projects.jobs.started[-1][0] == "app:my-desktop"
    with pytest.raises(ToolError, match="no server"):
        projects.server("start my-desktop")


def real_project(tmp_path, files: dict):
    """A python project whose files are given, tested for real with this Python."""
    from ultron.agents.tools.jobs import Jobs

    class Here(Projects):
        def venv_python(self, folder):
            return Path(sys.executable)
    folder = tmp_path / "projects" / "hello"
    folder.mkdir(parents=True)
    for name, body in files.items():
        (folder / name).write_text(textwrap.dedent(body), encoding="utf-8")
    (folder / "ultron.json").write_text(json.dumps({"kind": "python"}))
    return Here(tmp_path / "projects", Jobs()), folder


@pytest.mark.parametrize("main, change", [
    ("def add(a, b):\n    total = a + b\n    return totl\n", "`return totl` becomes `return total`"),
    ("def add(a, b)\n    return a + b\n", "`def add(a, b)` becomes `def add(a, b):`"),
    ("def add(a, b):\n    x = [a]\n    x.appnd(b)\n    return sum(x)\n", "`x.appnd(b)` becomes `x.append(b)`"),
    ("def add(a, b):\n    if a:\n        return a + b\n\treturn b\n", "tabs at the start of lines become 4 spaces"),
    ("from collections import Countr\n\ndef add(a, b):\n    return a + b\n", "`from collections import Countr` becomes"),
])
def test_fixing_what_python_names(tmp_path, main, change):
    projects, folder = real_project(tmp_path, {"main.py": main, "test_main.py": TEST})
    first = projects.test("hello").do()
    assert first.startswith("failed") and first.endswith("I can fix this one: fix_project: hello"), first
    act = projects.fix("hello")
    assert act.level is Level.PRIVILEGED and change in act.summary, act.summary
    assert act.do().startswith("fixed")
    assert projects.test("hello").do() == "all 1 tests passed"
    with pytest.raises(ToolError, match="no error"):
        projects.fix("hello")


def test_fixing_asks_first(tmp_path):
    projects, folder = real_project(tmp_path, {"main.py": "def add(a, b)\n    return a + b\n", "test_main.py": TEST})
    projects.test("hello").do()
    box, ask = door(tmp_path, {"fix_project": projects.fix})
    assert box("fix_project: hello") == "error: you said no" and "Change hello's code" in ask.asked[0]
    assert (folder / "main.py").read_text(encoding="utf-8").startswith("def add(a, b)\n")


@pytest.mark.parametrize("main", [
    "def add(a, b):\n    return a - b\n",                                 # wrong result
    "def add(a, b):\n    return qqzzqq\n",                                 # no suggestion
    "def add(a, b):\n    x = a\n        return x + b\n",                    # unexpected indent
    "import ultron_no_such_package\n\ndef add(a, b):\n    return a + b\n",   # a missing package
])
def test_fixing_refuses_the_rest(tmp_path, main):
    projects, folder = real_project(tmp_path, {"main.py": main, "test_main.py": TEST})
    before = (folder / "main.py").read_bytes()
    assert "fix_project" not in projects.test("hello").do()
    with pytest.raises(ToolError):
        projects.fix("hello")
    assert (folder / "main.py").read_bytes() == before


def test_a_fix_is_not_made_on_a_changed_file(tmp_path):
    projects, folder = real_project(tmp_path, {"main.py": "def add(a, b)\n    return a + b\n", "test_main.py": TEST})
    projects.test("hello").do()
    act = projects.fix("hello")
    (folder / "main.py").write_text("def add(a, b):\n    return a + b\n# edited\n", encoding="utf-8")
    with pytest.raises(ToolError, match="changed since"):
        act.do()


def test_a_misspelt_module_is_not_a_package_to_download(tmp_path):
    root = tmp_path
    (root / "todo.py").write_text("X = 1\n")
    for module, package in [("http.sever", ""), ("tood", ""), ("numpy", "numpy"), ("yaml", "PyYAML")]:
        (root / "main.py").write_text(f"import {module}\n")
        p = diagnose(f'Traceback (most recent call last):\n  File "{root / "main.py"}", line 1, in <module>\n'
                     f"ModuleNotFoundError: No module named '{module}'", root)
        assert p.package == package, module
    assert p.fixable is False
    (root / "main.py").write_text("import http.sever\n")
    p = diagnose(f'Traceback (most recent call last):\n  File "{root / "main.py"}", line 1, in <module>\n'
                 "ModuleNotFoundError: No module named 'http.sever'", root)
    assert p.fixable and p.package == ""


def test_run_and_test_print_in_utf8(tmp_path):
    projects, folder = real_project(tmp_path, {"main.py": "print('\\u2713 done')\n"})
    (folder / ".venv").mkdir()
    assert projects.run("hello").do() == "\u2713 done"


# ------------------------------------------------------------------ practice and the frozen test
def test_computer_practice_and_test():
    """Right answers score full marks; test wordings never appear in practice; the frozen file is what the generator makes."""
    from pathlib import Path

    from scripts.evaluate_agent import score
    from ultron.training.instruction_tuning import computer_tasks as C
    from ultron.training.instruction_tuning import tasks as T
    test = C.test_examples()
    assert len(test) >= 100 and len({e.task for e in test}) >= 14
    for ex in test:
        assert score(ex.expect, ex.calls, ex.answer)["success"], (ex.messages, ex.calls, ex.answer, ex.expect)
    seen = {T.wording_key(m["content"]) for ex in C.train_examples(seed=3, scale=0.02) for m in ex.messages if m["role"] == "user"}
    asked = {T.wording_key(ex.messages[-1]["content"]) for ex in test}
    assert not seen & asked
    frozen = Path(__file__).resolve().parents[1] / "config" / "eval" / "computer_test_v1.json"
    if frozen.exists():
        rows = json.loads(frozen.read_text(encoding="utf-8"))
        assert [r["messages"] for r in rows] == [e.messages for e in test]


def test_practice_results_are_what_the_tools_say(tmp_path):
    from ultron.training.instruction_tuning import computer_tasks as C
    from ultron.training.instruction_tuning.computer_world import world
    for i, ex in enumerate(C.train_examples(seed=5, scale=0.01)):
        box, _ = world(ex.expect["setup"], tmp_path / str(i))
        assert [box(c) for c in ex.calls] == ex.results, (ex.messages, ex.calls)


def test_computer_practice_keeps_the_agent_test_unseen():
    """No computer-practice wording uses a phrase from agent test v1's held-out wordings."""
    from ultron.training.instruction_tuning import agent_tasks as A
    from ultron.training.instruction_tuning import computer_tasks as C
    from ultron.training.instruction_tuning import tasks as T
    for w in C.WORDINGS:
        for t in w["train"]:
            assert T.wording_key(t) not in T.BLOCKED, t
            assert w is C.START or not any(p in t.lower() for p in A.HELD_OUT_PHRASES), t


def _trigrams(t: str) -> set[tuple[str, ...]]:
    from ultron.training.instruction_tuning import tasks as T
    w = T.wording_key(t).split()
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def test_v8_wordings_share_no_three_words_with_the_test():
    """Chat v8's extra practice wordings never share three words in a row with a test wording of the same
    command (placeholders like {p} count as words), so the computer test still asks in unseen words."""
    from ultron.training.instruction_tuning import computer_tasks as C
    for name, more in C.EXTRA.items():
        w = C.FACTS[name[5:]][0] if name.startswith("FACT:") else getattr(C, name)
        held = set().union(*(_trigrams(t) for t in w["test"]))
        for t in more.split("|"):
            assert t in w["train"], t
            assert not _trigrams(t) & held, (name, t, _trigrams(t) & held)


def test_windows_can_be_listed_while_the_chat_model_is_loaded():
    """PyTorch used to make Windows' library for this fail to load, so reading or pressing in a window never worked in the app."""
    code = "import torch, ultron.agents.tools.windows as w; print(type(w.desktop_windows()).__name__)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=Path(__file__).parents[1])
    assert done.stdout.strip().endswith("list"), done.stderr[-500:]


def test_project_practice_and_test(tmp_path):
    """Gap 6: right answers score full marks, test wordings and names are never practised, practice results are what
    the real tools say, and the frozen file is what the generator makes."""
    from pathlib import Path

    from scripts.evaluate_agent import score
    from ultron.training.instruction_tuning import project_tasks as P
    from ultron.training.instruction_tuning import tasks as T
    from ultron.training.instruction_tuning.computer_world import world
    test = P.test_examples()
    assert len(test) == 50 and len({e.task for e in test}) == 5
    for ex in test:
        assert score(ex.expect, ex.calls, ex.answer)["success"], (ex.messages, ex.calls, ex.answer, ex.expect)
    practice = list(P.train_examples(seed=3, scale=0.02))
    seen = {T.wording_key(m["content"]) for ex in practice for m in ex.messages if m["role"] == "user"}
    assert not seen & {T.wording_key(ex.messages[-1]["content"]) for ex in test}
    for i, ex in enumerate(practice):
        box, _ = world(ex.expect["setup"], tmp_path / str(i))
        assert [box(c) for c in ex.calls] == ex.results, (ex.messages, ex.calls)
    for ex in practice + test:
        if ex.task == "fix a project" and len(ex.calls) == 3:
            assert ex.results[1].startswith("fixed") and ex.results[2].startswith("all"), ex.results
    frozen = Path(__file__).resolve().parents[1] / "config" / "eval" / "project_test_v1.json"
    rows = json.loads(frozen.read_text(encoding="utf-8"))
    assert [r["messages"] for r in rows] == [e.messages for e in test]
