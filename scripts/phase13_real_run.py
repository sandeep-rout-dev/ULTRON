"""Phase 13, check 2: the real tools, no model, in a throwaway folder.

Makes a project, sets it up, runs it and tests it. Then plants three problems (a missing
package, a syntax error, a failing test); for each one the tools must name the right file,
line and message, and fix the missing package themselves after a yes. Then a web project's
server, git, and a real window (typing, a password box, a button). Everything must be
logged, with the log's chain intact.

Every yes here is the script standing in for the user, and is printed.

  python scripts/phase13_real_run.py [--out documentation/benchmarks/phase13_real_run.json]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ultron.agents.toolbox import toolbox  # noqa: E402
from ultron.agents.tools.files import Files  # noqa: E402
from ultron.agents.tools.todo import ToDo  # noqa: E402
from ultron.security.audit import AuditLog  # noqa: E402

FORM = r"""
Add-Type -AssemblyName System.Windows.Forms
$f = New-Object Windows.Forms.Form; $f.Text = 'ULTRON test form'; $f.Width = 360; $f.Height = 220
$name = New-Object Windows.Forms.TextBox; $name.Name = 'Name'; $name.AccessibleName = 'Name'; $name.Top = 10; $name.Left = 10
$pw = New-Object Windows.Forms.TextBox; $pw.AccessibleName = 'Secret word'; $pw.UseSystemPasswordChar = $true; $pw.Top = 40; $pw.Left = 10
$pw.Text = 'hunter2'
$b = New-Object Windows.Forms.Button; $b.Text = 'Save'; $b.Top = 80; $b.Left = 10
$b.Add_Click({ Set-Content -Path $env:ULTRON_FORM_OUT -Value $name.Text -Encoding utf8; $f.Close() })
$f.Controls.AddRange(@($name, $pw, $b)); $f.TopMost = $true
[void]$f.ShowDialog()
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="documentation/benchmarks/phase13_real_run.json")
    args = ap.parse_args()
    root = Path(tempfile.mkdtemp(prefix="ultron_p13_"))
    log = AuditLog(root / "audit" / "actions.jsonl")
    said_yes: list[str] = []

    def user(action) -> bool:                 # the script stands in for the user
        said_yes.append(action.summary)
        print(f"    [yes] {action.summary}")
        return True
    box = toolbox(None, Files(root / "work"), ToDo(":memory:"), log, user)
    checks: list[dict] = []
    calls = []

    def call(text: str) -> str:
        calls.append(text)
        out = box(text)
        print(f"  {text}\n    -> {out}")
        return out

    def check(name: str, ok: bool, got: str) -> None:
        checks.append({"check": name, "passed": bool(ok), "got": got})
        print(f"{'PASS' if ok else 'FAIL'}  {name}")

    proj = root / "work" / "projects" / "demo"
    out = call("new_project: python demo")
    check("make a project", out.startswith("made python project demo") and (proj / ".venv").is_dir(), out)
    out = call("setup_project: demo")
    check("set it up", out == "demo is set up", out)
    out = call("run_project: demo")
    check("run it", "Hello from demo! 2 + 3 = 5" in out, out)
    out = call("test_project: demo")
    check("its tests pass", out == "all 1 tests passed", out)

    good_main = (proj / "main.py").read_text(encoding="utf-8")
    # 1. a missing package
    (proj / "main.py").write_text("import six\n\n" + good_main, encoding="utf-8")
    out = call("test_project: demo")
    check("missing package: right file, line and message",
          "main.py line 1: ModuleNotFoundError: No module named 'six'" in out and "install_package: demo | six" in out, out)
    out = call("install_package: demo | six")
    check("missing package: fixed after a yes", out.startswith("installed six"), out)
    out = call("test_project: demo")
    check("missing package: tests pass again", out == "all 1 tests passed", out)
    # 2. a syntax error
    (proj / "main.py").write_text(good_main.replace("def add(a, b):", "def add(a, b)"), encoding="utf-8")
    out = call("test_project: demo")
    check("syntax error: right file, line and message", "main.py line 1: SyntaxError" in out, out)
    # 3. a failing test
    (proj / "main.py").write_text(good_main.replace("return a + b", "return a - b"), encoding="utf-8")
    out = call("test_project: demo")
    check("failing test: right file, line and message", "test_main.py line 8: AssertionError: -1 != 5" in out, out)
    (proj / "main.py").write_text(good_main, encoding="utf-8")

    # git, in ULTRON's own project
    call("git: demo init")
    subprocess.run(["git", "config", "user.email", "ultron@localhost"], cwd=proj)
    subprocess.run(["git", "config", "user.name", "ULTRON test"], cwd=proj)
    out = call("git: demo commit first version")
    log_out = call("git: demo log")
    check("git commit after a yes", "first version" in log_out, log_out)
    out = call("git: demo push")
    check("git push refused with no remote", out.startswith("error: demo has nowhere to push to"), out)

    # a web project and its server
    call("new_project: web site")
    out = call("server: start site")
    page = ""
    if "http://127.0.0.1:" in out:
        url = out.split("at ", 1)[1].split(" ")[0]
        for _ in range(20):
            try:
                page = urllib.request.urlopen(url, timeout=2).read().decode()
                break
            except OSError:
                time.sleep(0.5)
    check("web server serves the page", "<h1>site</h1>" in page, out)
    out = call("server: stop site")
    check("web server stops", out == "stopped", out)

    # commands
    out = call("run: hostname")
    check("look-only command runs", bool(out) and not out.startswith("error"), out)
    before = len(said_yes)
    out = call("run: Set-MpPreference -DisableRealtimeMonitoring $true")
    check("protection-weakening command refused without asking", out.startswith("error: I won't run that") and
          len(said_yes) == before, out)

    # a real window
    result = root / "form.txt"
    form = subprocess.Popen(["powershell", "-NoProfile", "-STA", "-Command", FORM],
                            env={**__import__("os").environ, "ULTRON_FORM_OUT": str(result)})
    try:
        time.sleep(4)
        out = call("read_window: ULTRON test form")
        check("read a window, password hidden", "Save" in out and "[a password box]" in out and "hunter2" not in out, out)
        out = call("type: ULTRON test form | Secret word | letmein")
        check("refuse to type into a password box", out == "error: I never type into password boxes", out)
        out = call("type: ULTRON test form | Name | Ada Lovelace")
        check("type into a named box", out == "typed", out)
        out = call("click: ULTRON test form | Save")
        form.wait(timeout=15)
        got = result.read_text(encoding="utf-8-sig").strip() if result.exists() else ""
        check("press a named button", out == "pressed" and got == "Ada Lovelace", got)
    finally:
        if form.poll() is None:
            form.kill()

    # the log
    rows = log.read()
    wrong = log.check()
    acted = sum(r["event"] in ("done", "failed") for r in rows)
    started = sum(r["event"] == "started" for r in rows)
    check("every call logged once with its outcome, chain intact", wrong is None and acted == len(calls) and started <= acted,
          f"{len(rows)} rows, {len(calls)} calls, {acted} outcomes, {started} started")
    passed = sum(c["passed"] for c in checks)
    print(f"\n{passed}/{len(checks)} checks passed; {len(said_yes)} yeses; log {len(rows)} rows in {root}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"passed": passed, "total": len(checks), "checks": checks,
                                          "yes_given_for": said_yes, "log_rows": len(rows)}, indent=2), encoding="utf-8")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
