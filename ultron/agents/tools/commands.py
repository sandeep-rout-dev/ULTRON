"""Running commands.

A short list of commands that only look at things runs as is. The list is matched whole:
"ipconfig" is on it, "ipconfig /release" is not. Anything else is shown to the user word
for word, exactly as it will run, and runs only after a yes.

Some commands are refused even with a yes, because they would hide what ULTRON does or
weaken the computer's protection. The user can still run those themselves.
"""
from __future__ import annotations

import re
from pathlib import Path

from ...paths import WORKSPACE
from ...security.policy import Action, Level
from .base import ToolError
from .jobs import JOBS

# what the user says (spaces squeezed, any case) -> what runs
LOOK_ONLY = {
    "ipconfig": ["ipconfig"],
    "ipconfig /all": ["ipconfig", "/all"],
    "hostname": ["hostname"],
    "whoami": ["whoami"],
    "systeminfo": ["systeminfo"],
    "tasklist": ["tasklist"],
    "ver": ["cmd", "/c", "ver"],
    "dir": ["cmd", "/c", "dir"],
    "python --version": ["python", "--version"],
    "git --version": ["git", "--version"],
    "git status": ["git", "status", "--short", "--branch"],
    "git log": ["git", "log", "--oneline", "-10"],
    "winget --version": ["winget", "--version"],
    "winget list": ["winget", "list", "--disable-interactivity"],
    "code --version": ["code", "--version"],
    "nvidia-smi": ["nvidia-smi"],
    "netstat -an": ["netstat", "-an"],
    "ping localhost": ["ping", "-n", "2", "localhost"],
}

# refused even with a yes
NEVER = [
    (re.compile(r"ultron_data[\\/]+audit|actions\.jsonl", re.I), "it would touch my activity log"),
    (re.compile(r"wevtutil\s+(cl|clear-log)|clear-eventlog|remove-eventlog|clear-history|"
                r"psreadline.*(history|savepath)", re.I), "it would clear a log or history"),
    (re.compile(r"set-mppreference|add-mppreference|disable(realtime|ioav|behavior)|"
                r"netsh\s+(adv)?firewall.*(off|disable)|set-netfirewallprofile.*false|"
                r"stop-service.*(windefend|mpssvc|wscsvc|eventlog)|sc(\.exe)?\s+(stop|config|delete)\s+"
                r"(windefend|mpssvc|wscsvc|eventlog)", re.I), "it would weaken the computer's protection"),
    (re.compile(r"enablelua|consentpromptbehavior|promptonsecuredesktop|-verb\s+runas|\brunas\b|"
                r"\bschtasks\b|register-scheduledtask|new-service|sc(\.exe)?\s+create|psexec|"
                r"\bnet\s+(user|localgroup)\b|add-localgroupmember", re.I),
     "administrator rights only come through Windows' own prompt"),
    (re.compile(r"-windowstyle\s+hidden|-w\s+hidden|-encodedcommand|-enc\s|frombase64string", re.I),
     "I don't run hidden or disguised commands"),
    (re.compile(r"format(-volume)?\s+[a-z]:|\bdiskpart\b|\bbcdedit\b|cipher\s+/w|vssadmin.*delete|"
                r"remove-item.*-recurse.*[a-z]:[\\/]*(\s|$)|\brd\s+/s\s+/q\s+[a-z]:[\\/]*(\s|$)", re.I),
     "it could destroy the disk or files across it"),
]
LONGEST = 500
TIME_LIMIT = 120


def _squeeze(text: str) -> str:
    return " ".join(text.split()).lower()


def refused(text: str) -> str | None:
    """Why this command is never run, or None."""
    for pattern, why in NEVER:
        if pattern.search(text):
            return why
    return None


def _tail(out: str) -> str:
    out = out.strip()
    return out if len(out) <= 1500 else "…" + out[-1500:]


def run(text: str, folder: str | Path = WORKSPACE, jobs=JOBS) -> Action:
    """'git status' runs; 'Get-ChildItem C:\\Users -Recurse' asks first, showing exactly that."""
    command = text.strip()
    if not command:
        raise ToolError("which command?")
    if len(command) > LONGEST:
        raise ToolError("that command is too long for me to show you properly")
    why = refused(command)
    if why:
        raise ToolError(f"I won't run that: {why}")
    Path(folder).mkdir(parents=True, exist_ok=True)
    known = LOOK_ONLY.get(_squeeze(command))
    if known:
        def look():
            code, out = jobs.run(known, cwd=folder, timeout=TIME_LIMIT)
            return _tail(out) or f"done (exit code {code})"
        return Action(f"Run: {command}", look)

    def do():
        code, out = jobs.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", command],
                             cwd=folder, timeout=TIME_LIMIT)
        return (f"exit code {code}: " if code else "") + (_tail(out) or "done, nothing printed")
    return Action(f"Run this in PowerShell, in {folder}, exactly as written: {command}", do, Level.PRIVILEGED)


