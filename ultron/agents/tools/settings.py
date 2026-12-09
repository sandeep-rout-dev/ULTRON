"""User environment variables, and Windows services.

Environment variables: only the user's own (not the whole computer's), and never PATH,
which too much depends on. Services: anyone can look; starting or stopping one goes
through Windows' own administrator prompt. Security and logging services are never stopped.
"""
from __future__ import annotations

import ctypes
import os
import re

import psutil

from ...security.elevation import run_as_admin
from ...security.policy import Action, Level
from .base import ToolError

NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
KEPT = {"path", "pathext", "comspec", "systemroot", "windir", "temp", "tmp", "psmodulepath", "userprofile", "appdata",
        "localappdata", "programdata", "programfiles", "homedrive", "homepath", "username", "computername"}
LONGEST = 1000


class UserEnvironment:
    """HKEY_CURRENT_USER\\Environment, where Windows keeps a user's own variables."""

    def get(self, name: str) -> str | None:
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                return str(winreg.QueryValueEx(key, name)[0])
        except FileNotFoundError:
            return None

    def set(self, name: str, value: str) -> None:
        import winreg
        kind = winreg.REG_EXPAND_SZ if "%" in value else winreg.REG_SZ
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_SET_VALUE) as key:
            winreg.SetValueEx(key, name, 0, kind, value)
        # tell open programs; new ones see it anyway
        ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x001A, 0, "Environment", 2, 2000, None)


def env(text: str, store=None) -> Action:
    """'JAVA_HOME' reads it; 'JAVA_HOME = C:\\Java' sets it (asks first)."""
    store = store or UserEnvironment()
    name, eq, value = text.partition("=")
    name, value = name.strip(), value.strip().strip("\"'")
    if not NAME.fullmatch(name):
        raise ToolError("which variable?")
    if not eq:
        def look():
            mine, seen = store.get(name), os.environ.get(name)
            if mine is not None:
                return f"{name} = {mine}"
            return f"{name} = {seen} (set for the whole computer)" if seen is not None else f"{name} is not set"
        return Action(f"Read the variable {name}", look)
    if name.lower() in KEPT:
        raise ToolError(f"I don't change {name}; too much depends on it")
    if not value or len(value) > LONGEST or "\n" in value:
        raise ToolError("what should it be?")
    old = store.get(name)

    def do():
        store.set(name, value)
        return f"{name} = {value} (new windows will see it)"
    was = f"it is now {old}" if old is not None else "it is not set now"
    return Action(f"Set your variable {name} to {value} ({was})", do, Level.PRIVILEGED)


SERVICE = re.compile(r"[A-Za-z0-9_.-]{1,80}")
# never stopped: Windows' security, its logs, and what keeps Windows itself running
GUARDED = {"windefend", "wdnissvc", "sense", "mpssvc", "wscsvc", "securityhealthservice", "bfe", "eventlog", "rpcss",
           "rpceptmapper", "dcomlaunch", "lsm", "samss", "cryptsvc", "wuauserv", "appinfo", "winmgmt", "plugplay",
           "power", "profsvc", "schedule", "sgrmbroker", "vaultsvc", "keyiso", "ngcsvc", "ngcctnrsvc", "audiosrv",
           "audioendpointbuilder", "dhcp", "dnscache", "nsi", "brokerinfrastructure", "systemeventsbroker", "coremessagingregistrar"}


def _service(name: str):
    try:
        return psutil.win_service_get(name).as_dict()
    except psutil.NoSuchProcess:
        raise ToolError(f"there is no service called {name}") from None


def service(text: str, look=_service, admin=run_as_admin) -> Action:
    """'Spooler' -> its state. 'start Spooler' / 'stop Spooler' ask, then Windows asks too."""
    words = text.split()
    verb = words[0].lower() if len(words) == 2 and words[0].lower() in ("start", "stop") else ""
    name = words[-1] if words else ""
    if not SERVICE.fullmatch(name) or len(words) > 2 or (len(words) == 2 and not verb):
        raise ToolError("say a service, or start or stop and a service")
    info = look(name)
    shown = f"{info['display_name']} ({info['name']})"
    if not verb:
        return Action(f"Check the service {name}", lambda: f"{shown}: {info['status']}, starts {info['start_type']}")
    if verb != "start" and info["name"].lower() in GUARDED:
        raise ToolError(f"I won't {verb} {shown}: Windows or its protection needs it")

    def do():
        code = admin("net.exe", [verb, info["name"]])           # net waits until the service has started or stopped
        now = look(info["name"])["status"]
        if code:
            raise ToolError(f"it did not work (exit code {code}); {shown} is {now}")
        return f"{shown} is {now}"
    return Action(f"{verb.capitalize()} the service {shown}. Windows will ask for administrator rights itself.",
                  do, Level.HIGH_IMPACT)
