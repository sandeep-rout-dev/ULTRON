"""Looking at the computer, and opening and closing programs.

Programs come from a fixed list or the Start menu and get no arguments, so a request can
never turn into a command line.
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import socket
import subprocess
import time
from ctypes import wintypes

import psutil

from ...security.policy import Action, Level
from .base import ToolError

# name -> (what to start, its process)
APPS = {
    "notepad": ("notepad.exe", "notepad.exe"),
    "calculator": ("calc.exe", "calculatorapp.exe"),
    "paint": ("mspaint.exe", "mspaint.exe"),
    "file explorer": ("explorer.exe", None),             # closing it would take the taskbar with it
    "settings": ("ms-settings:", "systemsettings.exe"),
    "camera": ("microsoft.windows.camera:", "windowscamera.exe"),
    "clock": ("ms-clock:", "time.exe"),
    "store": ("ms-windows-store:", "winstore.app.exe"),
    "vs code": ("code", "code.exe"),
    "chrome": ("chrome.exe", "chrome.exe"),
    "edge": ("msedge.exe", "msedge.exe"),
    "word": ("winword.exe", "winword.exe"),
    "excel": ("excel.exe", "excel.exe"),
    "powerpoint": ("powerpnt.exe", "powerpnt.exe"),
}


def _start(target: str) -> None:
    if target == "code":
        path = shutil.which("code")
        if not path:
            raise FileNotFoundError
        subprocess.Popen(["cmd", "/c", path], creationflags=subprocess.CREATE_NO_WINDOW)
    else:
        os.startfile(target)                             # the way Windows itself starts things


def _app(text: str) -> tuple[str, str, str | None]:
    name = text.strip().lower().rstrip(".")
    if name not in APPS:
        raise ToolError(f"I can't open {name or 'that'}")
    return name, *APPS[name]


_START_MENU: tuple[float, dict[str, str]] = (0.0, {})


def start_menu() -> dict[str, str]:
    """Every program in the Start menu: lower-case name -> (name, app id). Read again after 5 minutes."""
    global _START_MENU
    when, apps = _START_MENU
    if time.time() - when > 300:
        out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                              "Get-StartApps | Select-Object Name, AppID | ConvertTo-Json -Compress"],
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
                             creationflags=subprocess.CREATE_NO_WINDOW).stdout
        rows = json.loads(out or "[]")
        rows = [rows] if isinstance(rows, dict) else rows
        apps = {r["Name"].strip().lower(): (r["Name"].strip(), r["AppID"]) for r in rows if r.get("Name") and r.get("AppID")}
        _START_MENU = (time.time(), apps)
    return apps


def find_in_start_menu(name: str, apps: dict) -> tuple[str, str]:
    """(shown name, app id). The exact name wins, then the only name that starts with it as whole words."""
    if name in apps:
        return apps[name]
    near = sorted(k for k in apps if k.startswith(name + " "))
    if len(near) == 1:
        return apps[near[0]]
    if near:
        raise ToolError("which one: " + ", ".join(apps[k][0] for k in near[:5]) + "?")
    raise ToolError(f"I can't open {name or 'that'}")                # the words ULTRON learned


def open_app(text: str, start=_start, menu=start_menu) -> Action:
    try:
        name, target, _ = _app(text)
    except ToolError:
        wanted = text.strip().lower().rstrip(".")
        if not wanted:
            raise
        name, app_id = find_in_start_menu(wanted, menu())
        target = "shell:AppsFolder\\" + app_id             # how the Start menu itself opens it

    def do():
        try:
            start(target)
        except OSError:
            raise ToolError(f"{name} is not on this computer") from None
        return "opened"
    return Action(f"Open {name}", do)


def _close(process: str) -> None:
    # without /F: the program is asked to close, so it can still offer to save
    subprocess.run(["taskkill", "/IM", process], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)


def _running() -> set[str]:
    return {(p.info["name"] or "").lower() for p in psutil.process_iter(["name"])}


def close_app(text: str, close=_close, running=_running) -> Action:
    name, _, process = _app(text)
    if process is None:
        raise ToolError(f"I can't close {name}")
    if process not in running():
        raise ToolError(f"{name} is not open")

    def do():
        close(process)
        return "closing"
    return Action(f"Close every {name} window", do, Level.HIGH_IMPACT)


def _battery() -> str:
    b = psutil.sensors_battery()
    return f"{b.percent:.0f}%, {'plugged in' if b.power_plugged else 'on battery'}" if b else "there is no battery"


GB = 1024 ** 3
FACTS = {
    "time": lambda: time.strftime("%I:%M %p").lstrip("0"),
    "date": lambda: f"{time.strftime('%A')}, {time.localtime().tm_mday} {time.strftime('%B %Y')}",
    "battery": _battery,
    "disk": lambda: f"{psutil.disk_usage('C:/').free / GB:.0f} GB free",
    "ram": lambda: f"{psutil.virtual_memory().percent:.0f}% used",
    "processor": lambda: f"{psutil.cpu_percent(0.2):.0f}% busy",
}


def _os() -> str:
    release, version = platform.release(), platform.version()
    build = int(version.split(".")[-1]) if version.split(".")[-1].isdigit() else 0
    name = "Windows 11" if release == "10" and build >= 22000 else f"Windows {release}"
    return f"{name}, build {build}"


def _uptime() -> str:
    mins = int((time.time() - psutil.boot_time()) // 60)
    days, hours, mins = mins // 1440, mins // 60 % 24, mins % 60
    parts = [f"{days} day{'s' * (days != 1)}"] * bool(days) + [f"{hours} hour{'s' * (hours != 1)}"] * bool(hours)
    return "on for " + ", ".join(parts + [f"{mins} minute{'s' * (mins != 1)}"])


VIRTUAL = ("vethernet", "loopback", "virtualbox", "vmware", "bluetooth")


def _network() -> str:
    stats, addrs = psutil.net_if_stats(), psutil.net_if_addrs()
    up = [f"{n} ({a.address})" for n, s in stats.items() if s.isup for a in addrs.get(n, [])
          if a.family == socket.AF_INET and not a.address.startswith(("127.", "169.254."))
          and not n.lower().startswith(VIRTUAL)]
    if not up:
        return "not connected"
    try:
        socket.create_connection(("1.1.1.1", 53), timeout=2).close()
        online = "the internet works"
    except OSError:
        online = "no internet"
    return f"connected by {', '.join(up[:3])}; {online}"


def _gpu() -> str:
    out = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                          "(Get-CimInstance Win32_VideoController).Name"], capture_output=True, text=True,
                         timeout=30, creationflags=subprocess.CREATE_NO_WINDOW).stdout
    names = [n.strip() for n in out.splitlines() if n.strip()]
    return ", ".join(names) or "I can't tell"


def _size(n: float) -> str:
    return f"{n / GB:.1f} GB" if n >= GB else f"{n / 1024 ** 2:.0f} MB"


def _programs() -> str:
    """The five programs using the most memory, all their processes counted together."""
    used: dict[str, int] = {}
    for p in psutil.process_iter(["name", "memory_info"]):
        if p.info["name"] and p.info["memory_info"]:
            name = p.info["name"].removesuffix(".exe").removesuffix(".EXE")
            used[name] = used.get(name, 0) + p.info["memory_info"].rss
    top = sorted(used.items(), key=lambda kv: -kv[1])[:5]
    return ", ".join(f"{n} {_size(b)}" for n, b in top)


def window_titles() -> list[str]:
    """Titles of the windows on screen, front first."""
    user32, titles = ctypes.windll.user32, []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def each(hwnd, _):
        if user32.IsWindowVisible(hwnd) and not user32.GetWindow(hwnd, 4):        # 4: owned windows are dialogs' parts
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                cloaked = ctypes.c_int(0)
                ctypes.windll.dwmapi.DwmGetWindowAttribute(hwnd, 14, ctypes.byref(cloaked), 4)
                if not cloaked.value and buf.value not in ("Program Manager", "Windows Input Experience"):
                    titles.append(buf.value)
        return True
    user32.EnumWindows(each, 0)
    return titles


def _windows() -> str:
    titles = window_titles()
    return "; ".join(titles[:8]) if titles else "no windows are open"


FACTS.update({"os": _os, "uptime": _uptime, "network": _network, "gpu": _gpu, "programs": _programs, "windows": _windows})
ALSO = {"windows version": "os", "operating system": "os", "graphics": "gpu", "graphics card": "gpu", "internet": "network",
        "wifi": "network", "wi-fi": "network", "apps": "programs", "memory": "ram", "cpu": "processor", "storage": "disk"}


def installed(text: str, which=shutil.which, menu=start_menu) -> Action:
    """'git' -> 'yes: C:\\Program Files\\Git\\cmd\\git.exe'"""
    name = text.strip().lower().rstrip(".?")
    if not name or any(c in name for c in '\\/:*?"<>|'):
        raise ToolError("which program?")

    def do():
        path = which(name)
        if path:
            return f"yes: {path}"
        found = [shown for key, (shown, _) in menu().items() if name in key]
        if found:
            return "yes: " + ", ".join(found[:3]) + " (in the Start menu)"
        return f"no, I can't find {name}"
    return Action(f"Check whether {name} is installed", do)


# Never ended, whatever the user says: Windows itself, its security, and ULTRON.
PROTECTED = {"system", "registry", "smss.exe", "csrss.exe", "wininit.exe", "winlogon.exe", "services.exe", "lsass.exe",
             "lsaiso.exe", "svchost.exe", "fontdrvhost.exe", "dwm.exe", "explorer.exe", "msmpeng.exe", "nissrv.exe",
             "securityhealthservice.exe", "sgrmbroker.exe", "memcompression", "audiodg.exe", "conhost.exe", "taskmgr.exe"}


def _ours() -> set[int]:
    me = psutil.Process()
    return {me.pid, *(p.pid for p in me.parents())}


def _matching(name: str) -> list[psutil.Process]:
    want = {name, name + ".exe"}
    return [p for p in psutil.process_iter(["name"]) if (p.info["name"] or "").lower() in want]


def end_program(text: str, find=_matching, ours=_ours) -> Action:
    """For a program that has stopped responding. Unlike close_app, it can't offer to save."""
    name = text.strip().lower().rstrip(".")
    if not name:
        raise ToolError("which program?")
    if name in PROTECTED or name + ".exe" in PROTECTED:
        raise ToolError(f"I won't end {name}: Windows needs it")
    procs = [p for p in find(name) if p.pid not in ours()]
    if not procs:
        raise ToolError(f"{name} is not running")
    shown = procs[0].info["name"]

    def do():
        gone = 0
        for p in procs:
            try:
                p.kill()
                gone += 1
            except psutil.Error:
                pass
        if not gone:
            raise ToolError(f"Windows would not let me end {shown}")
        return f"ended {gone} of {len(procs)}"
    return Action(f"End {shown} now ({len(procs)} process{'es' * (len(procs) != 1)}); anything unsaved in it is lost",
                  do, Level.HIGH_IMPACT)


def computer(text: str) -> Action:
    """'battery' -> '97%, plugged in'"""
    what = text.strip().lower().rstrip(".")
    what = ALSO.get(what, what)
    if what not in FACTS:
        raise ToolError(f"I can't check {what or 'that'}")
    return Action(f"Check the {what}", FACTS[what])
