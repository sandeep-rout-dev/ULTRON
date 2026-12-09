"""Installing software with winget, Windows' own package manager.

Only by exact package id, and only after showing the user its name and publisher. winget
runs in its own window, where the user sees everything, answers the package's licence
question themselves, and gets Windows' own UAC prompt if the installer needs it.
"""
from __future__ import annotations

import re
import subprocess

from ...security.policy import Action, Level
from .base import ToolError

PACKAGE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9.+_-]{1,100}")
# everyday names -> winget ids, so ULTRON's small model doesn't have to remember ids
KNOWN = {
    "git": "Git.Git", "vlc": "VideoLAN.VLC", "7-zip": "7zip.7zip", "7zip": "7zip.7zip", "python": "Python.Python.3.12",
    "node": "OpenJS.NodeJS.LTS", "nodejs": "OpenJS.NodeJS.LTS", "node.js": "OpenJS.NodeJS.LTS",
    "vs code": "Microsoft.VisualStudioCode", "visual studio code": "Microsoft.VisualStudioCode", "chrome": "Google.Chrome",
    "google chrome": "Google.Chrome", "firefox": "Mozilla.Firefox", "notepad++": "Notepad++.Notepad++", "zoom": "Zoom.Zoom",
    "spotify": "Spotify.Spotify", "discord": "Discord.Discord", "obs": "OBSProject.OBSStudio", "obs studio": "OBSProject.OBSStudio",
    "gimp": "GIMP.GIMP", "audacity": "Audacity.Audacity", "blender": "BlenderFoundation.Blender", "steam": "Valve.Steam",
    "powertoys": "Microsoft.PowerToys", "windows terminal": "Microsoft.WindowsTerminal", "telegram": "Telegram.TelegramDesktop",
    "slack": "SlackTechnologies.Slack", "brave": "Brave.Brave", "java": "EclipseAdoptium.Temurin.21.JDK",
    "everything": "voidtools.Everything", "paint.net": "dotPDN.PaintDotNet", "sharex": "ShareX.ShareX",
    "libreoffice": "TheDocumentFoundation.LibreOffice", "inkscape": "Inkscape.Inkscape", "postman": "Postman.Postman",
}
QUIET = getattr(subprocess, "CREATE_NO_WINDOW", 0)
OWN_WINDOW = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)


def _winget(*args: str, timeout: float = 120) -> tuple[int, str]:
    try:
        r = subprocess.run(["winget", *args, "--disable-interactivity"], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout, creationflags=QUIET)
    except FileNotFoundError:
        raise ToolError("winget is not on this computer") from None
    except subprocess.TimeoutExpired:
        raise ToolError("winget did not answer in time") from None
    return r.returncode, r.stdout


def describe(package: str, winget=_winget) -> tuple[str, str]:
    """(name, publisher) as winget's own catalogue gives them."""
    code, out = winget("show", "--id", package, "--exact", "--source", "winget")
    found = re.search(r"^Found (.+?) \[" + re.escape(package) + r"\]", out, re.M | re.I)
    if code or not found:
        raise ToolError(f"winget has no package with the id {package}")
    publisher = re.search(r"^Publisher:\s*(.+)$", out, re.M)
    return found.group(1).strip(), publisher.group(1).strip() if publisher else "an unknown publisher"


def is_installed(package: str, winget=_winget) -> bool:
    code, out = winget("list", "--id", package, "--exact")
    return code == 0 and package.lower() in out.lower()


def _install_in_own_window(package: str) -> int:
    proc = subprocess.Popen(["winget", "install", "--id", package, "--exact", "--source", "winget"],
                            creationflags=OWN_WINDOW)
    return proc.wait(timeout=1800)


def install(text: str, winget=_winget, run=_install_in_own_window) -> Action:
    """'git' or 'Git.Git' -> asks: Install Git by The Git Development Community?"""
    wanted = text.strip().strip("\"'").rstrip(".")
    package = KNOWN.get(wanted.lower(), wanted)
    if not PACKAGE_ID.fullmatch(package) or "." not in package:
        raise ToolError(f"I don't know the winget id for {wanted or 'that'}; tell me the exact id, like Git.Git")
    if is_installed(package, winget):
        return Action(f"Check {package}", lambda: f"{package} is already installed")
    name, publisher = describe(package, winget)

    def do():
        code = run(package)
        if is_installed(package, winget):
            return f"{name} is installed"
        raise ToolError(f"{name} was not installed (winget exit code {code})")
    return Action(f"Install {name} ({package}) by {publisher}, using winget in its own window. The package's licence "
                  f"and Windows' administrator prompt, if any, are yours to answer there.", do, Level.HIGH_IMPACT)
