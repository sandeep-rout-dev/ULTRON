"""Administrator rights, only the way Windows offers them.

ULTRON has already asked in its own window. This then starts the program with Windows'
own "run as administrator" (the same as right-click > Run as administrator), so Windows
shows its own UAC prompt and the user decides there. ULTRON never stores a password,
never changes UAC, never uses scheduled tasks or services to get rights, and never runs
itself as administrator.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes

from ..agents.tools.base import ToolError

CANCELLED = 1223                 # the user said no at the UAC prompt
WAIT_TIMEOUT = 0x102


class _Info(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("fMask", ctypes.c_ulong), ("hwnd", wintypes.HWND),
                ("lpVerb", wintypes.LPCWSTR), ("lpFile", wintypes.LPCWSTR), ("lpParameters", wintypes.LPCWSTR),
                ("lpDirectory", wintypes.LPCWSTR), ("nShow", ctypes.c_int), ("hInstApp", wintypes.HINSTANCE),
                ("lpIDList", ctypes.c_void_p), ("lpClass", wintypes.LPCWSTR), ("hkeyClass", wintypes.HKEY),
                ("dwHotKey", wintypes.DWORD), ("hIcon", wintypes.HANDLE), ("hProcess", wintypes.HANDLE)]


def quote(arg: str) -> str:
    """One argument, the way Windows programs read them."""
    if arg and not any(c in arg for c in ' \t"'):
        return arg
    out, slashes = '"', 0
    for c in arg:
        if c == "\\":
            slashes += 1
            continue
        if c == '"':
            out += "\\" * (2 * slashes + 1) + '"'
        else:
            out += "\\" * slashes + c
        slashes = 0
    return out + "\\" * (2 * slashes) + '"'


def run_as_admin(program: str, args: list[str], timeout: float = 300) -> int:
    """Windows asks the user; returns the program's exit code. Raises ToolError if they say no."""
    info = _Info(cbSize=ctypes.sizeof(_Info), fMask=0x40,            # SEE_MASK_NOCLOSEPROCESS
                 lpVerb="runas", lpFile=program, lpParameters=" ".join(quote(a) for a in args), nShow=1)
    if not ctypes.windll.shell32.ShellExecuteExW(ctypes.byref(info)):
        if ctypes.GetLastError() == CANCELLED:
            raise ToolError("you said no at the Windows prompt")
        raise ToolError("Windows could not start it")
    k32 = ctypes.windll.kernel32
    try:
        if k32.WaitForSingleObject(info.hProcess, int(timeout * 1000)) == WAIT_TIMEOUT:
            raise ToolError(f"it is still running after {timeout:.0f} seconds")
        code = wintypes.DWORD()
        k32.GetExitCodeProcess(info.hProcess, ctypes.byref(code))
        return code.value
    finally:
        k32.CloseHandle(info.hProcess)
