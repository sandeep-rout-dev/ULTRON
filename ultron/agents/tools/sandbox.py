"""Runs Python code where it can do no harm.

The code runs in a Windows AppContainer, the same mechanism Store apps use, with no
capabilities at all. Windows itself then refuses it the network and every file except
a clean copy of Python (read only) and one empty folder made for this run. A job
object adds limits: one process, 256 MB, ten seconds, and it dies if we do.

No administrator rights are needed. The only setting changed is who may read
ULTRON's own copy of Python.
"""
from __future__ import annotations

import ctypes
import msvcrt
import os
import shutil
import subprocess
import tempfile
import threading
from ctypes import POINTER, Structure, byref, c_size_t, c_void_p, sizeof
from ctypes import wintypes as w
from pathlib import Path

from ...paths import SANDBOX
from ...security.policy import Action
from .base import ToolError

NAME = "ULTRON.Sandbox"
SECONDS, MEMORY, OUTPUT = 10, 256 * 1024 ** 2, 20_000
SUSPENDED, DETACHED, UNICODE_ENV, EXTENDED = 0x4, 0x8, 0x400, 0x80000
ATTR_HANDLES, ATTR_CAPABILITIES = 0x20002, 0x20009

k32 = ctypes.WinDLL("kernel32", use_last_error=True)
adv, uenv = ctypes.WinDLL("advapi32", use_last_error=True), ctypes.WinDLL("userenv", use_last_error=True)


class StartupInfo(Structure):
    _fields_ = [("cb", w.DWORD), ("res", w.LPWSTR), ("desktop", w.LPWSTR), ("title", w.LPWSTR), *((n, w.DWORD) for n in (
        "x", "y", "xs", "ys", "xc", "yc", "fill", "flags")), ("show", w.WORD), ("cb2", w.WORD), ("res2", c_void_p),
        ("stdin", w.HANDLE), ("stdout", w.HANDLE), ("stderr", w.HANDLE), ("attributes", c_void_p)]


class ProcessInfo(Structure):
    _fields_ = [("process", w.HANDLE), ("thread", w.HANDLE), ("pid", w.DWORD), ("tid", w.DWORD)]


class Capabilities(Structure):
    _fields_ = [("sid", c_void_p), ("list", c_void_p), ("count", w.DWORD), ("reserved", w.DWORD)]


class Limits(Structure):
    _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64), ("flags", w.DWORD), ("min_ws", c_size_t),
                ("max_ws", c_size_t), ("processes", w.DWORD), ("affinity", c_size_t), ("priority", w.DWORD),
                ("scheduling", w.DWORD), ("io", ctypes.c_uint64 * 6), ("process_memory", c_size_t), ("job_memory", c_size_t),
                ("peak_process", c_size_t), ("peak_job", c_size_t)]


k32.CreateJobObjectW.restype = w.HANDLE
k32.CreateJobObjectW.argtypes = [c_void_p, w.LPCWSTR]
k32.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, c_void_p, w.DWORD]
k32.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
k32.TerminateJobObject.argtypes = [w.HANDLE, w.UINT]
k32.TerminateProcess.argtypes = [w.HANDLE, w.UINT]
k32.ResumeThread.argtypes = [w.HANDLE]
k32.ResumeThread.restype = w.DWORD
k32.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
k32.WaitForSingleObject.restype = w.DWORD
k32.GetExitCodeProcess.argtypes = [w.HANDLE, POINTER(w.DWORD)]
k32.CloseHandle.argtypes = [w.HANDLE]
k32.InitializeProcThreadAttributeList.argtypes = [c_void_p, w.DWORD, w.DWORD, POINTER(c_size_t)]
k32.UpdateProcThreadAttribute.argtypes = [c_void_p, w.DWORD, c_size_t, c_void_p, c_size_t, c_void_p, c_void_p]
k32.DeleteProcThreadAttributeList.argtypes = [c_void_p]
k32.CreateProcessW.argtypes = [w.LPCWSTR, w.LPWSTR, c_void_p, c_void_p, w.BOOL, w.DWORD, c_void_p, w.LPCWSTR, c_void_p, c_void_p]
k32.LocalFree.argtypes = [c_void_p]
adv.ConvertSidToStringSidW.argtypes = [c_void_p, POINTER(c_void_p)]
adv.FreeSid.argtypes = [c_void_p]
uenv.CreateAppContainerProfile.argtypes = [w.LPCWSTR, w.LPCWSTR, w.LPCWSTR, c_void_p, w.DWORD, POINTER(c_void_p)]
uenv.CreateAppContainerProfile.restype = ctypes.c_uint32
uenv.DeriveAppContainerSidFromAppContainerName.argtypes = [w.LPCWSTR, POINTER(c_void_p)]
uenv.DeriveAppContainerSidFromAppContainerName.restype = ctypes.c_uint32


def _must(ok):
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())
    return ok


def container() -> c_void_p:
    """The sandbox's identity, made the first time."""
    sid = c_void_p()
    made = uenv.CreateAppContainerProfile(NAME, "ULTRON sandbox", "Runs ULTRON's code safely", None, 0, byref(sid))
    if made == 0x800700B7:                               # it already exists
        made = uenv.DeriveAppContainerSidFromAppContainerName(NAME, byref(sid))
    if made:
        raise OSError(f"Windows could not make the sandbox ({made:#x})")
    return sid


def _name(sid) -> str:
    p = c_void_p()
    _must(adv.ConvertSidToStringSidW(sid, byref(p)))
    try:
        return ctypes.wstring_at(p.value)
    finally:
        k32.LocalFree(p)


def _allow(folder: Path, sid: str, rights: str) -> None:
    subprocess.run(["icacls", str(folder), "/grant", f"*{sid}:(OI)(CI){rights}", "/T", "/Q"], check=True, capture_output=True,
                   creationflags=subprocess.CREATE_NO_WINDOW)


def _job() -> int:
    job = _must(k32.CreateJobObjectW(None, None))
    # flags: one process, memory per process and in all, die on error, die with us
    lim = Limits(flags=0x8 | 0x100 | 0x200 | 0x400 | 0x2000, processes=1, process_memory=MEMORY, job_memory=MEMORY)
    _must(k32.SetInformationJobObject(job, 9, byref(lim), sizeof(lim)))
    ui = w.DWORD(0xFF)                                   # no clipboard, no other windows, no shutting down
    _must(k32.SetInformationJobObject(job, 4, byref(ui), sizeof(ui)))
    return job


def _start(job, sid, python: Path, script: Path, out, nul) -> ProcessInfo:
    size = c_size_t()
    k32.InitializeProcThreadAttributeList(None, 2, 0, byref(size))
    attrs = ctypes.create_string_buffer(size.value)
    _must(k32.InitializeProcThreadAttributeList(attrs, 2, 0, byref(size)))
    try:
        caps, handles = Capabilities(sid, None, 0, 0), (w.HANDLE * 2)(out, nul)
        _must(k32.UpdateProcThreadAttribute(attrs, 0, ATTR_CAPABILITIES, byref(caps), sizeof(caps), None, None))
        _must(k32.UpdateProcThreadAttribute(attrs, 0, ATTR_HANDLES, handles, sizeof(handles), None, None))
        si = StartupInfo(flags=0x100, stdin=nul, stdout=out, stderr=out, attributes=ctypes.addressof(attrs))
        si.cb = sizeof(si)
        pi = ProcessInfo()
        cmd = ctypes.create_unicode_buffer(f'"{python}" -I -B -X utf8 "{script}"')
        variables = {"LOCALAPPDATA": os.environ["LOCALAPPDATA"], "SystemRoot": os.environ["SystemRoot"], "TEMP": script.parent,
                     "TMP": script.parent}              # Windows needs LOCALAPPDATA to start a container
        env = ctypes.create_unicode_buffer("".join(f"{k}={v}\0" for k, v in variables.items()) + "\0")
        _must(k32.CreateProcessW(str(python), cmd, None, None, True, SUSPENDED | DETACHED | UNICODE_ENV | EXTENDED, env,
                                 str(script.parent), byref(si), byref(pi)))
    finally:
        k32.DeleteProcThreadAttributeList(attrs)
    if not k32.AssignProcessToJobObject(job, pi.process):    # never let it start without its limits
        k32.TerminateProcess(pi.process, 1)
        raise ctypes.WinError(ctypes.get_last_error())
    k32.ResumeThread(pi.thread)
    return pi


def run_python(code: str, seconds: float = SECONDS, home: Path = SANDBOX) -> tuple[str, str]:
    """-> (what it printed, what went wrong or "")"""
    python = home / "python" / "python.exe"
    if not python.exists():
        raise ToolError("the sandbox is not set up")
    sid = container()
    work = Path(tempfile.mkdtemp(prefix="run-", dir=home))
    job = pi = None
    try:
        name, mark = _name(sid), home / "ready.txt"
        if not mark.exists() or mark.read_text() != name:
            _allow(home / "python", name, "(RX)")
            mark.write_text(name)
        _allow(work, name, "(M)")
        script = work / "main.py"
        script.write_text(code, encoding="utf-8")
        job = _job()
        r, wr = os.pipe()
        nul = os.open("nul", os.O_RDONLY)
        for fd in (wr, nul):
            os.set_inheritable(fd, True)
        try:
            pi = _start(job, sid, python, script, msvcrt.get_osfhandle(wr), msvcrt.get_osfhandle(nul))
        except BaseException:
            os.close(r)
            raise
        finally:
            os.close(wr)
            os.close(nul)
        got, full = bytearray(), threading.Event()

        def read():
            with os.fdopen(r, "rb", buffering=0) as f:
                while chunk := f.read(4096):
                    got.extend(chunk)
                    if len(got) > OUTPUT:
                        full.set()
                        k32.TerminateJobObject(job, 1)
                        return
        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        late = k32.WaitForSingleObject(pi.process, int(seconds * 1000)) != 0
        if late:
            k32.TerminateJobObject(job, 1)
            k32.WaitForSingleObject(pi.process, 5000)
        reader.join(5)
        code_ = w.DWORD()
        k32.GetExitCodeProcess(pi.process, byref(code_))
        text = bytes(got[:OUTPUT]).decode("utf-8", errors="replace").replace("\r\n", "\n").strip()
        if full.is_set():
            return text, "it printed too much"
        if late:
            return text, "it took too long"
        if code_.value:
            return text, (text.splitlines() or ["it crashed"])[-1]
        return text, ""
    finally:
        if pi:
            k32.CloseHandle(pi.thread)
            k32.CloseHandle(pi.process)
        if job:
            k32.CloseHandle(job)                         # kills anything still running
        adv.FreeSid(sid)
        shutil.rmtree(work, ignore_errors=True)


def python(text: str) -> Action:
    if not text.strip():
        raise ToolError("there is no code to run")

    def do():
        out, wrong = run_python(text)
        if wrong:
            raise ToolError(wrong)
        return out or "it printed nothing"
    return Action(f"Run in the sandbox: {text}", do)
