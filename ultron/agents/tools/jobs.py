"""Every program ULTRON starts goes through here, so the user can stop all of them at once.

Each one has a time limit, except servers, which run until stopped. Arguments are always a
list: nothing is ever pieced together into a command line.
"""
from __future__ import annotations

import subprocess
import threading
from pathlib import Path

import psutil

from .base import ToolError

QUIET = getattr(subprocess, "CREATE_NO_WINDOW", 0)       # output comes back to the chat instead


def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        parent = psutil.Process(proc.pid)
        for child in parent.children(recursive=True):
            child.kill()
        parent.kill()
    except psutil.NoSuchProcess:
        pass


class Jobs:
    def __init__(self):
        self._lock = threading.Lock()
        self._running: dict[str, subprocess.Popen] = {}
        self._stopped: set[int] = set()
        self._count = 0

    def run(self, argv: list[str], cwd: str | Path | None = None, timeout: float = 120, env=None) -> tuple[int, str]:
        """Run to the end; return (exit code, everything it printed). Raises ToolError if stopped."""
        try:
            proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                                    creationflags=QUIET)
        except FileNotFoundError:
            raise ToolError(f"{Path(argv[0]).name} is not on this computer") from None
        with self._lock:
            self._count += 1
            key = f"run-{self._count}"
            self._running[key] = proc
        try:
            out, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            proc.communicate()
            raise ToolError(f"it took longer than {timeout:.0f} seconds, so I stopped it") from None
        finally:
            with self._lock:
                self._running.pop(key, None)
        if proc.pid in self._stopped:
            self._stopped.discard(proc.pid)
            raise ToolError("you stopped it")
        return proc.returncode, out or ""

    def start(self, key: str, argv: list[str], cwd: str | Path | None = None, log: Path | None = None) -> subprocess.Popen:
        """Start something that keeps running (a server). Its output goes to log."""
        with self._lock:
            old = self._running.get(key)
            if old and old.poll() is None:
                raise ToolError(f"{key} is already running")
        out = open(log, "a", encoding="utf-8") if log else subprocess.DEVNULL
        try:
            proc = subprocess.Popen(argv, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    creationflags=QUIET)
        except FileNotFoundError:
            raise ToolError(f"{Path(argv[0]).name} is not on this computer") from None
        finally:
            if log:
                out.close()
        with self._lock:
            self._running[key] = proc
        return proc

    def stop(self, key: str) -> bool:
        with self._lock:
            proc = self._running.pop(key, None)
        if proc is None or proc.poll() is not None:
            return False
        self._stopped.add(proc.pid)
        _kill_tree(proc)
        return True

    def stop_all(self) -> int:
        """The Activity page's Stop button."""
        with self._lock:
            keys = list(self._running)
        return sum(self.stop(k) for k in keys)

    def running(self) -> list[str]:
        with self._lock:
            return sorted(k for k, p in self._running.items() if p.poll() is None)


JOBS = Jobs()
