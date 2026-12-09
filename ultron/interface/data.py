"""What the dashboards show. No Qt here, so it can be tested on its own."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import psutil

PROGRESS = re.compile(r"step\s+([\d,]+)/([\d,]+)\s.*?ETA ([\d.]+)h")
RUNNING_WITHIN = 300        # seconds since the log last grew


@dataclass
class Run:
    name: str
    state: str                                      # "Running", "Finished" or "Stopped"
    step: int = 0
    max_steps: int = 0
    eta_hours: float | None = None
    losses: list[tuple[int, float]] = field(default_factory=list)
    scores: list[dict] = field(default_factory=list)


def read_jsonl(path: Path) -> list[dict]:
    """A line that is still being written is skipped."""
    out = []
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                out.append(row)
    return out


def tail(path: Path, size: int = 8000) -> str:
    if not path.exists():
        return ""
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - size))
        return f.read().decode("utf-8", errors="replace")


def smooth(points: list[tuple[int, float]], window: int = 10) -> list[tuple[int, float]]:
    """Average of the last few readings; single steps jump around too much to read."""
    out, total = [], 0.0
    for i, (x, y) in enumerate(points):
        total += y - (points[i - window][1] if i >= window else 0.0)
        out.append((x, total / min(i + 1, window)))
    return out


def list_runs(root: Path) -> list[str]:
    """Training runs, the one worked on last first."""
    if not root.exists():
        return []
    dirs = [d for d in root.iterdir() if (d / "train_config.json").exists() or (d / "train_log.jsonl").exists()]
    return [d.name for d in sorted(dirs, key=_last_written, reverse=True)]


def _last_written(d: Path) -> float:
    return max((f.stat().st_mtime for f in (d / "console.log", d / "train_log.jsonl") if f.exists()), default=0)


def read_run(d: Path) -> Run:
    log = read_jsonl(d / "train_log.jsonl")
    run = Run(d.name, "Stopped", losses=[(r["step"], r["loss"]) for r in log if "step" in r and "loss" in r],
              scores=read_jsonl(d / "eval.jsonl"))
    found = PROGRESS.findall(tail(d / "console.log"))
    if found:
        run.step, run.max_steps = (int(x.replace(",", "")) for x in found[-1][:2])
        run.eta_hours = float(found[-1][2])
    elif run.losses:
        run.step = run.losses[-1][0]
    summary, newest = d / "summary.json", _last_written(d)
    if summary.exists() and summary.stat().st_mtime >= newest - 60:     # a resumed run has an old one
        about = json.loads(summary.read_text(encoding="utf-8"))
        if about.get("stopped_because") == "finished":
            run.state = "Finished"
            run.step = run.max_steps = about.get("max_steps", run.max_steps)
    elif time.time() - newest < RUNNING_WITHIN:
        run.state = "Running"
    if run.state != "Running":
        run.eta_hours = None
    return run


def hours(h: float) -> str:
    m = round(h * 60)
    return f"{m} min" if m < 60 else f"{m // 60} h {m % 60:02d} min"


def system_status(disk: str = "C:/") -> list[tuple[str, str, float]]:
    """(label, value, how full from 0 to 1)"""
    ram, space, battery = psutil.virtual_memory(), psutil.disk_usage(disk), psutil.sensors_battery()
    cpu, gb = psutil.cpu_percent(), 1024 ** 3
    out = [("Processor", f"{cpu:.0f}% busy", cpu / 100),
           ("Memory (RAM)", f"{ram.used / gb:.1f} of {ram.total / gb:.1f} GB used", ram.percent / 100),
           ("Disk", f"{space.free / gb:,.0f} GB free", space.percent / 100)]
    if battery:
        power = "plugged in" if battery.power_plugged else "on battery"
        out.append(("Battery", f"{battery.percent:.0f}%, {power}", battery.percent / 100))
    return out
