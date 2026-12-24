"""Runs on the rented GPU machine (Linux), called over SSH by scripts/gpu_run.py on the laptop.

It only touches files under its root folder (/workspace, or ULTRON_REMOTE_ROOT in tests). Every answer is one line
of JSON on stdout, except `send`, which writes the file's bytes.

  remote.py info                          what machine this is
  remote.py setup                         install the two small packages the code needs beyond PyTorch
  remote.py receive PATH                  stdin -> PATH (written whole or not at all)
  remote.py hash PATH                     size and SHA-256 of PATH
  remote.py join PATH PARTS SHA256        PATH.part000 ... -> PATH, checked, parts removed
  remote.py send PATH                     PATH -> stdout
  remote.py start KIND CONFIG             start (or resume) a training in the background; KIND is pretrain or sft
  remote.py status OUT_DIR                is it running, its last log line, last evaluation, the GPU's load
  remote.py stop OUT_DIR                  ask the run to save and stop (a STOP file)
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("ULTRON_REMOTE_ROOT", "/workspace"))
CODE = ROOT / "ultron"
SCRIPTS = {"pretrain": "scripts/pretrain.py", "sft": "scripts/sft.py"}
CHUNK = 1 << 20


def inside(rel: str) -> Path:
    """A path under ROOT; anything that would leave it is refused."""
    p = (ROOT / rel).resolve()
    if p != ROOT.resolve() and ROOT.resolve() not in p.parents:
        raise SystemExit(f"refused: {rel} is outside {ROOT}")
    return p


def sha256(path: Path, start: int = 0, length: int | None = None) -> str:
    h, left = hashlib.sha256(), length
    with path.open("rb") as f:
        f.seek(start)
        while left is None or left > 0:
            b = f.read(CHUNK if left is None else min(CHUNK, left))
            if not b:
                break
            h.update(b)
            if left is not None:
                left -= len(b)
    return h.hexdigest()


def say(**answer) -> None:
    print(json.dumps(answer), flush=True)


def gpu() -> list[dict]:
    if not shutil.which("nvidia-smi"):
        return []
    out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    keys = ("name", "memory_mb", "used_mb", "busy_percent")
    return [dict(zip(keys, (v.strip() for v in line.split(",")))) for line in out.strip().splitlines() if line]


def info() -> None:
    try:
        import torch
        torch_info = {"torch": torch.__version__, "cuda": torch.cuda.is_available()}
    except ImportError:
        torch_info = {"torch": None, "cuda": False}
    commit = (CODE / "COMMIT").read_text().strip() if (CODE / "COMMIT").exists() else None
    say(root=str(ROOT), python=sys.executable, gpus=gpu(), disk_free_gb=round(shutil.disk_usage(ROOT).free / 1e9, 1),
        code_commit=commit, **torch_info)


def setup() -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyyaml", "regex"], check=True,
                   stdout=subprocess.DEVNULL)
    info()


def receive(rel: str) -> None:
    path = inside(rel)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        shutil.copyfileobj(sys.stdin.buffer, f, CHUNK)
    tmp.replace(path)
    say(path=rel, size=path.stat().st_size, sha256=sha256(path))


def hash_(rel: str) -> None:
    path = inside(rel)
    say(path=rel, size=path.stat().st_size if path.exists() else None, sha256=sha256(path) if path.exists() else None)


def join(rel: str, parts: int, want: str) -> None:
    path = inside(rel)
    names = [path.with_name(f"{path.name}.part{i:03d}") for i in range(parts)]
    missing = [n.name for n in names if not n.exists()]
    if missing:
        raise SystemExit(f"missing parts: {missing[:5]}")
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as out:
        for n in names:
            with n.open("rb") as f:
                shutil.copyfileobj(f, out, CHUNK)
    got = sha256(tmp)
    if got != want:
        tmp.unlink()
        raise SystemExit(f"{rel} came out different ({got[:12]}, expected {want[:12]}); the parts were kept")
    tmp.replace(path)
    for n in names:
        n.unlink()
    say(path=rel, size=path.stat().st_size, sha256=got)


def send(rel: str) -> None:
    with inside(rel).open("rb") as f:
        shutil.copyfileobj(f, sys.stdout.buffer, CHUNK)
    sys.stdout.buffer.flush()


def pid_file(out_dir: Path) -> Path:
    return out_dir / "remote.pid"


def running(out_dir: Path) -> int | None:
    p = pid_file(out_dir)
    if not p.exists():
        return None
    pid = int(p.read_text())
    return pid if alive(pid) else None


def alive(pid: int) -> bool:
    if os.name == "nt":                                   # on Windows os.kill(pid, 0) would end the process
        out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
        return f" {pid} " in f" {out} "
    try:
        os.kill(pid, 0)                                   # signal 0: is it alive? (nothing is sent)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def out_dir_of(config: Path) -> Path:
    import yaml
    return Path(yaml.safe_load(config.read_text(encoding="utf-8-sig"))["out_dir"])


def start(kind: str, rel_config: str) -> None:
    if kind not in SCRIPTS:
        raise SystemExit(f"unknown kind {kind!r}; one of {sorted(SCRIPTS)}")
    config = (CODE / rel_config).resolve()
    if CODE.resolve() not in config.parents:
        raise SystemExit(f"refused: {rel_config} is not in the code folder")
    out = inside(str(out_dir_of(config)))
    out.mkdir(parents=True, exist_ok=True)
    pid = running(out)
    if pid:
        say(started=False, already_running=pid, out_dir=str(out))
        return
    with (out / "console.out").open("ab") as log:
        proc = subprocess.Popen([sys.executable, SCRIPTS[kind], str(config)], cwd=CODE, stdout=log,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    pid_file(out).write_text(str(proc.pid))
    say(started=True, pid=proc.pid, out_dir=str(out))


def last_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    lines = path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    return json.loads(lines[-1]) if lines else None


def status(out_dir: str) -> None:
    out = inside(out_dir)
    console = out / "console.log"
    tail = console.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-3:] if console.exists() else []
    summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else None
    say(out_dir=str(out), running=running(out) is not None, last_step=last_json(out / "train_log.jsonl"),
        last_eval=last_json(out / "eval.jsonl"), summary=summary, console=tail, gpus=gpu(),
        disk_free_gb=round(shutil.disk_usage(ROOT).free / 1e9, 1))


def stop(out_dir: str) -> None:
    out = inside(out_dir)
    (out / "STOP").write_text("")
    say(stop_asked=True, running=running(out) is not None)


def main(argv: list[str]) -> None:
    if not argv:
        raise SystemExit(__doc__)
    cmd, args = argv[0], argv[1:]
    table = {"info": info, "setup": setup, "receive": receive, "hash": hash_, "send": send,
             "join": lambda rel, n, s: join(rel, int(n), s), "start": start, "status": status, "stop": stop}
    if cmd not in table:
        raise SystemExit(f"unknown command {cmd!r}")
    table[cmd](*args)


if __name__ == "__main__":
    main(sys.argv[1:])
