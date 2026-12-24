"""Drive a training on a rented GPU machine from this laptop (documentation/MEDIUM_V1_PLAN.md).

The user rents the machine and pays; this script never rents, bids or pays. It talks to the machine over SSH with
the key C:/Users/<you>/.ssh/vast_ultron, and runs scripts/gpu/remote.py there.

  python scripts/gpu_run.py connect "ssh -p 41234 root@ssh5.vast.ai" --price 1.10   (the line Vast.ai shows)
  python scripts/gpu_run.py push-code                  the committed code (refuses uncommitted changes)
  python scripts/gpu_run.py setup                      two small packages; shows the GPU and PyTorch
  python scripts/gpu_run.py push-data C:/ULTRON_DATA/shards/medium_v1_10b data/medium_v1_10b
  python scripts/gpu_run.py start pretrain config/train/medium_v1.yaml
  python scripts/gpu_run.py status /workspace/runs/medium_v1
  python scripts/gpu_run.py fetch /workspace/runs/medium_v1 latest
  python scripts/gpu_run.py watch /workspace/runs/medium_v1 --every 180 --limit 100
  python scripts/gpu_run.py stop /workspace/runs/medium_v1

Data goes up in 1 GB parts, each checked; a part already there is not sent again, so a broken upload goes on
where it stopped. Weights come home checked against the fingerprint the trainer wrote.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.paths import DATA  # noqa: E402

MACHINE = DATA / "gpu" / "machine.json"
KEY = Path.home() / ".ssh" / "vast_ultron"
PART = 1 << 30                                            # 1 GiB
CHUNK = 1 << 20


# ---------------------------------------------------------------- talking to the machine
class SSH:
    """The rented machine. Commands run in a login shell, so PyTorch's environment is there."""

    def __init__(self, host: str, port: int, user: str = "root", key: Path = KEY, python: str = "python3",
                 root: str = "/workspace"):
        self.host, self.port, self.user, self.key, self.python, self.root = host, port, user, Path(key), python, root
        exe = shutil.which("ssh")
        if not exe:
            raise SystemExit("ssh was not found on this computer")
        self.base = [exe, "-i", str(self.key), "-p", str(port), "-o", "StrictHostKeyChecking=accept-new",
                     "-o", "ServerAliveInterval=30", "-o", "BatchMode=yes", f"{user}@{host}"]

    def shell(self, command: str, stdin=None, stdout=None) -> subprocess.CompletedProcess:
        return _run(self.base + [f"bash -lc {shlex.quote(command)}"], stdin, stdout)

    def remote(self, args: list[str], stdin=None, stdout=None):
        line = " ".join(shlex.quote(a) for a in [self.python, f"{self.root}/ultron/scripts/gpu/remote.py", *args])
        return _answer(self.shell(line, stdin, stdout), stdout)

    def untar(self, tar: bytes) -> None:
        r = self.root
        self.shell(f"rm -rf {r}/ultron.new && mkdir -p {r}/ultron.new && tar -x -C {r}/ultron.new && "
                   f"rm -rf {r}/ultron.old && (test ! -d {r}/ultron || mv {r}/ultron {r}/ultron.old) && "
                   f"mv {r}/ultron.new {r}/ultron && rm -rf {r}/ultron.old", io.BytesIO(tar))


class Local:
    """A folder on this computer standing in for the machine (tests). Same remote.py, run here."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def remote(self, args: list[str], stdin=None, stdout=None):
        env = {**os.environ, "ULTRON_REMOTE_ROOT": str(self.root), "PYTHONUTF8": "1"}
        cmd = [sys.executable, str(self.root / "ultron" / "scripts" / "gpu" / "remote.py"), *args]
        return _answer(_run(cmd, stdin, stdout, env), stdout)

    def untar(self, tar: bytes) -> None:
        dest = self.root / "ultron"
        if dest.exists():
            shutil.rmtree(dest)
        with tarfile.open(fileobj=io.BytesIO(tar)) as t:
            t.extractall(dest, filter="data")


def _run(cmd: list[str], stdin=None, stdout=None, env=None) -> subprocess.CompletedProcess:
    """stdin: None, a file object or an iterator of bytes; stdout: None (kept and returned) or anything with write()."""
    with subprocess.Popen(cmd, stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env) as p:
        if stdin is not None:
            for block in (iter(lambda: stdin.read(CHUNK), b"") if hasattr(stdin, "read") else stdin):
                p.stdin.write(block)
            p.stdin.close()
        if stdout is None:
            out = p.stdout.read()
        else:
            out = b""
            for block in iter(lambda: p.stdout.read(CHUNK), b""):
                stdout.write(block)
        err = p.stderr.read()
        p.wait()
    if p.returncode:
        raise SystemExit(f"on the machine: {err.decode(errors='replace').strip() or out.decode(errors='replace')}")
    return subprocess.CompletedProcess(cmd, p.returncode, out, err)


def _answer(done: subprocess.CompletedProcess, stdout):
    if stdout is not None:
        return None
    lines = done.stdout.decode(errors="replace").strip().splitlines()
    return json.loads(lines[-1]) if lines else None


def machine() -> SSH:
    if not MACHINE.exists():
        raise SystemExit("no machine yet: run  python scripts/gpu_run.py connect \"<the ssh line from Vast.ai>\"")
    m = json.loads(MACHINE.read_text(encoding="utf-8"))
    return SSH(m["host"], m["port"], m["user"], Path(m.get("key", KEY)), m.get("python", "python3"))


def parse_ssh(line: str) -> dict:
    """'ssh -p 41234 root@ssh5.vast.ai -L 8080:localhost:8080' -> host, port, user."""
    port = re.search(r"-p\s+(\d+)", line)
    who = re.search(r"([\w.-]+)@([\w.-]+)", line)
    if not port or not who:
        raise SystemExit(f"could not read a port and user@host from: {line}")
    return {"host": who.group(2), "port": int(port.group(1)), "user": who.group(1)}


# ---------------------------------------------------------------- the code
def code_tar(repo: Path = ROOT, committed: bool = True) -> bytes:
    """The code as a tar, with a COMMIT file. committed=True: exactly HEAD, and refused if code is uncommitted."""
    git = ["git", "-C", str(repo)]
    commit = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    if committed:
        dirty = subprocess.run(git + ["status", "--porcelain", "--", "ultron", "scripts", "config"],
                               capture_output=True, text=True, check=True).stdout.strip()
        if dirty:
            raise SystemExit("commit the code first, so the run matches a commit:\n" + dirty)
        names = subprocess.run(git + ["ls-tree", "-r", "--name-only", "HEAD"], capture_output=True, text=True,
                               check=True).stdout.splitlines()
        read = lambda n: subprocess.run(git + ["show", f"HEAD:{n}"], capture_output=True, check=True).stdout
    else:
        names = subprocess.run(git + ["ls-files", "--cached", "--others", "--exclude-standard"], capture_output=True,
                               text=True, check=True).stdout.splitlines()
        read = lambda n: (repo / n).read_bytes()
        commit += "+uncommitted"
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for n in [*names, "COMMIT"]:
            if n != "COMMIT" and not (committed or (repo / n).is_file()):
                continue
            data = commit.encode() + b"\n" if n == "COMMIT" else read(n)
            info = tarfile.TarInfo(n)
            info.size, info.mtime = len(data), int(time.time())
            t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


# ---------------------------------------------------------------- data up, weights down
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


def byte_range(path: Path, start: int, length: int):
    with path.open("rb") as f:
        f.seek(start)
        while length > 0:
            b = f.read(min(CHUNK, length))
            if not b:
                return
            length -= len(b)
            yield b


def push_file(box, path: Path, rel: str, part: int = PART, log=print) -> dict:
    whole = sha256(path)
    there = box.remote(["hash", rel])
    if there["sha256"] == whole:
        log(f"  {path.name}: already there")
        return {"sent_parts": 0}
    size, n, sent = path.stat().st_size, max(1, math.ceil(path.stat().st_size / part)), 0
    for i in range(n):
        start, length = i * part, min(part, size - i * part)
        want, prel = sha256(path, start, length), f"{rel}.part{i:03d}"
        if box.remote(["hash", prel])["sha256"] == want:
            continue
        t = time.time()
        got = box.remote(["receive", prel], stdin=byte_range(path, start, length))
        if got["sha256"] != want:
            raise SystemExit(f"{prel} arrived changed; run push-data again")
        sent += 1
        log(f"  {path.name}: part {i + 1}/{n} sent, {length / 1e6 / max(time.time() - t, 1e-6):.0f} MB/s")
    done = box.remote(["join", rel, str(n), whole])
    log(f"  {path.name}: {done['size']:,} bytes, checked")
    return {"sent_parts": sent}


def push_data(box, local: Path, rel: str, part: int = PART, log=print) -> None:
    for f in sorted(p for p in local.iterdir() if p.is_file() and not p.name.startswith(".")):
        push_file(box, f, f"{rel}/{f.name}", part, log)


def fetch(box, out_dir: str, what: str, home: Path, log=print) -> Path:
    """Copy one checkpoint's weights home (not the optimizer state), checked against the trainer's fingerprint."""
    meta = json.loads(_bytes(box, f"{out_dir}/{what}/meta.json"))
    dest, tmp = home / what, home / f"{what}.incoming"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    (tmp / "meta.json").write_text(json.dumps({**meta, "resumable": False}, indent=2))
    (tmp / "config.json").write_bytes(_bytes(box, f"{out_dir}/{what}/config.json"))
    with (tmp / "model.pt").open("wb") as f:
        box.remote(["send", f"{out_dir}/{what}/model.pt"], stdout=f)
    if sha256(tmp / "model.pt") != meta["model_sha256"]:
        shutil.rmtree(tmp)
        raise SystemExit(f"{what} arrived changed; nothing was replaced")
    old = home / f"{what}.old"
    if old.exists():
        shutil.rmtree(old)
    if dest.exists():
        dest.rename(old)
    tmp.rename(dest)
    if old.exists():
        shutil.rmtree(old)
    log(f"  {what} at step {meta['step']:,} copied home to {dest}")
    return dest


def _bytes(box, rel: str) -> bytes:
    buf = io.BytesIO()
    box.remote(["send", rel], stdout=buf)
    return buf.getvalue()


def spent(m: dict) -> float:
    """Dollars so far: hours since connecting times the price the user gave. Bandwidth is not counted."""
    return round((time.time() - m["connected_at"]) / 3600 * m.get("price_per_hour", 0), 2)


# ---------------------------------------------------------------- command line
def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("connect")
    c.add_argument("ssh_line")
    c.add_argument("--price", type=float, required=True, help="dollars per hour, as rented")
    p = sub.add_parser("push-code")
    p.add_argument("--uncommitted", action="store_true", help="rehearsal only: the files as they are now")
    sub.add_parser("setup")
    sub.add_parser("info")
    d = sub.add_parser("push-data")
    d.add_argument("local")
    d.add_argument("remote")
    s = sub.add_parser("start")
    s.add_argument("kind", choices=["pretrain", "sft"])
    s.add_argument("config")
    for name in ("status", "stop"):
        sub.add_parser(name).add_argument("out_dir")
    f = sub.add_parser("fetch")
    f.add_argument("out_dir")
    f.add_argument("what", choices=["latest", "best"])
    w = sub.add_parser("watch")
    w.add_argument("out_dir")
    w.add_argument("--every", type=float, default=180, help="minutes between copies home")
    w.add_argument("--limit", type=float, default=100, help="dollars: at this, the run is asked to save and stop")
    a = ap.parse_args(argv)

    if a.cmd == "connect":
        m = {**parse_ssh(a.ssh_line), "key": str(KEY), "price_per_hour": a.price, "connected_at": time.time()}
        box = SSH(m["host"], m["port"], m["user"])
        print(box.shell("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && python3 -c "
                        "'import torch; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available())'"
                        ).stdout.decode().strip())
        MACHINE.parent.mkdir(parents=True, exist_ok=True)
        MACHINE.write_text(json.dumps(m, indent=2), encoding="utf-8")
        print(f"saved {MACHINE}")
        return
    box = machine()
    m = json.loads(MACHINE.read_text(encoding="utf-8"))
    home = DATA / "checkpoints"
    if a.cmd == "push-code":
        box.untar(code_tar(committed=not a.uncommitted))
        print(box.remote(["info"]))
    elif a.cmd in ("setup", "info"):
        print(json.dumps(box.remote([a.cmd]), indent=1))
    elif a.cmd == "push-data":
        push_data(box, Path(a.local), a.remote)
    elif a.cmd == "start":
        print(box.remote(["start", a.kind, a.config]))
    elif a.cmd == "status":
        st = box.remote(["status", a.out_dir])
        print("\n".join(st["console"]) or "(no log yet)")
        print(f"running: {st['running']}   GPU: {st['gpus']}   spent so far: about ${spent(m)}")
    elif a.cmd == "stop":
        print(box.remote(["stop", a.out_dir]))
    elif a.cmd == "fetch":
        fetch(box, a.out_dir, a.what, home / Path(a.out_dir).name)
    elif a.cmd == "watch":
        last = 0.0
        while True:
            st = box.remote(["status", a.out_dir])
            print(time.strftime("%H:%M"), (st["console"] or ["(no log yet)"])[-1], f"| about ${spent(m)} so far")
            if spent(m) >= a.limit:
                box.remote(["stop", a.out_dir])
                print(f"the spending limit of ${a.limit} is reached: the run was asked to save and stop")
                break
            if st["summary"] or not st["running"]:
                for what in ("latest", "best"):
                    try:
                        fetch(box, a.out_dir, what, home / Path(a.out_dir).name)
                    except SystemExit as e:
                        print(f"  {what}: {e}")
                print("finished" if st["summary"] else "not running (the machine may have been paused)")
                break
            if time.time() - last >= 60 * a.every:
                fetch(box, a.out_dir, "latest", home / Path(a.out_dir).name)
                last = time.time()
            time.sleep(300)


if __name__ == "__main__":
    main()
