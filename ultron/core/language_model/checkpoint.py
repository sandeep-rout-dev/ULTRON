"""Checkpoint saving, loading, resuming and backup.

A checkpoint is a directory:

    config.json          model architecture (ModelConfig)
    model.pt             weights (state dict, loaded with weights_only=True: no code execution)
    meta.json            step, metrics, tokenizer fingerprint, weight checksum, versions, time
    training_state.pt    optional: optimizer, scheduler, RNG states, data position (to resume)

Safety:
* Written to a temporary directory first, flushed to the disk, and renamed into
  place, so a crash or power loss mid-save never leaves a half-written checkpoint.
* The swap is two renames. If the power goes between them, or a file is damaged,
  recover_checkpoint() finds the newest intact copy; a run never starts over silently.
* The SHA-256 of model.pt is stored in meta.json and verified on load.
* The tokenizer fingerprint is stored, and loading with a different
  tokenizer is refused: same ids, different meanings would produce garbage.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import time
from pathlib import Path

import torch

from .config import ModelConfig
from .model import UltronLM

FORMAT_VERSION = 1


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _flush(path: Path) -> None:
    """Make Windows write the file out now. Otherwise a power cut soon after the rename can leave a
    file with the right name and nothing in it."""
    with path.open("rb+") as f:
        os.fsync(f.fileno())


def _patiently(action, seconds: float = 20.0):
    """Windows refuses to rename or delete a file while a virus scanner or another program has it open. That lasts
    a moment, so try again for a while instead of ending a run of many hours."""
    end = time.monotonic() + seconds
    while True:
        try:
            return action()
        except PermissionError:
            if time.monotonic() > end:
                raise
            time.sleep(0.2)


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             timeout=5, cwd=Path(__file__).resolve().parent)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def rng_state() -> dict:
    state = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state and torch.cuda.is_available():         # a run moved from a GPU to the CPU just skips it
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path: str | Path, model: UltronLM, tokenizer_fingerprint: str, step: int = 0,
                    metrics: dict | None = None, training_state: dict | None = None,
                    extra: dict | None = None) -> Path:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        _patiently(lambda: shutil.rmtree(tmp))
    _patiently(lambda: tmp.mkdir(parents=True))

    model.config.save(tmp / "config.json")
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(state, tmp / "model.pt")
    if training_state is not None:
        torch.save(training_state, tmp / "training_state.pt")
    meta = {
        "format_version": FORMAT_VERSION,
        "step": step,
        "metrics": metrics or {},
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "model_sha256": _sha256(tmp / "model.pt"),
        "training_state_sha256": _sha256(tmp / "training_state.pt") if training_state is not None else None,
        "num_params": model.num_params(),
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "git_commit": _git_commit(),
        "resumable": training_state is not None,
        **(extra or {}),
    }
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2))
    for f in tmp.iterdir():
        _flush(f)

    old = path.with_name(path.name + ".old")
    if path.exists():
        if old.exists():
            _patiently(lambda: shutil.rmtree(old))
        _patiently(lambda: path.rename(old))
    _patiently(lambda: tmp.rename(path))
    if old.exists():
        try:
            _patiently(lambda: shutil.rmtree(old), seconds=5)
        except PermissionError:
            pass                                               # the new one is in place; the next save removes this
    return path


def set_aside(path: str | Path, log=lambda *_: None) -> None:
    """Starting over on purpose (--fresh): move what is there out of the way. Left in place, the old run's higher
    step would win in recover_checkpoint() and bring the old run back."""
    path = Path(path)
    for p in (path, path.with_name(path.name + ".tmp"), path.with_name(path.name + ".old")):
        if p.exists():
            dest = p.with_name(f"{p.name}.before-fresh-{time.strftime('%Y%m%d-%H%M%S')}")
            p.rename(dest)
            log(f"kept the earlier run's '{p.name}' as '{dest.name}'")


def read_meta(path: str | Path) -> dict:
    return json.loads((Path(path) / "meta.json").read_text())


def _intact(path: Path) -> bool:
    """Is every file there and unchanged since it was saved? meta.json is written last, so without it the
    save never finished."""
    try:
        meta = read_meta(path)
        if _sha256(path / "model.pt") != meta["model_sha256"]:
            return False
        if meta.get("resumable"):
            want = meta.get("training_state_sha256")          # not recorded before 2026-12-15
            if want is None:
                load_training_state(path)
            elif _sha256(path / "training_state.pt") != want:
                return False
        ModelConfig.load(path / "config.json")
        return True
    except Exception:                                          # missing, half-written or unreadable
        return False


def recover_checkpoint(path: str | Path, log=lambda *_: None) -> Path | None:
    """Put the newest intact copy of a checkpoint in its place, whatever moment of a save was cut short.

    None if nothing was ever saved here. Raises if something was saved but no copy is intact: starting over
    would throw the run away, so that is the user's decision (--fresh), never this function's."""
    path = Path(path)
    tmp, old = path.with_name(path.name + ".tmp"), path.with_name(path.name + ".old")
    there = [p for p in (path, tmp, old) if p.exists()]
    good = [p for p in there if _intact(p)]
    if not good:
        if path.exists() or old.exists():                      # a lone half-written .tmp is a first save cut short
            raise ValueError(f"there are checkpoints in {path.parent}, but none of them is intact")
        return None
    best = max(good, key=lambda p: (read_meta(p)["step"], p == path))
    if best != path:
        if path in good:                                       # fine, only older: the normal next step of a save
            if old.exists():
                shutil.rmtree(old)
            path.rename(old)
        elif path.exists():
            path.rename(path.with_name(f"{path.name}.damaged-{time.strftime('%Y%m%d-%H%M%S')}"))
        log(f"recovered '{path.name}' from '{best.name}' (step {read_meta(best)['step']})")
        best.rename(path)
    return path


def load_model(path: str | Path, device="cpu", expected_tokenizer_fingerprint: str | None = None,
               verify_checksum: bool = True) -> tuple[UltronLM, dict]:
    path = Path(path)
    meta = read_meta(path)
    if meta.get("format_version", 0) > FORMAT_VERSION:
        raise ValueError(f"checkpoint format v{meta['format_version']} is newer than this code")
    if expected_tokenizer_fingerprint and meta["tokenizer_fingerprint"] != expected_tokenizer_fingerprint:
        raise ValueError(f"tokenizer mismatch: checkpoint was trained with {meta['tokenizer_fingerprint']}, "
                         f"but {expected_tokenizer_fingerprint} was given")
    if verify_checksum and _sha256(path / "model.pt") != meta["model_sha256"]:
        raise ValueError(f"{path / 'model.pt'} is corrupted (checksum mismatch)")
    model = UltronLM(ModelConfig.load(path / "config.json"))
    state = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device), meta


def load_training_state(path: str | Path) -> dict | None:
    p = Path(path) / "training_state.pt"
    # weights_only=False is needed for Python RNG state; only ever load checkpoints you created.
    return torch.load(p, map_location="cpu", weights_only=False) if p.exists() else None


def backup_checkpoint(path: str | Path, backup_root: str | Path) -> Path:
    """Copy a checkpoint to the backup area with a timestamp, then verify the copy."""
    path, backup_root = Path(path), Path(backup_root)
    dest = backup_root / f"{path.name}-{time.strftime('%Y%m%d-%H%M%S')}"
    shutil.copytree(path, dest)
    if _sha256(dest / "model.pt") != read_meta(path)["model_sha256"]:
        raise IOError(f"backup at {dest} failed verification")
    return dest
