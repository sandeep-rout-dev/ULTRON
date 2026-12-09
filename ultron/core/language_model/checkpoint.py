"""Checkpoint saving, loading, resuming and backup.

A checkpoint is a directory:

    config.json          model architecture (ModelConfig)
    model.pt             weights (state dict, loaded with weights_only=True: no code execution)
    meta.json            step, metrics, tokenizer fingerprint, weight checksum, versions, time
    training_state.pt    optional: optimizer, scheduler, RNG states, data position (to resume)

Safety:
* Written to a temporary directory first and renamed into place, so a crash
  or power loss mid-save never leaves a half-written checkpoint.
* The SHA-256 of model.pt is stored in meta.json and verified on load.
* The tokenizer fingerprint is stored, and loading with a different
  tokenizer is refused: same ids, different meanings would produce garbage.
"""
from __future__ import annotations

import hashlib
import json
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


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             timeout=5, cwd=Path(__file__).resolve().parent)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def rng_state() -> dict:
    return {"python": random.getstate(), "torch": torch.get_rng_state()}


def set_rng_state(state: dict):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])


def save_checkpoint(path: str | Path, model: UltronLM, tokenizer_fingerprint: str, step: int = 0,
                    metrics: dict | None = None, training_state: dict | None = None,
                    extra: dict | None = None) -> Path:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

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
        "num_params": model.num_params(),
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "git_commit": _git_commit(),
        "resumable": training_state is not None,
        **(extra or {}),
    }
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2))

    old = path.with_name(path.name + ".old")
    if path.exists():
        if old.exists():
            shutil.rmtree(old)
        path.rename(old)
    tmp.rename(path)
    if old.exists():
        shutil.rmtree(old)
    return path


def read_meta(path: str | Path) -> dict:
    return json.loads((Path(path) / "meta.json").read_text())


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
