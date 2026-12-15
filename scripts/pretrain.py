"""Pretrain an ULTRON model from a YAML config.

  python scripts/pretrain.py config/train/micro_v1.yaml            (resumes automatically if 'latest' exists)
  python scripts/pretrain.py config/train/micro_v1.yaml --fresh    (ignore existing checkpoints)

Stop cleanly at any time: create a file named STOP in the run's out_dir, or press Ctrl+C.
"""
import argparse
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.core.tokenizer import UltronTokenizer  # noqa: E402
from ultron.training.trainer.trainer import TrainConfig, Trainer  # noqa: E402


def disable_power_throttling() -> str:
    """Opt this process out of Windows power throttling (EcoQoS).

    Windows 11 may run background processes on slower, power-saving settings
    when the user is away. That is right for a browser tab, wrong for a
    training run the user started on purpose. This affects only this process
    and ends when it exits; no system setting is changed and no admin rights are needed.
    """
    if sys.platform != "win32":
        return "not Windows"
    import ctypes
    from ctypes import wintypes

    class PowerThrottlingState(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    process_power_throttling = 4          # PROCESS_INFORMATION_CLASS.ProcessPowerThrottling
    execution_speed = 0x1                 # PROCESS_POWER_THROTTLING_EXECUTION_SPEED
    state = PowerThrottlingState(1, execution_speed, 0)   # control speed throttling, state = off
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # Explicit types: without them ctypes truncates the 64-bit pseudo-handle (-1) to 32 bits
    # and Windows rejects it with error 6 (invalid handle).
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    k32.SetProcessInformation.restype = wintypes.BOOL
    ok = k32.SetProcessInformation(k32.GetCurrentProcess(), process_power_throttling,
                                   ctypes.byref(state), ctypes.sizeof(state))
    return "disabled" if ok else f"failed (error {ctypes.get_last_error()})"


def hold_run(out_dir):
    """Allow one training per folder: two would overwrite each other's checkpoints. Windows releases the
    lock by itself when the process ends, however it ends, so it can never be left behind."""
    f = open(Path(out_dir) / "run.lock", "a+")
    try:
        if sys.platform == "win32":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise SystemExit(f"already training in {out_dir}; not starting a second copy") from None
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8-sig"))  # tolerate a BOM (Notepad, PowerShell)
    tok = UltronTokenizer.load(ROOT / raw.pop("tokenizer"))
    cfg = TrainConfig.from_dict(raw)
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    lock = hold_run(cfg.out_dir)                # noqa: F841  (held until this process ends)
    log_fh = (Path(cfg.out_dir) / "console.log").open("a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_fh.write(line + "\n")
        log_fh.flush()

    log(f"Windows power throttling for this process: {disable_power_throttling()}")
    summary = Trainer(cfg, tok, resume=not args.fresh, log=log).run()
    log(f"summary: {summary}")


if __name__ == "__main__":
    main()
