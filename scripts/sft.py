"""Instruction-tune a pretrained ULTRON model from a YAML config.

  python scripts/sft.py config/train/micro_chat_v1.yaml            (resumes automatically)
  python scripts/sft.py config/train/micro_chat_v1.yaml --fresh

Stop cleanly: create a file named STOP in the run's out_dir, or press Ctrl+C.
"""
import argparse
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.pretrain import disable_power_throttling, hold_run  # noqa: E402
from ultron.core.tokenizer import UltronTokenizer  # noqa: E402
from ultron.training.instruction_tuning.sft import SFTConfig, SFTTrainer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8-sig"))
    tok = UltronTokenizer.load(ROOT / raw.pop("tokenizer"))
    cfg = SFTConfig(**raw)
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    lock = hold_run(cfg.out_dir)                # noqa: F841  (held until this process ends)
    log_fh = (Path(cfg.out_dir) / "console.log").open("a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_fh.write(line + "\n")
        log_fh.flush()

    log(f"Windows power throttling for this process: {disable_power_throttling()}")
    log(f"summary: {SFTTrainer(cfg, tok, resume=not args.fresh, log=log).run()}")


if __name__ == "__main__":
    main()
