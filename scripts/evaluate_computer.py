"""Score ULTRON at looking after the computer (Phase 13 gate).

  python scripts/evaluate_computer.py --checkpoint C:/ULTRON_DATA/checkpoints/micro_chat_v7/best --out result.json

Every command runs through the real toolbox and the real tools on a stand-in computer
(ultron/training/instruction_tuning/computer_world.py): the permission questions, refusals and
error-reading are real; programs, windows, winget, services and project runs are stand-ins.
Nothing on this computer is opened, installed, typed into or changed.

  tool     the right tools were chosen, in order
  calls    ... and given the right things
  success  ... and the reply says so: the command was done from start to finish
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_agent import score  # noqa: E402
from scripts.generate import find_tokenizer  # noqa: E402
from ultron.core.inference import GenerationConfig  # noqa: E402
from ultron.core.inference.chat import take_turn  # noqa: E402
from ultron.core.language_model import load_model, read_meta  # noqa: E402
from ultron.training.instruction_tuning import tasks as T  # noqa: E402
from ultron.training.instruction_tuning.computer_world import world  # noqa: E402

TEST = ROOT / "config" / "eval" / "computer_test_v1.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--test", default=str(TEST), help="another frozen test of the same kind, such as config/eval/web_test_v1.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    sys.stdout.reconfigure(encoding="utf-8")
    ck = Path(args.checkpoint)
    tok = find_tokenizer(ck, None)
    model, _ = load_model(ck, expected_tokenizer_fingerprint=tok.fingerprint)
    cfg = GenerationConfig(max_new_tokens=100, temperature=0, repetition_penalty=1.0)
    tasks, answers = {}, []
    for ex in T.load_test(Path(args.test)):
        with tempfile.TemporaryDirectory() as tmp:
            box, effects = world(ex.expect["setup"], Path(tmp))
            try:
                new = [m for m in take_turn(model, tok, ex.messages, cfg, box) if isinstance(m, dict)]
                error = ""
            except Exception as e:                       # counts as wrong
                new, error = [{"role": "assistant", "content": ""}], repr(e)
        calls, reply = [m["content"] for m in new if m["role"] == "tool_call"], new[-1]["content"]
        got = score(ex.expect, calls, reply)
        t = tasks.setdefault(ex.task, {"tool": 0, "calls": 0, "success": 0, "total": 0})
        for k, v in got.items():
            t[k] += v
        t["total"] += 1
        answers.append({"task": ex.task, "question": ex.messages[-1]["content"], "expect": ex.expect,
                        "steps": [m["content"] for m in new[:-1]], "output": reply, "error": error, **got})
    print(f"{'':<26} tool  calls  success")
    for k, t in tasks.items():
        print(f"{k:<26} {t['tool']:>4}  {t['calls']:>5}  {t['success']:>7}  of {t['total']}")
    total = {k: sum(t[k] for t in tasks.values()) for k in ("tool", "calls", "success", "total")}
    total["percent"] = round(100 * total["success"] / total["total"], 1)
    print("TOTAL", total)
    Path(args.out).write_text(json.dumps({"checkpoint": str(ck), "model_sha256": read_meta(ck)["model_sha256"],
                                          "evaluated": time.strftime("%Y-%m-%d %H:%M:%S"), "total": total, "tasks": tasks,
                                          "answers": answers}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
