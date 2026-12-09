"""Score reasoning on the frozen test and on GSM8K (Phase 7 gate).

  python scripts/evaluate_reasoning.py --checkpoint C:/ULTRON_DATA/checkpoints/micro_chat_v3/best --out result.json
  ... --no-tools     the same model without its calculator
  ... --gsm8k        GSM8K's 1,319 school maths questions instead
  ... --svamp        SVAMP's 1,000 one-step word problems instead (written by other people)

Answers are greedy, so the score is the same every time. Code ULTRON writes is
compared with the expected program and never run.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.generate import find_tokenizer  # noqa: E402
from ultron.agents.tools import run_tool  # noqa: E402
from ultron.core.inference import GenerationConfig  # noqa: E402
from ultron.core.inference.chat import take_turn  # noqa: E402
from ultron.core.language_model import load_model, read_meta  # noqa: E402
from ultron.training.instruction_tuning.tasks import Example, check, load_test, user  # noqa: E402

TEST = ROOT / "config" / "eval" / "reasoning_test_v1.json"
GSM8K = Path("C:/ULTRON_DATA/datasets/gsm8k/test.jsonl")


def gsm8k_examples(path: Path = GSM8K) -> list[Example]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        out.append(Example("gsm8k", user(r["question"]), "", {"number": float(r["answer"].split("####")[1].replace(",", ""))}))
    return out


SVAMP = Path("C:/ULTRON_DATA/datasets/svamp/SVAMP.json")


def svamp_examples(path: Path = SVAMP) -> list[Example]:
    out = []
    for r in json.loads(path.read_text(encoding="utf-8")):
        body, q = r["Body"].strip(), r["Question"].strip()
        text = f"{body} {q}" if body.endswith((".", "?", "!")) else f"{body}, {q[:1].lower()}{q[1:]}"
        kind = r["Type"].replace("Divison", "Division")
        out.append(Example(f"svamp {kind.lower()}", user(text.replace("$ ", "$")), "", {"number": float(r["Answer"])}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", default=str(TEST))
    ap.add_argument("--gsm8k", action="store_true")
    ap.add_argument("--svamp", action="store_true")
    ap.add_argument("--no-tools", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    sys.stdout.reconfigure(encoding="utf-8")
    ck = Path(args.checkpoint)
    tok = find_tokenizer(ck, None)
    model, _ = load_model(ck, expected_tokenizer_fingerprint=tok.fingerprint)
    cfg = GenerationConfig(max_new_tokens=100, temperature=0, repetition_penalty=1.0)
    examples = gsm8k_examples() if args.gsm8k else svamp_examples() if args.svamp else load_test(args.test)
    tasks, answers = {}, []
    for ex in examples:
        new = [m for m in take_turn(model, tok, ex.messages, cfg, None if args.no_tools else run_tool) if isinstance(m, dict)]
        ok = check(ex, new[-1]["content"])
        t = tasks.setdefault(ex.task, {"correct": 0, "total": 0, "used_tool": 0})
        t["correct"] += ok
        t["total"] += 1
        t["used_tool"] += len(new) > 1
        answers.append({"task": ex.task, "question": ex.messages[-1]["content"], "expect": ex.expect, "correct": ok,
                        "steps": [m["content"] for m in new[:-1]], "output": new[-1]["content"]})
    c, n = (sum(t[k] for t in tasks.values()) for k in ("correct", "total"))
    for k, t in tasks.items():
        print(f"{k:<24} {t['correct']:>4}/{t['total']}   used a tool: {t['used_tool']}")
    total = {"correct": c, "total": n, "percent": round(100 * c / n, 1)}
    print("TOTAL", total)
    res = {"checkpoint": str(ck), "model_sha256": read_meta(ck)["model_sha256"], "test": "gsm8k" if args.gsm8k else "svamp" if args.svamp else args.test,
           "tools": not args.no_tools, "evaluated": time.strftime("%Y-%m-%d %H:%M:%S"), "total": total, "tasks": tasks,
           "answers": answers}
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
