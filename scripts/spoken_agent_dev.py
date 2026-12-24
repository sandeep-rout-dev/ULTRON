"""Where spoken requests are lost: agent *practice* requests (never the frozen test), said by a Windows voice, written
down by ULTRON's speech model with the names on the computer as hints, tidied, and run with the chat model in use,
both as typed and as heard. A request right typed but wrong heard was lost in the hearing.

  python scripts/spoken_agent_dev.py --voice "Microsoft David" --per 12 --sample 8 --out spoken_dev.json

--per requests of each kind; --sample picks which (use a new number to get requests no rule was made on).
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts.evaluate_agent import names_in, score, spoken, world  # noqa: E402
from scripts.generate import find_tokenizer  # noqa: E402
from ultron.core.inference import GenerationConfig  # noqa: E402
from ultron.core.inference.chat import take_turn  # noqa: E402
from ultron.core.language_model import load_model  # noqa: E402
from ultron.paths import CHAT_MODEL  # noqa: E402
from ultron.training.instruction_tuning import agent_tasks  # noqa: E402


def pick(per: int, sample: int) -> list:
    by: dict[str, list] = {}
    for e in itertools.islice(agent_tasks.train_examples(seed=31), 60000):
        by.setdefault(e.task, []).append(e)
    rng, out = random.Random(sample), []
    for _, es in sorted(by.items()):
        seen = set()
        for e in rng.sample(es, len(es)):
            q = e.messages[-1]["content"]
            if q not in seen:
                seen.add(q)
                out.append(e)
            if len(seen) >= per:
                break
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--voice", default="Microsoft David")
    ap.add_argument("--per", type=int, default=12)
    ap.add_argument("--sample", type=int, default=8)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    sys.stdout.reconfigure(encoding="utf-8")
    examples = pick(args.per, args.sample)
    heard = spoken(examples, args.voice, names=True)
    tok = find_tokenizer(CHAT_MODEL, None)
    model, _ = load_model(CHAT_MODEL, expected_tokenizer_fingerprint=tok.fingerprint)
    cfg = GenerationConfig(max_new_tokens=100, temperature=0, repetition_penalty=1.0)

    def run(e, text: str) -> tuple[list[str], bool]:
        msgs = [*e.messages[:-1], {**e.messages[-1], "content": text}]
        with tempfile.TemporaryDirectory() as tmp:
            box = world(e.expect["setup"], Path(tmp))
            try:
                new = [m for m in take_turn(model, tok, msgs, cfg, box) if isinstance(m, dict)]
            except Exception:                                    # counts as wrong
                new = [{"role": "assistant", "content": ""}]
        calls = [m["content"] for m in new if m["role"] == "tool_call"]
        return calls, score(e.expect, calls, new[-1]["content"])["success"]

    rows = []
    for e in examples:
        typed = e.messages[-1]["content"]
        h = heard[typed, tuple(names_in(e.expect["setup"]))]
        _, ok_typed = run(e, typed)
        calls, ok_heard = (_, ok_typed) if h == typed else run(e, h)
        rows.append({"task": e.task, "typed": typed, "heard": h, "typed_ok": ok_typed, "heard_ok": ok_heard,
                     "want": e.expect["calls"], "heard_calls": calls})
    Path(args.out).write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    lost = [r for r in rows if r["typed_ok"] and not r["heard_ok"]]
    print(f"{args.voice}: {len(rows)} requests, right typed {sum(r['typed_ok'] for r in rows)}, "
          f"right heard {sum(r['heard_ok'] for r in rows)}, lost in hearing {len(lost)}")
    for r in lost:
        print(f"  [{r['task']}] typed: {r['typed']}\n      heard: {r['heard']}")


if __name__ == "__main__":
    main()
