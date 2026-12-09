"""Score long-term memory (Phase 8 gate): the frozen test, then real end-to-end use.

  python scripts/evaluate_memory.py --checkpoint C:/ULTRON_DATA/checkpoints/micro_chat_v4/best --out result.json

End to end: ULTRON is told something in one conversation, the conversation ends,
and it is asked in a new one, using a real (temporary) memory file throughout.
"""
import argparse
import json
import random
import sys
import time
from functools import partial
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.generate import find_tokenizer  # noqa: E402
from ultron.agents.tools import TOOLS, run_tool  # noqa: E402
from ultron.core.inference import GenerationConfig  # noqa: E402
from ultron.core.inference.chat import ChatSession, take_turn  # noqa: E402
from ultron.core.language_model import load_model, read_meta  # noqa: E402
from ultron.memory import MemoryStore, recall, remember_tool  # noqa: E402
from ultron.training.instruction_tuning import memory_tasks  # noqa: E402
from ultron.training.instruction_tuning import tasks as T  # noqa: E402

TEST = ROOT / "config" / "eval" / "memory_test_v1.json"


def same_calls(got: list[str], want: list[str]) -> bool:
    def norm(c):
        return c.lower().rstrip(" .")
    return sorted(map(norm, got)) == sorted(map(norm, want))


def fresh_tools():
    """A remember tool that keeps nothing from one question to the next."""
    return partial(run_tool, tools={**TOOLS, "remember": remember_tool(MemoryStore(":memory:"))})


def end_to_end(model, tok, cfg, n: int, seed: int = 5) -> list[dict]:
    rng, out = random.Random(seed), []
    for i in range(n):
        store = MemoryStore(":memory:")
        s = ChatSession(model, tok, cfg, partial(run_tool, tools={**TOOLS, "remember": remember_tool(store)}),
                        lambda text: [m.text for m in recall(store, text)])
        things = memory_tasks.several(rng, "test", 3)
        for t in things:
            list(s.send(t["tell"]))
        saved = [m.text for m in store.all()]
        s.reset()
        t = things[0]
        list(s.send(t["ask"]))
        reply = s.messages[-1]["content"]
        out.append({"told": [x["tell"] for x in things], "saved": saved, "asked": t["ask"], "output": reply,
                    "correct": t["value"].lower() in reply.lower() and "haven't told" not in reply})
        store.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--end-to-end", type=int, default=60)
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    sys.stdout.reconfigure(encoding="utf-8")
    ck = Path(args.checkpoint)
    tok = find_tokenizer(ck, None)
    model, _ = load_model(ck, expected_tokenizer_fingerprint=tok.fingerprint)
    cfg = GenerationConfig(max_new_tokens=100, temperature=0, repetition_penalty=1.0)
    tasks, answers = {}, []
    for ex in T.load_test(TEST):
        new = [m for m in take_turn(model, tok, ex.messages, cfg, fresh_tools()) if isinstance(m, dict)]
        calls, reply = [m["content"] for m in new if m["role"] == "tool_call"], new[-1]["content"]
        if "calls" in ex.expect and ex.expect["calls"]:
            ok = same_calls(calls, ex.expect["calls"])   # what matters is what was saved
        else:
            ok = T.check(ex, reply) and not ("calls" in ex.expect and calls)
        t = tasks.setdefault(ex.task, {"correct": 0, "total": 0})
        t["correct"] += ok
        t["total"] += 1
        answers.append({"task": ex.task, "messages": ex.messages, "expect": ex.expect, "calls": calls, "output": reply,
                        "correct": ok})
    for k, t in tasks.items():
        print(f"{k:<24} {t['correct']:>3}/{t['total']}")
    c, n = (sum(t[k] for t in tasks.values()) for k in ("correct", "total"))
    total = {"correct": c, "total": n, "percent": round(100 * c / n, 1)}
    print("TOTAL", total)
    e2e = end_to_end(model, tok, cfg, args.end_to_end)
    score = f"{sum(x['correct'] for x in e2e)}/{len(e2e)}"
    print("END TO END", score)
    Path(args.out).write_text(json.dumps({
        "checkpoint": str(ck), "model_sha256": read_meta(ck)["model_sha256"], "evaluated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total": total, "end_to_end_score": score, "tasks": tasks, "answers": answers, "end_to_end": e2e},
        indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
