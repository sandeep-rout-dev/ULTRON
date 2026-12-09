"""Score instruction following on ULTRON's fixed test set (Phase 6 gate).

  python scripts/evaluate_chat.py --checkpoint C:/ULTRON_DATA/checkpoints/micro_chat_v3/best \
      --test config/eval/chat_test_v2.json --out result.json

--plain is for a model that has never seen the chat markers: it gets the same
questions as ordinary text ("User: ... Assistant:"), the fairest way to ask it.
Answers are greedy, so the score is the same every time.
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.generate import find_tokenizer  # noqa: E402
from ultron.agents.tools import run_tool  # noqa: E402
from ultron.core.inference import GenerationConfig, generate_tokens  # noqa: E402
from ultron.core.inference.chat import take_turn  # noqa: E402
from ultron.core.language_model import load_model, read_meta  # noqa: E402
from ultron.training.instruction_tuning.sources import dolly_conversations  # noqa: E402
from ultron.training.instruction_tuning.tasks import check, load_test, test_examples, use_trained_phrasings  # noqa: E402
from ultron.training.preprocessing.shards import split_of  # noqa: E402

FACT_QUESTIONS = [("What is the capital of France?", "paris"), ("What is the capital of Japan?", "tokyo"),
                  ("What is the largest planet in the Solar System?", "jupiter"),
                  ("What is water made of?", "hydrogen"), ("What does the Earth orbit?", "sun"),
                  ("Who was the first president of the United States?", "washington"),
                  ("Who wrote Romeo and Juliet?", "shakespeare"), ("When did World War II end?", "1945")]


def is_looping(text: str) -> bool:
    """The same run of 5 words three times or more."""
    w = text.lower().split()
    c = Counter(tuple(w[i:i + 5]) for i in range(len(w) - 4))
    return bool(c) and max(c.values()) >= 3


def answer(model, tok, messages, plain: bool, max_new: int) -> tuple[str, bool, list[str]]:
    """-> (reply, did the model finish it itself, tools it used)"""
    stops = tuple(tok.special_to_id.values())
    cfg = GenerationConfig(max_new_tokens=max_new, temperature=0, repetition_penalty=1.0, stop_ids=stops)
    if not plain:
        new = [m for m in take_turn(model, tok, messages, cfg, run_tool) if isinstance(m, dict)]
        return new[-1]["content"], new[-1]["finished"], [m["content"] for m in new if m["role"] == "tool_call"]
    text = "".join(f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}\n" for m in messages)
    ids = tok.encode(text + "Assistant:", add_bos=True)[-(model.config.max_seq_len - max_new):]
    out = list(generate_tokens(model, ids, cfg))
    ended = bool(out) and out[-1] in stops
    text = tok.decode([t for t in out if t not in stops])
    if "\nUser:" in text:
        text, ended = text.split("\nUser:")[0], True
    return text.strip(), ended, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--test", help="frozen test file from config/eval")
    ap.add_argument("--plain", action="store_true")
    ap.add_argument("--trained-phrasing", action="store_true", help="unseen content, but worded as in training")
    ap.add_argument("--per-task", type=int, default=30, help="with --trained-phrasing")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    sys.stdout.reconfigure(encoding="utf-8")
    if bool(args.test) == args.trained_phrasing:
        ap.error("give either --test or --trained-phrasing")
    if args.trained_phrasing:
        use_trained_phrasings()
    examples = load_test(args.test) if args.test else test_examples(args.per_task)
    ck = Path(args.checkpoint)
    tok = find_tokenizer(ck, None)
    model, _ = load_model(ck, expected_tokenizer_fingerprint=tok.fingerprint)
    res = {"checkpoint": str(ck), "model_sha256": read_meta(ck)["model_sha256"], "prompt": "plain" if args.plain else "chat",
           "test": args.test or "trained phrasing", "evaluated": time.strftime("%Y-%m-%d %H:%M:%S"), "tasks": {}, "answers": []}

    for ex in examples:
        out, ended, used = answer(model, tok, ex.messages, args.plain, 250 if ex.task.startswith("story") else 60)
        ok = check(ex, out)
        t = res["tasks"].setdefault(ex.task, {"correct": 0, "total": 0})
        t["correct"] += ok
        t["total"] += 1
        res["answers"].append({"task": ex.task, "question": [m["content"] for m in ex.messages], "output": out,
                               "tools": used, "finished": ended, "correct": ok})
    for k, v in res["tasks"].items():
        print(f"{k:<22} {v['correct']:>3}/{v['total']}", flush=True)
    c, n = (sum(v[k] for v in res["tasks"].values()) for k in ("correct", "total"))
    res["total"] = {"correct": c, "total": n, "percent": round(100 * c / n, 1)}
    print("TOTAL", res["total"])

    res["facts"] = []
    for q, a in FACT_QUESTIONS:
        out, *_ = answer(model, tok, [{"role": "user", "content": q}], args.plain, 60)
        res["facts"].append({"question": q, "output": out, "correct": a in out.lower()})
        print(f"{'OK ' if a in out.lower() else 'BAD'} {q} -> {out[:100]!r}")
    res["facts_score"] = f"{sum(f['correct'] for f in res['facts'])}/{len(res['facts'])}"

    # Real questions people wrote (held out from training): does the model at least answer properly?
    held = [c for c in dolly_conversations(Path("C:/ULTRON_DATA/datasets"), Counter())
            if split_of(c[0]["content"], 30) == "val" and len(c[0]["content"]) < 400][:40]
    res["open"], finished, looping = [], 0, 0
    for c in held:
        out, ended, _ = answer(model, tok, c[:1], args.plain, 200)
        finished += ended
        looping += is_looping(out)
        res["open"].append({"question": c[0]["content"], "output": out, "finished": ended, "looping": is_looping(out)})
    res["open_summary"] = {"questions": len(held), "finished": finished, "looping": looping}
    print("open questions:", res["open_summary"])
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
