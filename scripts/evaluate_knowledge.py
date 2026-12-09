"""Score ULTRON on general-knowledge questions (config/eval/knowledge_test_v1.json).

  python scripts/evaluate_knowledge.py --checkpoint C:/ULTRON_DATA/checkpoints/micro_chat_v6/best --out result.json
  python scripts/evaluate_knowledge.py --lookup-only --out result.json      # the search alone, no model

A reply is right if it contains one of the answer words (case ignored). ULTRON gets the
real toolbox, with the encyclopedia, in a throwaway folder.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.knowledge import encyclopedia  # noqa: E402
from ultron.paths import ENCYCLOPEDIA  # noqa: E402

TEST = ROOT / "config" / "eval" / "knowledge_test_v1.json"


def right(expect: dict, text: str) -> bool:
    low = text.lower()
    return any(a.lower() in low for a in expect["any"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lookup-only", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--test", default=str(TEST), help="knowledge_test_v1.json (default) or knowledge_test_v2.json")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    book = encyclopedia()
    if book is None:
        sys.exit(f"no encyclopedia at {ENCYCLOPEDIA}; run scripts/build_encyclopedia.py")
    test = Path(args.test)
    items = json.loads(test.read_text(encoding="utf-8"))
    if args.lookup_only:
        def ask(q):
            try:
                return book.lookup(q), [f"lookup: {q}"]
            except Exception as e:
                return f"error: {e}", []
        meta = {"mode": "lookup only"}
    else:
        import torch

        from scripts.generate import find_tokenizer
        from ultron.agents.toolbox import toolbox
        from ultron.agents.tools.files import Files
        from ultron.agents.tools.todo import ToDo
        from ultron.core.inference import GenerationConfig
        from ultron.core.inference.chat import take_turn
        from ultron.core.language_model import load_model, read_meta
        from ultron.memory import MemoryStore
        from ultron.agents.tools.computer import open_app
        from ultron.security.audit import AuditLog
        torch.set_num_threads(args.threads)
        ck = Path(args.checkpoint)
        tok = find_tokenizer(ck, None)
        model, _ = load_model(ck, expected_tokenizer_fingerprint=tok.fingerprint)
        cfg = GenerationConfig(max_new_tokens=100, temperature=0, repetition_penalty=1.0)
        meta = {"mode": "model", "checkpoint": str(ck), "model_sha256": read_meta(ck)["model_sha256"]}

        def ask(q):
            with tempfile.TemporaryDirectory() as tmp:
                box = toolbox(MemoryStore(":memory:"), Files(Path(tmp) / "files"), ToDo(":memory:"),
                              AuditLog(Path(tmp) / "log.jsonl"), book=book)
                box.tools["open_app"] = lambda t: open_app(t, lambda target: None, lambda: {})   # scoring opens nothing
                new = [m for m in take_turn(model, tok, [{"role": "user", "content": q}], cfg, box) if isinstance(m, dict)]
            return new[-1]["content"], [m["content"] for m in new if m["role"] == "tool_call"]
    tasks, answers = {}, []
    for it in items:
        q = it["messages"][-1]["content"]
        reply, calls = ask(q)
        ok = right(it["expect"], reply)
        t = tasks.setdefault(it["task"], {"correct": 0, "looked_up": 0, "total": 0})
        t["correct"] += ok
        t["looked_up"] += any(c.startswith("lookup") for c in calls)
        t["total"] += 1
        answers.append({"task": it["task"], "question": q, "expect": it["expect"], "calls": calls, "output": reply, "correct": ok})
    for k, t in tasks.items():
        print(f"{k:<20} {t['correct']:>3}/{t['total']}   looked up: {t['looked_up']}")
    total = {"correct": sum(t["correct"] for t in tasks.values()), "total": len(items)}
    total["percent"] = round(100 * total["correct"] / total["total"], 1)
    print("TOTAL", total)
    Path(args.out).write_text(json.dumps({**meta, "test": test.name, "evaluated": time.strftime("%Y-%m-%d %H:%M:%S"),
                                          "total": total, "tasks": tasks, "answers": answers}, indent=1, ensure_ascii=False),
                              encoding="utf-8")


if __name__ == "__main__":
    main()
