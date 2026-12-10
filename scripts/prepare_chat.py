"""Build the instruction-tuning dataset (run once; about a minute).

  python scripts/prepare_chat.py --out C:/ULTRON_DATA/shards/chat_v3

Outputs: train.npz, val_<source>.npz, data_report.json, preview.txt
"""
import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.core.inference.chat import render_chat  # noqa: E402
from ultron.core.tokenizer import UltronTokenizer  # noqa: E402
from ultron.intelligence.reasoning import tasks as reasoning  # noqa: E402
from ultron.training.instruction_tuning import agent_tasks, computer_tasks, knowledge_tasks, memory_tasks, sources, tasks  # noqa: E402
from ultron.training.instruction_tuning.data import ChatWriter  # noqa: E402
from ultron.training.preprocessing.shards import split_of  # noqa: E402

DATA_ROOT = Path("C:/ULTRON_DATA/datasets")


def split(convs, val_permille=30):
    """Deterministic split by the conversation's first question."""
    for c in convs:
        yield split_of(c[0]["content"], val_permille), c


def split_own(examples, val_permille=20, memory_rng=None):
    """With memory_rng, some requests come with memories that have nothing to do with them."""
    for ex in examples:
        conv = ex.conversation()
        if memory_rng and ex.task not in ("memory", "unknown") and memory_rng.random() < 0.3:
            conv = memory_tasks.some_memory(memory_rng) + conv
        yield split_of(json.dumps(conv), val_permille), conv


def in_conversation(conv, rng, fits, memory=False):
    """Sometimes put other requests before or after a real one, so that questions and
    stories are also learned in the middle of a conversation."""
    if rng.random() < 0.3:
        longer = tasks.small_talk(rng, rng.randint(1, 2)) + conv
        conv = longer if fits(longer) else conv
    if rng.random() < 0.3:
        longer = conv + tasks.small_talk(rng, 1)
        conv = longer if fits(longer) else conv
    if memory and rng.random() < 0.15:
        longer = memory_tasks.some_memory(rng) + conv
        conv = longer if fits(longer) else conv
    return conv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default="config/tokenizers/ultron-8192-micro_v1.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--stories", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--memory", action="store_true", help="also practise long-term memory (chat v4 and later)")
    ap.add_argument("--agent", action="store_true", help="also practise using the computer (chat v5 and later)")
    ap.add_argument("--knowledge", help="encyclopedia-lookup practice from scripts/make_knowledge_practice.py (chat v6 and later)")
    ap.add_argument("--computer", help="computer-control practice from scripts/make_computer_practice.py (chat v7 and later)")
    ap.add_argument("--no-fact-qa", action="store_true",
                    help="leave out Dolly's open_qa and general_qa: facts answered from memory (chat v8 and later)")
    args = ap.parse_args()
    tasks.SAVE_FACTS, tasks.AGENT = args.memory, args.agent
    sys.stdout.reconfigure(encoding="utf-8")
    tok, out, rng = UltronTokenizer.load(ROOT / args.tokenizer), Path(args.out), random.Random(args.seed)

    stats = {n: Counter() for n in ("dolly", "oasst1")}
    streams = {
        "dolly": split(sources.dolly_conversations(DATA_ROOT, stats["dolly"],
                                                  ("open_qa", "general_qa") if args.no_fact_qa else ())),
        # OASST1 comes with its own validation file
        "oasst1": (x for s in ("train", "validation") for x in
                   (("train" if s == "train" else "val", c)
                    for c in sources.oasst_conversations(DATA_ROOT, stats["oasst1"], s))),
        "stories": split(sources.story_conversations(DATA_ROOT, rng, args.stories)) if args.stories else (),
        "ultron": split_own(tasks.train_examples(args.seed), memory_rng=rng if args.memory else None),
        "reasoning": split_own(reasoning.train_examples(args.seed), memory_rng=rng if args.memory else None),
        "memory": split_own(memory_tasks.train_examples(args.seed)) if args.memory else (),
        "agent": split_own(agent_tasks.train_examples(args.seed)) if args.agent else (),
        "knowledge": split_own(knowledge_tasks.saved_examples(args.knowledge),
                               memory_rng=rng if args.memory else None) if args.knowledge else (),
        "computer": split_own(computer_tasks.saved_examples(args.computer)) if args.computer else (),
    }
    train, report, preview, t0 = ChatWriter(tok, args.max_len), {"sources": {}}, [], time.time()
    for name, stream in streams.items():
        val, n0, l0, s0 = ChatWriter(tok, args.max_len), len(train), train.offsets[-1], train.too_long
        learned0, shown = sum(int(x.sum()) for x in train.learn), 0
        for where, conv in stream:
            if where == "train" and name not in ("ultron", "reasoning", "memory", "agent", "knowledge", "computer"):
                conv = in_conversation(conv, rng, lambda c: len(render_chat(tok, c)[0]) <= args.max_len + 1,
                                       args.memory)
            # every val_<source> is capped, so evaluation stays quick
            if where == "val" and len(val) < 300:
                val.add(conv)
            elif where == "train" and train.add(conv) and (shown < 6 or rng.random() < 0.0005):
                shown += 1
                preview.append(f"[{name}]\n" + "\n".join(f"  {m['role']}: {m['content']}" for m in conv))
        info = {"train_conversations": len(train) - n0, "train_tokens": train.offsets[-1] - l0,
                "learned_tokens": sum(int(x.sum()) for x in train.learn) - learned0,
                "skipped_too_long": train.too_long - s0, "val_conversations": len(val),
                "filters": dict(stats.get(name, {}))}
        if len(val):
            val.save(out / f"val_{name}.npz", {"source": name})
        report["sources"][name] = info
        print(f"{name}: {info}", flush=True)
    report["train"] = train.save(out / "train.npz")
    report["seconds"] = round(time.time() - t0)
    (out / "data_report.json").write_text(json.dumps(report, indent=2))
    (out / "preview.txt").write_text("\n\n".join(preview), encoding="utf-8")
    print(report["train"])


if __name__ == "__main__":
    main()
