"""Evaluate trained ULTRON tokenizers on held-out text and per-category samples.

  python scripts/evaluate_tokenizer.py config/tokenizers/ultron-dev-4096.json config/tokenizers/ultron-dev-8192.json
Writes documentation/benchmarks/tokenizer_eval.json and prints a Markdown summary.
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

from ultron.core.tokenizer import UltronTokenizer, normalize
from ultron.training.evaluation.tokenizer_samples import SAMPLES

ROOT = Path(__file__).resolve().parents[1]
HELDOUT = Path("C:/ULTRON_DATA/datasets/tokenizer_dev/heldout.jsonl")

EXAMPLES = [
    "ULTRON, open my VS Code and create a React project.",
    "The committee doesn't accept the proposal; it's unprecedented.",
    "Total: 1,345.50 dollars on 2026-12-06.",
    "    for i, item in enumerate(items):\n        print(f\"{i}: {item}\")",
]


def load_heldout():
    texts = {"english": [], "code": []}
    for line in HELDOUT.read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        texts["english" if d["source"] == "europarl" else "code"].append(d["text"])
    return {k: "\n".join(v) for k, v in texts.items()}


def evaluate(path: Path, heldout: dict) -> dict:
    tok = UltronTokenizer.load(path)
    n_specials = len(tok.special_to_id)
    res = {"file": path.name, "vocab_size": tok.vocab_size, "fingerprint": tok.fingerprint,
           "train_seconds": tok.metadata.get("train_seconds"), "heldout": {}, "samples": {}}

    used = Counter()
    for kind, text in heldout.items():
        fresh = UltronTokenizer.load(path)  # empty cache: honest speed number
        t = time.perf_counter()
        ids = fresh.encode(text)
        secs = time.perf_counter() - t
        nbytes = len(normalize(text).encode())
        used.update(ids)
        lens = [len(tok.id_to_token(i)) for i in ids]
        res["heldout"][kind] = {
            "bytes": nbytes, "tokens": len(ids),
            "bytes_per_token": round(nbytes / len(ids), 3),
            "tokens_per_word": round(len(ids) / max(1, len(text.split())), 3),
            "single_byte_token_share": round(sum(1 for l in lens if l == 1) / len(ids), 3),
            "encode_MB_per_s_cold_cache": round(nbytes / secs / 1e6, 2),
            "round_trip_exact": fresh.decode(ids) == normalize(text),
        }
    res["vocab_used_on_heldout"] = round(len(used) / (tok.vocab_size - n_specials), 3)

    for name, text in SAMPLES.items():
        ids = tok.encode(text)
        nb = len(normalize(text).encode())
        res["samples"][name] = {"bytes": nb, "tokens": len(ids),
                                "bytes_per_token": round(nb / len(ids), 2) if ids else None,
                                "round_trip_exact": tok.decode(ids) == normalize(text)}

    res["examples"] = {e: tok.token_strings(tok.encode(e)) for e in EXAMPLES}
    merged = sorted(range(256, 256 + len(tok.merges)), key=lambda i: -len(tok.id_to_token(i)))
    res["longest_tokens"] = tok.token_strings(merged[:15])
    res["first_merges"] = tok.token_strings(range(256, 276))
    res["last_merges"] = tok.token_strings(range(256 + len(tok.merges) - 15, 256 + len(tok.merges)))
    return res


def main():
    paths = [Path(p) for p in sys.argv[1:]] or sorted((ROOT / "config" / "tokenizers").glob("*.json"))
    heldout = load_heldout()
    results = [evaluate(p, heldout) for p in paths]
    out = ROOT / "documentation" / "benchmarks" / "tokenizer_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")

    print("| tokenizer | vocab | EN bytes/tok | EN tok/word | code bytes/tok | vocab used | EN MB/s | round-trip |")
    print("|---|---|---|---|---|---|---|---|")
    for r in results:
        e, c = r["heldout"]["english"], r["heldout"]["code"]
        ok = e["round_trip_exact"] and c["round_trip_exact"] and all(s["round_trip_exact"] for s in r["samples"].values())
        print(f"| {r['file']} | {r['vocab_size']} | {e['bytes_per_token']} | {e['tokens_per_word']} | "
              f"{c['bytes_per_token']} | {r['vocab_used_on_heldout']:.0%} | {e['encode_MB_per_s_cold_cache']} | {ok} |")
    print("\nper-sample bytes/token:")
    names = list(SAMPLES)
    print("| sample | " + " | ".join(r["file"] for r in results) + " |")
    for n in names:
        print(f"| {n} | " + " | ".join(str(r["samples"][n]["bytes_per_token"]) for r in results) + " |")
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
