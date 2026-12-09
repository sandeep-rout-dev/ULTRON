"""Generate text from an ULTRON checkpoint.

  python scripts/generate.py --checkpoint C:/ULTRON_DATA/checkpoints/<run> --prompt "Once upon a time"
  python scripts/generate.py --checkpoint ... --interactive

The tokenizer is found automatically: the checkpoint records the fingerprint
of the tokenizer it was trained with, and config/tokenizers/ is searched for it.
"""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ultron.core.inference import GenerationConfig, stream_text  # noqa: E402
from ultron.core.language_model import load_model, read_meta  # noqa: E402
from ultron.core.tokenizer import UltronTokenizer  # noqa: E402


def find_tokenizer(checkpoint: Path, explicit: str | None) -> UltronTokenizer:
    fp = read_meta(checkpoint)["tokenizer_fingerprint"]
    candidates = [Path(explicit)] if explicit else sorted((ROOT / "config" / "tokenizers").glob("*.json"))
    for p in candidates:
        tok = UltronTokenizer.load(p)
        if tok.fingerprint == fp:
            return tok
    raise SystemExit(f"no tokenizer with fingerprint {fp} found (pass --tokenizer)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    sys.stdout.reconfigure(encoding="utf-8")

    ck = Path(args.checkpoint)
    tok = find_tokenizer(ck, args.tokenizer)
    model, meta = load_model(ck, expected_tokenizer_fingerprint=tok.fingerprint)
    print(f"[ULTRON {model.config.name}: {model.num_params():,} params, step {meta['step']}, "
          f"tokenizer {tok.name}]", file=sys.stderr)
    cfg = GenerationConfig(max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k,
                           top_p=args.top_p, repetition_penalty=args.repetition_penalty, seed=args.seed)

    prompts = iter(lambda: input("\nprompt> "), "") if args.interactive else [args.prompt]
    for prompt in prompts:
        print(prompt, end="", flush=True)
        for piece in stream_text(model, tok, prompt, cfg):
            print(piece, end="", flush=True)
        print()


if __name__ == "__main__":
    main()
