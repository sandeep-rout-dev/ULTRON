"""Phase 4 gate: prove the whole model path works end to end.

A fresh nano model (random weights) is trained on ONE short text until it has
memorised it. Then it must reproduce the text exactly, by greedy generation,
from only its first few tokens, both before and after a save/load cycle.

Passing proves: tokenizer -> embedding -> blocks -> head -> loss -> backprop ->
optimizer -> generation (with KV cache) -> checkpoint -> reload all fit
together. It says nothing about general intelligence: memorising one
paragraph is the easiest possible task.
"""
import argparse
import json
import time
from pathlib import Path

import torch

from ultron.core.inference import GenerationConfig, generate_tokens
from ultron.core.language_model import UltronLM, get_config, load_model, save_checkpoint
from ultron.core.tokenizer import UltronTokenizer

ROOT = Path(__file__).resolve().parents[1]

TEXT = (
    "ULTRON is an artificial intelligence system built from the ground up. Its tokenizer, its "
    "neural network and its training pipeline were written by hand, and every weight began as a "
    "random number. Nothing was borrowed from another model. It learns by predicting the next "
    "token, one step at a time, and it improves only when the evidence shows that it has. "
    "Version 0.4.0 was tested on 6 December 2026 with 115 tests passing."
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", default=str(ROOT / "config/tokenizers/ultron-dev-4096.json"))
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--prompt-tokens", type=int, default=6)
    ap.add_argument("--out", default="C:/ULTRON_DATA/checkpoints/phase4-nano-overfit")
    args = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(16)

    tok = UltronTokenizer.load(args.tokenizer)
    cfg = get_config("nano", vocab_size=tok.vocab_size)
    ids = [tok.special_id("<|bos|>")] + tok.encode(TEXT) + [tok.special_id("<|eos|>")]
    assert len(ids) <= cfg.max_seq_len, "text longer than nano's context window"
    x = torch.tensor([ids[:-1]])
    y = torch.tensor([ids[1:]])

    model = UltronLM(cfg)
    print(f"nano model: {model.num_params():,} params | text: {len(ids)} tokens | "
          f"loss if guessing: {UltronLM.random_init_loss(cfg.vocab_size):.3f}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    history, t0, step = [], time.perf_counter(), 0
    for step in range(1, args.steps + 1):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 25 == 0:
            history.append({"step": step, "loss": round(loss.item(), 5)})
            print(f"step {step:4d}  loss {loss.item():.5f}")
        if loss.item() < 0.005:
            history.append({"step": step, "loss": round(loss.item(), 5)})
            print(f"step {step:4d}  loss {loss.item():.5f}  (memorised: stopping)")
            break
    train_secs = time.perf_counter() - t0

    prompt = ids[:args.prompt_tokens]
    target = ids[args.prompt_tokens:]
    gcfg = GenerationConfig(max_new_tokens=len(target), temperature=0, repetition_penalty=1.0,
                            stop_ids=(tok.special_id("<|eos|>"),))
    out = list(generate_tokens(model, prompt, gcfg))
    exact = out == target

    ck = save_checkpoint(args.out, model, tok.fingerprint, step=step,
                         metrics={"final_train_loss": history[-1]["loss"]},
                         extra={"tokenizer_path": str(Path(args.tokenizer).resolve()), "run": "phase4-overfit"})
    reloaded, _ = load_model(ck, expected_tokenizer_fingerprint=tok.fingerprint)
    out2 = list(generate_tokens(reloaded, prompt, gcfg))
    exact_after_reload = out2 == target

    sampled = tok.decode(list(generate_tokens(
        model, prompt, GenerationConfig(max_new_tokens=len(target), temperature=0.8, top_k=40, top_p=0.95,
                                        seed=7, stop_ids=(tok.special_id("<|eos|>"),)))), skip_special=True)

    result = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": "nano", "params": model.num_params(), "tokenizer": Path(args.tokenizer).name,
        "tokenizer_fingerprint": tok.fingerprint, "text_tokens": len(ids),
        "steps": step, "train_seconds": round(train_secs, 1), "loss_curve": history,
        "prompt": tok.decode(prompt, skip_special=True),
        "greedy_output": tok.decode(out, skip_special=True),
        "exact_reproduction": exact, "exact_after_reload": exact_after_reload,
        "sampled_output_t0.8": sampled, "checkpoint": str(ck),
    }
    rp = ROOT / "documentation" / "training_runs" / "phase4_nano_overfit.json"
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nprompt:  {result['prompt']!r}\ngreedy:  {result['greedy_output']!r}")
    print(f"sampled (T=0.8): {sampled!r}")
    print(f"\nEXACT REPRODUCTION: {exact} | AFTER RELOAD: {exact_after_reload} | {train_secs:.1f}s")
    raise SystemExit(0 if exact and exact_after_reload else 1)


if __name__ == "__main__":
    main()
