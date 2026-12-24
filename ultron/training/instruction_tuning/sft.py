"""Supervised fine-tuning (SFT): teach a pretrained model to hold conversations.

Same idea as pretraining (predict the next token), with three differences:
* it starts from the pretrained weights, with a smaller learning rate;
* the loss counts only what the assistant says, so the model learns to answer
  and not to imitate the user;
* within an optimizer step every learned token weighs the same, whatever
  batch it landed in.

The pretrained checkpoint is only read, never modified.
"""
from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from ...agents.tools import run_tool
from ...core.inference import GenerationConfig
from ...core.inference.chat import reply
from ...core.language_model import (load_model, load_training_state, read_meta, recover_checkpoint, rng_state,
                                    save_checkpoint, set_aside, set_rng_state)
from ...core.language_model.model import IGNORE_INDEX
from ..trainer.trainer import load_optimizer, lr_at, make_optimizer, pick_device
from .data import ChatData

SAMPLE_PROMPTS = ["Hello!", "What is your name?", "What is 7 + 5?", "Tell me a story about a puppy.",
                  "What is the capital of France?", "Name three animals."]


@dataclass
class SFTConfig:
    run_name: str
    base_checkpoint: str
    data_dir: str
    out_dir: str
    epochs: int = 3
    batch_tokens: int = 4096            # padded tokens per micro-batch
    grad_accum: int = 2
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 100
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)
    grad_clip: float = 1.0
    eval_every: int = 250
    checkpoint_every: int = 250
    log_every: int = 25
    threads: int = 16
    bf16: bool = True
    fused_adamw: bool = True
    seed: int = 1337
    device: str = "cpu"                 # "cpu" | "cuda" | "auto", as in pretraining
    save_minutes: float = 0.0           # also save 'latest' this often


class SFTTrainer:
    def __init__(self, cfg: SFTConfig, tokenizer, resume: bool = True, log=print):
        self.cfg, self.tok, self.log = cfg, tokenizer, log
        torch.set_num_threads(cfg.threads)
        torch.manual_seed(cfg.seed)
        self.device = pick_device(cfg.device)
        self.out = Path(cfg.out_dir)
        if self.out.resolve() in (Path(cfg.base_checkpoint).resolve(), *Path(cfg.base_checkpoint).resolve().parents):
            raise ValueError("out_dir must not contain the base checkpoint")
        self.out.mkdir(parents=True, exist_ok=True)
        self.train = ChatData(Path(cfg.data_dir) / "train.npz")
        self.vals = {p.stem.removeprefix("val_"): ChatData(p) for p in sorted(Path(cfg.data_dir).glob("val_*.npz"))}
        for d in (self.train, *self.vals.values()):
            if d.meta["tokenizer_fingerprint"] != tokenizer.fingerprint:
                raise ValueError(f"{d.path} was made with a different tokenizer")

        self.step, self.best_val, self.elapsed = 0, float("inf"), 0.0
        if not resume:
            set_aside(self.out / "latest", log)
        latest = recover_checkpoint(self.out / "latest", log) if resume else None
        resuming = latest is not None
        source = latest if resuming else Path(cfg.base_checkpoint)
        self.model, _ = load_model(source, device=self.device, expected_tokenizer_fingerprint=tokenizer.fingerprint)
        self.opt = make_optimizer(self.model, cfg)
        if resuming:
            st = load_training_state(latest)
            load_optimizer(self.opt, st["optimizer"])
            set_rng_state(st["rng"])
            self.step, self.best_val, self.elapsed = st["step"], st["best_val"], st["elapsed"]
            log(f"resumed from step {self.step} (best val {self.best_val:.4f})")
        self.plan = [b for e in range(cfg.epochs) for b in self.train.batches(cfg.batch_tokens, cfg.seed, e)]
        self.max_steps = math.ceil(len(self.plan) / cfg.grad_accum)
        (self.out / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2))

    def _amp(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16) if self.cfg.bf16 else nullcontext()

    def _jsonl(self, name: str, record: dict):
        with (self.out / name).open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _save(self, name: str, metrics: dict | None = None, resumable: bool = False) -> Path:
        state = {"optimizer": self.opt.state_dict(), "rng": rng_state(), "step": self.step,
                 "best_val": self.best_val, "elapsed": self.elapsed} if resumable else None
        return save_checkpoint(self.out / name, self.model, self.tok.fingerprint, step=self.step,
                               metrics=metrics or {}, training_state=state,
                               extra={"run": self.cfg.run_name, "kind": "chat",
                                      "base_sha256": read_meta(self.cfg.base_checkpoint)["model_sha256"]})

    @torch.no_grad()
    def evaluate(self) -> dict:
        """Loss per learned token on held-out conversations, per source."""
        self.model.eval()
        res = {}
        for name, data in self.vals.items():
            total, n = 0.0, 0
            for b in data.batches(self.cfg.batch_tokens, 0, 0):
                x, y = (t.to(self.device) for t in data.tensors(b))
                k = int((y != IGNORE_INDEX).sum())
                with self._amp():
                    _, loss = self.model(x, y)
                total, n = total + loss.item() * k, n + k
            res[name] = round(total / n, 4)
        self.model.train()
        if res:
            res["mean"] = round(sum(res.values()) / len(res), 4)
        return res

    def _report(self):
        res = self.evaluate()
        self._jsonl("eval.jsonl", {"step": self.step, **res})
        self.log("  eval  | " + "  ".join(f"{k} {v:.3f}" for k, v in res.items()))
        if res and res["mean"] < self.best_val:
            self.best_val = res["mean"]
            self._save("best", metrics=res)
            self.log(f"  new best val loss {self.best_val:.4f} -> saved 'best'")
        out = {p: reply(self.model, self.tok, [{"role": "user", "content": p}],
                        GenerationConfig(max_new_tokens=60, temperature=0, repetition_penalty=1.0), run_tool)
               for p in SAMPLE_PROMPTS}
        self._jsonl("samples.jsonl", {"step": self.step, "samples": out})
        for p, t in out.items():
            self.log(f"  sample | {p} -> {t[:140]!r}")
        return res

    def _train_step(self) -> tuple[float, float, int]:
        cfg = self.cfg
        group = [tuple(t.to(self.device) for t in self.train.tensors(b)) for b in
                 self.plan[self.step * cfg.grad_accum:(self.step + 1) * cfg.grad_accum]]
        counts = [int((y != IGNORE_INDEX).sum()) for _, y in group]
        total = 0.0
        for (x, y), k in zip(group, counts):
            with self._amp():
                _, loss = self.model(x, y)
            part = loss * (k / sum(counts))
            part.backward()
            total += part.item()
        if not math.isfinite(total):
            raise FloatingPointError(f"loss became {total} at step {self.step}")
        gnorm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip).item()
        if not math.isfinite(gnorm):                       # before the weights are touched
            raise FloatingPointError(f"gradient norm became {gnorm} at step {self.step}")
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.step += 1
        return total, gnorm, sum(x.numel() for x, _ in group)

    def run(self) -> dict:
        cfg = self.cfg
        self.log(f"run {cfg.run_name}: {self.model.num_params():,} params | {len(self.train):,} conversations x "
                 f"{cfg.epochs} epochs | {self.max_steps:,} steps | val {({k: len(v) for k, v in self.vals.items()})}")
        stop_file, reason, last_save = self.out / "STOP", "finished", time.time()
        t_last, tok_since, loss_since, steps_since = time.time(), 0, 0.0, 0
        self.model.train()
        try:
            if self.step == 0:
                self._report()
            while self.step < self.max_steps:
                if stop_file.exists():
                    stop_file.unlink()
                    reason = "STOP file"
                    break
                lr = lr_at(self.step, cfg, self.max_steps)
                for g in self.opt.param_groups:
                    g["lr"] = lr
                t0 = time.time()
                loss, gnorm, n = self._train_step()
                self.elapsed += time.time() - t0
                tok_since, loss_since, steps_since = tok_since + n, loss_since + loss, steps_since + 1
                if self.step % cfg.log_every == 0:
                    dt = time.time() - t_last
                    avg = loss_since / steps_since
                    eta = (self.max_steps - self.step) * dt / steps_since / 3600
                    self._jsonl("train_log.jsonl", {"step": self.step, "loss": round(avg, 4), "lr": lr,
                                                    "grad_norm": round(gnorm, 3), "tokens_per_s": round(tok_since / dt)})
                    self.log(f"step {self.step:>5}/{self.max_steps}  loss {avg:.4f}  lr {lr:.2e}  gnorm {gnorm:.2f}  "
                             f"{tok_since / dt:,.0f} tok/s  ETA {eta:.2f}h")
                    t_last, tok_since, loss_since, steps_since = time.time(), 0, 0.0, 0
                if self.step % cfg.eval_every == 0 and self.step < self.max_steps:
                    self._report()
                if self.step % cfg.checkpoint_every == 0 or (cfg.save_minutes and time.time() - last_save >= 60 * cfg.save_minutes):
                    self._save("latest", resumable=True)
                    last_save = time.time()
        except KeyboardInterrupt:
            reason = "interrupted (Ctrl+C)"
        # As in pretraining: not in `finally`, so a crash never overwrites a good checkpoint.
        final = self._report() if reason == "finished" else None
        self._save("latest", resumable=True)
        summary = {"run": cfg.run_name, "stopped_because": reason, "step": self.step, "max_steps": self.max_steps,
                   "train_hours": round(self.elapsed / 3600, 3), "best_val_loss": self.best_val, "final_eval": final}
        (self.out / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary
