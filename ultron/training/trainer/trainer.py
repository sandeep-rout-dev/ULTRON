"""ULTRON pretraining loop.

One optimizer step:
    for each of grad_accum micro-batches:
        loss = cross-entropy(model(x), next tokens) / grad_accum
        loss.backward()                      # backpropagation: gradients of loss w.r.t. every weight
    clip gradient norm to grad_clip           # one bad batch cannot blow the weights up
    AdamW update with the scheduled learning rate

Learning-rate schedule: linear warm-up (large early updates on random
weights are unstable) then cosine decay to min_lr (smaller steps late in
training settle into a better minimum).

Weight decay (pulling weights toward zero, a mild regulariser) applies
only to weight matrices, not to norm gains, which should stay near 1.

Robustness, because runs last hours on a laptop:
* `latest` checkpoint every checkpoint_every steps, resumable exactly
  (optimizer + RNG + step; batches depend only on (seed, step)).
* `best` checkpoint whenever validation loss improves.
* Milestone checkpoints, copied to the backup folder and verified.
* Create a file named STOP in the run folder (or press Ctrl+C) to save and exit cleanly.
* With save_minutes, 'latest' is also saved every so many minutes: on a rented GPU a step takes seconds,
  and an interruptible machine can be taken back at any time.

Device: "cpu" (this laptop), "cuda" (a rented NVIDIA GPU) or "auto". Checkpoints are always stored on the
CPU, so a run started on a GPU can be read, scored or resumed anywhere.
"""
from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch

from ...core.inference import GenerationConfig, generate
from ...core.language_model import (UltronLM, backup_checkpoint, get_config, load_model, load_training_state,
                                    recover_checkpoint, rng_state, save_checkpoint, set_aside, set_rng_state)
from ..datasets.loader import TokenShard
from ..evaluation.lm_eval import evaluate


@dataclass
class TrainConfig:
    run_name: str
    data_dir: str
    out_dir: str
    model: str = "micro"
    model_overrides: dict = field(default_factory=dict)
    total_tokens: int = 150_000_000
    batch_size: int = 8
    seq_len: int | None = None          # default: model context window
    grad_accum: int = 4
    lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 300
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)
    grad_clip: float = 1.0
    eval_every: int = 250
    eval_batches: int = 20
    log_every: int = 10
    checkpoint_every: int = 250
    milestone_every: int = 2000
    sample_every: int = 1000
    sample_prompts: list = field(default_factory=lambda: ["Once upon a time", "The history of"])
    backup_dir: str = "C:/ULTRON_DATA/backups"
    threads: int = 16
    bf16: bool = True
    fused_adamw: bool = False           # single-kernel AdamW update; measured +2-9% on this laptop
    seed: int = 1337
    data_order: str = "random"          # "once": a shuffled pass that reads every block once (loader.py)
    device: str = "cpu"                 # "cpu" | "cuda" | "auto" (cuda when there is one)
    compile: bool = False               # torch.compile the training forward pass (GPU runs)
    compile_backend: str = "inductor"   # "eager" in tests: same maths, no compiler needed
    save_minutes: float = 0.0           # also save 'latest' this often (0 = only every checkpoint_every steps)

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        d = dict(d)
        if "betas" in d:
            d["betas"] = tuple(d["betas"])
        return cls(**d)


def lr_at(step: int, cfg: TrainConfig, max_steps: int) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = min(1.0, (step - cfg.warmup_steps) / max(1, max_steps - cfg.warmup_steps))
    return cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * progress))


def make_optimizer(model: UltronLM, cfg: TrainConfig) -> torch.optim.AdamW:
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                              {"params": no_decay, "weight_decay": 0.0}],
                             lr=cfg.lr, betas=cfg.betas, fused=cfg.fused_adamw or None)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' was asked for, but PyTorch sees no NVIDIA GPU here")
    return torch.device(name)


def load_optimizer(opt: torch.optim.Optimizer, state: dict) -> None:
    """Restore the moments, but keep the settings of the config: load_state_dict would silently bring back the
    weight decay, betas and fused flag the checkpoint was saved with."""
    ours = [{k: g[k] for k in ("weight_decay", "betas", "fused")} for g in opt.param_groups]
    opt.load_state_dict(state)
    for g, mine in zip(opt.param_groups, ours):
        g.update(mine)


class Trainer:
    def __init__(self, cfg: TrainConfig, tokenizer, resume: bool = True, log=print):
        self.cfg, self.tok, self.log = cfg, tokenizer, log
        torch.set_num_threads(cfg.threads)
        self.device = pick_device(cfg.device)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True     # float32 parts of the step on tensor cores
            torch.backends.cudnn.allow_tf32 = True
        self.out = Path(cfg.out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        data = Path(cfg.data_dir)
        self.train = TokenShard(data / "train.bin")
        self.vals = {p.stem.removeprefix("val_"): TokenShard(p) for p in sorted(data.glob("val_*.bin"))
                     if TokenShard(p).meta.get("tokens", 1) > 0}
        fp = self.train.meta.get("tokenizer_fingerprint")
        if fp and fp != tokenizer.fingerprint:
            raise ValueError(f"data was tokenized with {fp}, but tokenizer {tokenizer.fingerprint} was given")

        if not resume:
            set_aside(self.out / "latest", log)
        latest = recover_checkpoint(self.out / "latest", log) if resume else None
        self.step, self.best_val, self.elapsed = 0, float("inf"), 0.0
        if latest is not None:
            self.model, meta = load_model(latest, device=self.device, expected_tokenizer_fingerprint=tokenizer.fingerprint)
            self.opt = make_optimizer(self.model, cfg)
            st = load_training_state(latest)
            load_optimizer(self.opt, st["optimizer"])
            set_rng_state(st["rng"])
            self.step, self.best_val, self.elapsed = st["step"], st["best_val"], st["elapsed"]
            log(f"resumed from step {self.step} (best val {self.best_val:.4f})")
        else:
            torch.manual_seed(cfg.seed)
            mcfg = get_config(cfg.model, vocab_size=tokenizer.vocab_size, **cfg.model_overrides)
            self.model = UltronLM(mcfg).to(self.device)
            self.opt = make_optimizer(self.model, cfg)
        # The compiled forward shares its weights with self.model, which is what is saved and scored.
        self.forward = torch.compile(self.model, backend=cfg.compile_backend) if cfg.compile else self.model
        self.seq_len = cfg.seq_len or self.model.config.max_seq_len
        self.tokens_per_step = cfg.batch_size * self.seq_len * cfg.grad_accum
        self.max_steps = max(1, cfg.total_tokens // self.tokens_per_step)
        (self.out / "train_config.json").write_text(json.dumps(asdict(cfg), indent=2))

    # ---------------------------------------------------------------- logging helpers
    def _jsonl(self, name: str, record: dict):
        with (self.out / name).open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _save(self, name: str, metrics: dict | None = None, resumable: bool = False) -> Path:
        state = None
        if resumable:
            state = {"optimizer": self.opt.state_dict(), "rng": rng_state(), "step": self.step,
                     "best_val": self.best_val, "elapsed": self.elapsed}
        return save_checkpoint(self.out / name, self.model, self.tok.fingerprint, step=self.step,
                               metrics=metrics or {}, training_state=state,
                               extra={"run": self.cfg.run_name, "tokens_seen": self.step * self.tokens_per_step,
                                      "train_hours": round(self.elapsed / 3600, 3)})

    def _samples(self):
        gcfg = GenerationConfig(max_new_tokens=60, temperature=0.8, top_k=50, top_p=0.95,
                                repetition_penalty=1.1, seed=0)
        out = {p: generate(self.model, self.tok, p, gcfg) for p in self.cfg.sample_prompts}
        self._jsonl("samples.jsonl", {"step": self.step, "samples": out})
        for p, t in out.items():
            self.log(f"  sample | {p}{t[:150]!r}")

    def _evaluate(self) -> dict:
        res = evaluate(self.model, self.vals, self.cfg.eval_batches, self.cfg.batch_size, self.seq_len,
                       bf16=self.cfg.bf16)
        self._jsonl("eval.jsonl", {"step": self.step, "tokens_seen": self.step * self.tokens_per_step,
                                   "elapsed_h": round(self.elapsed / 3600, 3), **res})
        if res:
            self.log("  eval  | " + "  ".join(f"{k}: loss {v['loss']:.3f} ppl {v['ppl']:.1f}" for k, v in res.items()))
        return res

    # ---------------------------------------------------------------- main loop
    def run(self) -> dict:
        cfg, model = self.cfg, self.model
        model.train()
        amp = torch.autocast(self.device.type, dtype=torch.bfloat16) if cfg.bf16 else nullcontext()
        on_gpu = self.device.type == "cuda"
        last_save = time.time()
        self.log(f"run {cfg.run_name}: {model.config.name} {model.num_params():,} params | "
                 f"{self.tokens_per_step:,} tokens/step | {self.max_steps:,} steps | "
                 f"train data {len(self.train):,} tokens | val sources {list(self.vals)} | {self.device}")
        stop_file = self.out / "STOP"
        t_last, tok_since = time.time(), 0
        reason = "finished"
        try:
            while self.step < self.max_steps:
                if stop_file.exists():
                    reason = "STOP file"
                    stop_file.unlink()
                    break
                t_step = time.time()
                lr = lr_at(self.step, cfg, self.max_steps)
                for g in self.opt.param_groups:
                    g["lr"] = lr
                total = torch.zeros((), device=self.device)
                for micro in range(cfg.grad_accum):
                    x, y = self.train.batch(cfg.batch_size, self.seq_len, cfg.seed,
                                            self.step * cfg.grad_accum + micro, cfg.data_order)
                    if on_gpu:
                        x, y = x.pin_memory().to(self.device, non_blocking=True), y.pin_memory().to(self.device, non_blocking=True)
                    with amp:
                        _, loss = self.forward(x, y)
                    (loss / cfg.grad_accum).backward()
                    total += loss.detach().float() / cfg.grad_accum          # read once a step, not every micro-batch
                total = total.item()
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
                if not (math.isfinite(total) and math.isfinite(gnorm)):     # before the weights are touched
                    raise FloatingPointError(f"loss {total}, gradient norm {gnorm} after step {self.step}")
                self.opt.step()
                self.opt.zero_grad(set_to_none=True)
                self.step += 1
                self.elapsed += time.time() - t_step
                tok_since += self.tokens_per_step

                if self.step % cfg.log_every == 0 or self.step == 1:
                    now = time.time()
                    tps = tok_since / max(1e-6, now - t_last)
                    t_last, tok_since = now, 0
                    eta_h = (self.max_steps - self.step) * self.tokens_per_step / max(1, tps) / 3600
                    rec = {"step": self.step, "loss": round(total, 4), "lr": lr, "grad_norm": round(gnorm, 3),
                           "tokens_per_s": round(tps), "elapsed_h": round(self.elapsed / 3600, 3)}
                    self._jsonl("train_log.jsonl", rec)
                    self.log(f"step {self.step:>6}/{self.max_steps}  loss {total:.4f}  lr {lr:.2e}  "
                             f"gnorm {gnorm:.2f}  {tps:,.0f} tok/s  ETA {eta_h:.1f}h")
                if self.step % cfg.eval_every == 0:
                    res = self._evaluate()
                    if res and res["mean"]["loss"] < self.best_val:
                        self.best_val = res["mean"]["loss"]
                        self._save("best", metrics=res)
                        self.log(f"  new best val loss {self.best_val:.4f} -> saved 'best'")
                if self.step % cfg.sample_every == 0:
                    self._samples()
                if self.step % cfg.milestone_every == 0:         # before 'latest', so a cut here repeats it
                    p = self._save(f"step_{self.step:06d}", resumable=True)
                    dest = backup_checkpoint(p, Path(cfg.backup_dir) / cfg.run_name)
                    self.log(f"  milestone saved and backed up to {dest}")
                if self.step % cfg.checkpoint_every == 0 or (cfg.save_minutes and time.time() - last_save >= 60 * cfg.save_minutes):
                    self._save("latest", resumable=True)
                    last_save = time.time()
        except KeyboardInterrupt:
            reason = "interrupted (Ctrl+C)"
        # Deliberately not in `finally`: if training crashed (e.g. the loss became NaN), the
        # weights are suspect and must not overwrite the last good 'latest' checkpoint.
        self._save("latest", resumable=True)
        self.log(f"saved 'latest' at step {self.step} ({reason})")

        summary = {"run": cfg.run_name, "stopped_because": reason, "step": self.step, "max_steps": self.max_steps,
                   "tokens_seen": self.step * self.tokens_per_step, "train_hours": round(self.elapsed / 3600, 3),
                   "params": model.num_params(), "best_val_loss": self.best_val}
        if reason == "finished":
            final = self._evaluate()
            self._samples()
            summary["final_eval"] = final
            if final and final["mean"]["loss"] < self.best_val:
                self.best_val = final["mean"]["loss"]
                self._save("best", metrics=final)
                summary["best_val_loss"] = self.best_val
        (self.out / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary
