"""Phase 1 hardware benchmark: matmul throughput and Transformer training-step speed.

The model here is a throwaway, minimal Transformer used only to measure speed.
ULTRON's real model is built (and explained) in Phase 3/4.

Usage:
  python scripts/benchmark_hardware.py --device cpu --threads 8
  python scripts/benchmark_hardware.py --device dml
Results are appended to documentation/benchmarks/hardware_benchmark.jsonl
"""
import argparse
import json
import math
import platform
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIGS = {
    # name: (vocab, d_model, layers, heads, context, batch)
    "nano": (4096, 128, 4, 4, 256, 16),
    "micro": (8192, 384, 6, 6, 512, 8),
    "small": (16384, 512, 8, 8, 1024, 4),
}


def get_device(name):
    if name == "dml":
        import torch_directml
        return torch_directml.device()
    return torch.device("cpu")


def sync(device):
    # Force pending GPU work to finish by reading a value back.
    if str(device) != "cpu":
        torch.zeros(1, device=device).cpu()


def bench_matmul(device, dtype, n=2048, iters=10):
    # Probe first: some backends have no fast kernel for a dtype (e.g. fp16 on CPU)
    # and fall back to a very slow path. Skip those instead of hanging.
    p = torch.randn(512, 512, device=device, dtype=dtype)
    t = time.perf_counter()
    (p @ p).sum().cpu()
    (p @ p).sum().cpu()
    if time.perf_counter() - t > 0.5:
        return "too slow (no fast kernel)"
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    for _ in range(2):
        (a @ b).sum().cpu()
    sync(device)
    t = time.perf_counter()
    for _ in range(iters):
        c = a @ b
    c.sum().cpu()
    dt = time.perf_counter() - t
    return 2 * n ** 3 * iters / dt / 1e12  # TFLOPS


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        hid = int(8 * d / 3)
        self.w1, self.w3 = nn.Linear(d, hid, bias=False), nn.Linear(d, hid, bias=False)
        self.w2 = nn.Linear(hid, d, bias=False)

    def forward(self, x, mask):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(D // self.h)
        att = att.masked_fill(mask[:T, :T], float("-inf")).softmax(-1)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(B, T, D))
        y = self.n2(x)
        return x + self.w2(F.silu(self.w1(y)) * self.w3(y))


class TinyLM(nn.Module):
    def __init__(self, V, d, L, h, T):
        super().__init__()
        self.emb = nn.Embedding(V, d)
        self.pos = nn.Parameter(torch.zeros(T, d))
        self.blocks = nn.ModuleList(Block(d, h) for _ in range(L))
        self.norm = nn.LayerNorm(d)
        self.register_buffer("mask", torch.triu(torch.ones(T, T, dtype=torch.bool), 1))

    def forward(self, idx):
        x = self.emb(idx) + self.pos[: idx.shape[1]]
        for b in self.blocks:
            x = b(x, self.mask)
        return self.norm(x) @ self.emb.weight.T  # tied LM head


class PlainAdamW(torch.optim.Optimizer):
    """AdamW from basic element-wise ops only (no lerp / fused kernels),
    so every op stays on backends with partial operator coverage like DirectML."""

    def __init__(self, params, lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["t"], st["m"], st["v"] = 0, torch.zeros_like(p), torch.zeros_like(p)
                st["t"] += 1
                m, v, grad = st["m"], st["v"], p.grad
                p.mul_(1 - g["lr"] * g["weight_decay"])
                m.mul_(b1).add_(grad, alpha=1 - b1)
                v.mul_(b2).addcmul_(grad, grad, value=1 - b2)
                mhat = m / (1 - b1 ** st["t"])
                vhat = v / (1 - b2 ** st["t"])
                p.add_(-g["lr"] * mhat / (vhat.sqrt() + g["eps"]))


def bench_train(device, name, steps=8, plain_adamw=False, bf16=False):
    V, d, L, h, T, B = CONFIGS[name]
    torch.manual_seed(0)
    model = TinyLM(V, d, L, h, T).to(device)
    params = sum(p.numel() for p in model.parameters())
    if plain_adamw:
        opt = PlainAdamW(model.parameters())
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, foreach=False)
    x = torch.randint(0, V, (B, T), device=device)
    y = torch.randint(0, V, (B, T), device=device)

    def step():
        if bf16:  # mixed precision: matmuls in bfloat16, weights/optimizer stay fp32
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits = model(x)
        else:
            logits = model(x)
        loss = F.cross_entropy(logits.float().view(-1, V), y.view(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss

    for _ in range(2):  # warm-up
        step().item()
    t = time.perf_counter()
    for _ in range(steps):
        loss = step()
    loss.item()
    dt = time.perf_counter() - t
    tok_s = B * T * steps / dt
    # 6*N per token for weights + attention score/value matmuls (fwd+bwd)
    flops_per_tok = 6 * params + 12 * L * T * d
    return {"model": name, "optimizer": "plain" if plain_adamw else "torch",
            "precision": "bf16-autocast" if bf16 else "fp32", "params_M": round(params / 1e6, 2), "tokens_per_s": round(tok_s),
            "effective_TFLOPS": round(tok_s * flops_per_tok / 1e12, 3),
            "final_loss_finite": math.isfinite(loss.item())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "dml"], default="cpu")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--models", default="nano,micro,small")
    ap.add_argument("--plain-adamw", action="store_true", help="use the basic-ops AdamW")
    ap.add_argument("--skip-matmul", action="store_true")
    ap.add_argument("--bf16", action="store_true", help="bfloat16 autocast (CPU only)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = get_device(args.device)

    result = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "device": args.device,
              "threads": torch.get_num_threads(), "torch": torch.__version__,
              "python": platform.python_version(), "matmul_TFLOPS": {}, "train": []}
    # fp16 matmul on CPU has no fast kernel and stalls for minutes.
    # DirectML aborts the whole process (not a Python exception) on bfloat16.
    dtypes = (torch.float32, torch.bfloat16) if args.device == "cpu" else (torch.float32, torch.float16)
    for dtype in () if args.skip_matmul else dtypes:
        try:
            r = bench_matmul(device, dtype)
            result["matmul_TFLOPS"][str(dtype).split(".")[1]] = round(r, 3) if isinstance(r, float) else r
            print("matmul", dtype, result["matmul_TFLOPS"][str(dtype).split(".")[1]], flush=True)
        except Exception as e:  # dtype not supported on this backend
            result["matmul_TFLOPS"][str(dtype).split(".")[1]] = f"unsupported: {type(e).__name__}"
    for name in args.models.split(","):
        try:
            r = bench_train(device, name, plain_adamw=args.plain_adamw, bf16=args.bf16)
        except Exception as e:
            r = {"model": name, "error": f"{type(e).__name__}: {e}"[:300]}
        result["train"].append(r)
        print(json.dumps(r), flush=True)
    out = Path(__file__).resolve().parents[1] / "documentation" / "benchmarks" / "hardware_benchmark.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
