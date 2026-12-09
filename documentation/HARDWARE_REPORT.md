# Hardware & Environment Report

Measured 2026-12-05 on the development laptop. Throughput figures marked *estimate* are assumptions until the Phase 1 benchmark replaces them with measured values.

## 1. Inspected hardware

| Resource | Value |
|---|---|
| Machine | HP EliteBook 845 14" G11 |
| OS | Windows 11 Home Single Language (build 26300) |
| CPU | AMD Ryzen 7 8840HS, 8 cores / 16 threads (Zen 4, supports AVX-512) |
| GPU | AMD Radeon 780M, integrated (PCI `DEV_1900`, RDNA 3, gfx1103), driver 32.0.22050.4002 |
| GPU memory | 4 GB carved out of system RAM (shared, not dedicated VRAM) |
| RAM | 27.8 GB usable, ~16 GB free at inspection time |
| Storage | C: 444 GB total, ~146 GB free |
| Discrete GPU | none. No NVIDIA, so **no CUDA** |
| Python | 3.14.4 (default), 3.12 (Anaconda) also installed |
| Installed | numpy ✔ · torch ✘ · torch-directml ✘ · PySide6 ✘ · fastapi ✘ |
| Git | 2.56.1 |

## 2. GPU acceleration options

| Option | Status for this laptop | Verdict |
|---|---|---|
| CUDA | Not possible: NVIDIA only | ✘ |
| ROCm (Linux / WSL2) | AMD's supported list targets discrete Radeon and Instinct cards. gfx1103 (780M) is not officially supported. Community overrides (`HSA_OVERRIDE_GFX_VERSION`) sometimes work but are unreliable. | Not recommended as the main path |
| ROCm / HIP PyTorch on Windows | AMD's Windows PyTorch builds target specific RDNA3/RDNA4 GPUs. Whether the 780M is covered must be **verified in Phase 1**, not assumed. | Investigate |
| DirectML (`torch-directml`) | Works on any DX12 GPU, including the 780M. Lags behind PyTorch releases, has some operator gaps, and needs Python ≤ 3.12. | **Worth benchmarking** |
| CPU PyTorch | Fully supported. Zen 4 with AVX-512 and 16 threads gives decent fp32/bf16 throughput. | **Baseline. Always works.** |

**Recommended environment:** a dedicated Python **3.12** virtual environment. Python 3.14 is too new for torch-directml and some ML wheels. The environment gets CPU PyTorch first, and then torch-directml as an optional second backend if the benchmark shows a real speed-up. The model code takes a `device` from config, so switching backends changes no code.

## 3. Model sizes vs. this hardware

Training compute ≈ 6 × params × tokens. Effective throughput *estimates*: CPU ≈ 0.3 TFLOPS sustained, iGPU via DirectML ≈ 1 TFLOPS sustained (both to be measured).

| Config | Params | Train tokens | FLOPs | CPU @0.3 TF | iGPU @1 TF | Train memory (weights+grads+AdamW) |
|---|---|---|---|---|---|---|
| nano | 1.3M | 25M | 2.0e14 | ~12 min | ~5 min | <0.1 GB |
| micro | 13.8M | 300M | 2.5e16 | ~23 h | ~7 h | ~0.2 GB (+activations) |
| small | 33.6M | 800M | 1.6e17 | ~6 days | ~2 days | ~0.5 GB (+activations) |
| base | 110M | 2.2B | 1.5e18 | ~56 days | ~17 days | ~1.8 GB (+activations) |

**Conclusions**
- **Compute is the bottleneck, not RAM.** 28 GB holds every config above comfortably.
- **nano and micro are realistic locally.** small is feasible as a multi-day run with the laptop plugged in and well ventilated. base is impractical locally and would need rented GPU time (roughly 3–6 h on a single modern data-centre GPU, *estimate*).
- Laptop thermals will throttle sustained runs. The trainer must checkpoint often and resume cleanly.

## 4. Storage budget

| Item | Size |
|---|---|
| Raw datasets (TinyStories, Wikipedia subset, FineWeb-Edu shards, code subset, SFT sets) | 20–40 GB |
| Tokenized shards (uint16, 2 bytes/token, ~1.5B tokens) | ~3 GB |
| Checkpoints (small: ~135 MB weights, ~400 MB resumable; keep latest + best + milestones) | 3–5 GB |
| Backups of key checkpoints | 2–5 GB |
| Python env (torch, PySide6, Playwright browsers, etc.) | 5–8 GB |
| Voice/vision models (local STT/TTS, OCR) | 1–3 GB |
| **Total** | **~35–65 GB of the 146 GB free** |

⚠ **The repository sits inside OneDrive.** Large data must go to `C:\ULTRON_DATA\` (outside OneDrive). Otherwise OneDrive will try to sync tens of GB and slow the machine. This is set in `config/paths.yaml` and enforced by `.gitignore`.

## 5. Phase 1 measured results (2026-12-06, on AC power)

Script: `scripts/benchmark_hardware.py`. Raw results: `documentation/benchmarks/hardware_benchmark.jsonl`. Each training benchmark is 8 timed steps after 2 warm-up steps, on a minimal benchmark Transformer of the same size as each config.

### Matmul throughput (2048×2048, TFLOPS)
| Backend | fp32 | bf16 | fp16 |
|---|---|---|---|
| CPU, 8 threads | 0.29 | 0.64 | no fast kernel: stalls for minutes |
| CPU, 16 threads | 0.37 | 0.90 | no fast kernel |
| Radeon 780M, DirectML | 0.78 | **crashes the process** (unsupported) | 1.57 |

### Training throughput (tokens/second, forward + backward + AdamW)
| Setup | nano 1.35M | micro 14.0M | small 34.1M |
|---|---|---|---|
| CPU 8 threads, fp32 | 9,239 | 1,568 | 557 |
| CPU 16 threads, fp32 | n/a | 1,944 | n/a |
| 780M DirectML, fp32, PyTorch AdamW | 9,325 | 1,518 | 523 |
| 780M DirectML, fp32, basic-ops AdamW | n/a | 1,767 | 533 |
| **CPU 16 threads, bf16 autocast** | n/a | **4,958** | **1,853** |

### Findings
- **Winner: CPU, 16 threads, bfloat16 mixed precision.** It trains micro 2.6× and small 3.3× faster than fp32, using 0.47–0.49 effective TFLOPS.
- **The 780M is not worth using for training right now.** Its raw fp32 matmul is 2× the CPU, but real training runs at CPU-fp32 speed. Likely causes: DirectML per-kernel overhead on many small ops, and PyTorch's AdamW needing an op (`lerp`) that DirectML lacks, so it falls back to the CPU. A basic-ops AdamW removed the fallback but gained only ~15%. DirectML also ships an old PyTorch (2.4.1) and cannot do bf16, and its fp16 training would need manual loss scaling.
- **ROCm for the 780M (gfx1103) on Windows was not tested.** It is not on AMD's official support lists. Revisit only if AMD adds it.
- The 780M stays useful for **inference** experiments later, where fp16 at 1.57 TFLOPS may help.

### Revised training times (measured throughput, CPU bf16)
> Update (Phase 3): with ULTRON's real components (RoPE, RMSNorm, SwiGLU) micro trains at ~4,000 tokens/s, about 20% below this benchmark. Add ~25% to the times below.

| Config | Tokens | Time |
|---|---|---|
| nano | 25M | ~30–45 min |
| micro | 150M | ~8.5 h (an overnight run) |
| micro | 300M | ~17 h |
| small | 800M | ~5 days continuous |
| base | 2.2B | ~2+ months: not viable locally |

## 6. Phase 1 benchmark plan (completed)
1. Create `C:\ULTRON_DATA\` and a Python 3.12 venv.
2. Install CPU PyTorch, NumPy and pytest. Record versions.
3. Matmul throughput (fp32, bf16) on CPU at 1–16 threads.
4. Install torch-directml and run the same matmul plus a forward/backward pass of the nano model. Check operator coverage and numerical agreement with CPU.
5. Check for AMD Windows PyTorch/ROCm support for gfx1103 and record the result.
6. Time 100 training steps of nano and micro on each working backend, then replace the estimates above with measured tokens/s.
