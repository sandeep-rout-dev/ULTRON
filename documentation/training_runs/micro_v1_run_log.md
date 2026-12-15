# ULTRON-micro v1: run log

Run folder: `C:\ULTRON_DATA\checkpoints\micro_v1` · Config: `config/train/micro_v1.yaml`

Results and conclusions: [micro_v1.md](micro_v1.md)

## Timeline (2026-12-06 to 2026-12-07)
| Time | Step | Event |
|---|---|---|
| 02:14 | 0 | Started: 150M-token plan (9,155 steps), data `shards/micro_v1` |
| 02:38 | 344 | Stopped by the user (STOP file) |
| 02:40 | 344 | Resumed |
| 03:54 | 1,318 | Stopped to extend the run: user chose 3x = **450M tokens (27,465 steps)**. New data `shards/micro_v1_450m`: same tokenizer and split, each source's original tokens are the start of its new, longer section, and the **original validation files were kept** so scores stay comparable |
| 03:55 | 1,318 | Resumed on 450M data |
| 04:03 | 1,437 | Stopped for speed benchmarks (user asked to make training faster) |
| 04:11 | 1,437 | Resumed with fused AdamW in the config (found on 2026-12-15: loading the checkpoint silently put the old setting back, so the rest of the run used the ordinary AdamW; same results, 2–9% slower. Fixed in the trainer) |
| 04:13 | 1,455 | Stopped to add the power-throttling opt-out (first attempt had a handle bug, fixed) |
| 04:13 | 1,455 | Resumed; opt-out applied to the running process at ~04:21 |
| 6 Dec ~23:00–23:30 | 17,125–17,275 | Slowed to 666 tokens/s while ffmpeg used ~9 CPU threads. Recovered when it ended |
| 7 Dec ~10:05–11:19 | 26,400–26,575 | Slowed to 244 tokens/s during video renders (13 workers, RAM down to 3.5 GB free). Recovered when they ended; no process priority was changed |
| 7 Dec 12:20 | 27,465 | **Finished.** Final checkpoint backed up to `C:\ULTRON_DATA\backups\micro_v1\latest-20261207-122145` and verified |

Each stop saved a resumable checkpoint first. No progress was lost.

## Speed investigation
Measurements: `documentation/benchmarks/training_speed.jsonl`

| Finding | Result |
|---|---|
| Batch shape 8×4 (current) vs 16×2 vs 4×8 | 16×2 is 11% slower; 4×8 is within noise. Kept 8×4 |
| Threads 16 vs 12 | 16 is 26% faster. Kept 16 |
| Fused AdamW | +2–9% in every paired comparison, identical results (tested). **Enabled** (`fused_adamw: true`) |
| Windows "Best performance" power mode | No gain in testing. **Reverted to Balanced** (your original setting) |
| torch.compile | Needs a C++ compiler (Visual Studio Build Tools, several GB). Not installed. Possible future option |
| **Root cause of the 4,000 → 2,750 tokens/s drop** | Windows 11 power throttling (EcoQoS) slows background processes once the user is away. **Fixed:** the training process opts itself out (`disable_power_throttling()` in `scripts/pretrain.py`). This affects only that process, needs no admin rights, and changes no system setting |

Result: **~4,250–4,300 tokens/s** (was ~2,750 after you went to bed, ~4,000 before). The whole run averaged ~3,780 tokens/s, because other heavy programs shared the CPU at times.

## System changes made
| Change | State now |
|---|---|
| Power mode set to "Best performance" for a test | **Reverted** to Balanced (same as before) |
| Power throttling | Disabled only for the training process, ends when it exits |
| Sleep on AC power | Unchanged: it was already "Never" |
| App keep-awake hold | Requested while training runs (prevents idle sleep only) |

Nothing was installed, deleted or permanently changed on the system.
