# RaPO (2605.09640) full 10-task sequential GRPO baseline, seed 1996: Colab A100-80GB (2026-12-10): COMPLETED rc0

- **Hardware:** Colab `NVIDIA A100-SXM4-80GB`, 167 GiB RAM (~13.1 CU/h), script total **7,966 s = 2.213 h** (~29.0 CUs; env/data/model cached from `rapo_s1996`).
- **Scripts:** `prep/rapo/hf_job_rapo.sh` wrapping `prep/rapo/run_probe_h100.sh` (`RAPO_MAX_TASKS=0 SEED=1996 ARM=grpo RAPO_CFG=/root/rapo-work/grpo_cfg.json ROLLOUT_GPU_UTIL=0.50`). Verified `cil_cfg.json`: `class_order_seed=1996, ctan.enable=false, retention_reward.enable=false, anchor_ref.activate_from_task=999`.
- **Archive:** Full raw bundle in private HF dataset `Ruo-ning/rapo-repro-runs` under `grpo_s1996/grpo_s1996_bundle.tar.gz`.

## Results (upstream metrics; eval sampled at T=0.6)

| Task | GRPO `last_acc` | RaPO `last_acc` | GRPO `avg_acc` | GRPO `FR` | RaPO `FR` | wall s | train s | eval+other s | peak VRAM MiB | resp len mean / max |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 92.42 | 90.97 | 92.42 | — | — | 776* | 369 | 407* | 57,066 | 79.3 / 1784 |
| 2 | 92.75 | 90.08 | 92.59 | 0.00 | 0.00 | 477 | 281 | 196 | 57,072 | 49.6 / 346 |
| 3 | 92.95 | 89.81 | 92.71 | 0.99 | 0.00 | 548 | 283 | 265 | 56,120 | 38.1 / 313 |
| 4 | 92.82 | 90.60 | 92.73 | 1.18 | 0.60 | 678 | 295 | 383 | 57,084 | 41.5 / 457 |
| 5 | 91.15 | 89.70 | 92.42 | 1.73 | 0.76 | 705 | 332 | 374 | 62,948 | 52.8 / 369 |
| 6 | 90.53 | 88.94 | 92.10 | 2.56 | 1.77 | 847 | 342 | 505 | 66,190 | 56.4 / 421 |
| 7 | 90.04 | 89.01 | 91.81 | 3.07 | 2.06 | 833 | 345 | 488 | 56,700 | 47.8 / 190 |
| 8 | 88.75 | 84.73 | 91.43 | 4.17 | 6.38 | 959 | 368 | 590 | 57,900 | 53.3 / 555 |
| 9 | 86.13 | 84.11 | 90.84 | 6.83 | 6.36 | 1,015 | 391 | 624 | 57,178 | 58.6 / 368 |
| 10 | **81.12** | **84.55** | **89.86** | **12.49** | **5.48** | 1,101 | 414 | 687 | 67,148 | 47.9 / 2048 |

\* Task 1 includes run init (Ray + FSDP + vLLM).

- **Paired `s1996` RaPO − GRPO:** **+3.43 pp `last_acc`**, **−7.01 pp `forgetting_rate`**, **−1.62 pp `average_acc`**. Notably, GRPO stayed ahead of RaPO on `last_acc` through Tasks 1–9 (`86.13%` vs `84.11%` at T9) before dropping −5.0 pp on Task 10 (`T1: 75.3→55.8%`, `T2: 76.2→62.8%`).
- **Health:** Peak VRAM `67,148 / 81,920 MiB` (`65.50 GB` torch reserved), concise responses (`38–59` tokens mean in Tasks 2–10), zero OOMs.
