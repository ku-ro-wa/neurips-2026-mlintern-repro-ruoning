# RaPO (2605.09640) full 10-task run, seed 1996, RaPO arm: Colab A100-80GB (2026-12-09/10): COMPLETED rc0

- **Hardware:** Colab `NVIDIA A100-SXM4-80GB`, 167 GiB RAM (~13.1 CU/h), script total **16,409 s = 4.558 h** (~59.7 CUs).
- **Scripts:** `prep/rapo/hf_job_rapo.sh` wrapping `prep/rapo/run_probe_h100.sh` (`RAPO_MAX_TASKS=0 SEED=1996 ARM=rapo ROLLOUT_GPU_UTIL=0.50`). Verified `cil_cfg.json`: `class_order_seed=1996, ctan.enable=true, retention_reward.enable=true, anchor_ref.activate_from_task=2`.
- **Archive:** Full raw bundle in private HF dataset `Ruo-ning/rapo-repro-runs` under `rapo_s1996/rapo_s1996_bundle.tar.gz`.

## Results (upstream metrics; eval sampled at T=0.6)

| Task | `last_acc` | `average_acc` | `FR` | wall s | train s | eval+other s | peak VRAM MiB | torch res GB | resp len mean / max |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 90.97 | 90.97 | — | 792* | 368 | 424* | 56,264 | 60.06 | 80.8 / 1784 |
| 2 | 90.08 | 90.53 | 0.00 | 671 | 345 | 326 | 57,754 | 65.17 | 76.9 / 607 |
| 3 | 89.81 | 90.29 | 0.00 | 815 | 362 | 453 | 58,378 | 65.17 | 80.5 / 596 |
| 4 | 90.60 | 90.37 | 0.60 | 1,015 | 424 | 591 | 64,826 | 65.17 | 94.5 / 1417 |
| 5 | 89.70 | 90.23 | 0.76 | 1,134 | 436 | 698 | 67,772 | 65.44 | 96.4 / 980 |
| 6 | 88.94 | 90.02 | 1.77 | 1,723 | 483 | 1,240 | 70,716 | 76.08 | 102.0 / 2048 |
| 7 | 89.01 | 89.87 | 2.06 | 1,831 | 497 | 1,334 | 73,974 | 76.08 | 110.8 / 1769 |
| 8 | 84.73 | 89.23 | 6.38 | 2,462 | 565 | 1,897 | 68,506 | 76.08 | 126.4 / 2048 |
| 9 | 84.11 | 88.66 | 6.36 | 2,828 | 621 | 2,207 | 70,770 | 77.45 | 131.3 / 2048 |
| 10 | **84.55** | **88.25** | **5.48** | 2,839 | 610 | 2,229 | 81,120 | 78.12 | 126.5 / 2048 |

\* Task 1 includes run init (Ray + FSDP + vLLM + anchor).

- **Final:** `last_acc = 84.55%`, `average_acc = 88.25%`, `forgetting_rate = 5.48%` — both inside ±1σ of paper Table 1 (`85.92 ± 1.82%` / `4.69 ± 1.71%`).
- **Health:** Peak VRAM `81,120 / 81,920 MiB` (`78.12 GB` torch reserved at T10), zero OOMs. Moderate response-length growth (`81 → 131` tokens mean, occasional `2048` cap hits in T6/T8–10).
