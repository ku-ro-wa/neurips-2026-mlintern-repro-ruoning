# RaPO (2605.09640) full 10-task run, seed 1993, RaPO arm: HF Jobs `a100-large` (2026-12-09): COMPLETED rc0

- **Job:** `Ruo-ning/6b192a586c8590431153b4fc` (`rapo-s1993`, HF Jobs `a100-large`: 1× `NVIDIA A100-SXM4-80GB`, 12 vCPU, 142 GB RAM, `$2.50/h`): started `2026-12-09T10:15:58Z`, finished `2026-12-09T13:01:10Z` (**9,912 s = 2.753 h, `$6.88`**; ~`$9.52` HF balance remaining).
- **Scripts:** `prep/rapo/hf_job_rapo.sh` wrapping `prep/rapo/run_probe_h100.sh` (`RAPO_MAX_TASKS=0 SEED=1993 ARM=rapo ROLLOUT_GPU_UTIL=0.50`). Summarized by `prep/rapo/summarize_run.py` into `runs/rapo/rapo_s1993/summary_s1993.json`.
- **Settings:** Same algorithm and hyperparameters as `rapo_s1990` (`NUM_GPUS=1`, `rollout_batch_size=8`, `global_batch_size=8`, `micro=4/4`, `n=8`, `2 epochs`, `kl=2e-3`, upstream `rapo_cfg.json`, `--save_task_ckpt none`, 4 dependency pins), with `worker.rollout.gpu_memory_utilization=0.50` for extra VRAM headroom on 80 GB A100.
- **Archive:** Full raw bundle (`logs/`, `out/`, `run_console.log`, `status_latest.txt`, no checkpoints) stored in private HF dataset `Ruo-ning/rapo-repro-runs` under `rapo_s1993/rapo_s1993_bundle.tar.gz`.

## Results (upstream metrics; eval sampled at T=0.6)

| Task | `last_acc` | `average_acc` | `FR` | wall s | train s | eval+other s | peak VRAM MiB | torch res GB | resp len mean / max |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 92.31 | 92.31 | — | 673* | 356 | 317* | 55,092 | 59.91 | 71.6 / 403 |
| 2 | 91.34 | 91.82 | 0.00 | 483 | 312 | 171 | 56,584 | 59.91 | 54.1 / 205 |
| 3 | 90.03 | 91.23 | 0.00 | 629 | 316 | 312 | 56,576 | 59.90 | 58.5 / 286 |
| 4 | 90.25 | 90.98 | 0.42 | 723 | 359 | 364 | 62,428 | 59.98 | 59.8 / 389 |
| 5 | 90.71 | 90.93 | 0.58 | 844 | 369 | 475 | 65,092 | 62.68 | 57.3 / 391 |
| 6 | 90.19 | 90.81 | 0.86 | 869 | 380 | 489 | 68,200 | 65.50 | 57.7 / 511 |
| 7 | 90.09 | 90.70 | 1.22 | 1,087 | 407 | 680 | 71,140 | 68.37 | 60.8 / 564 |
| 8 | 89.04 | 90.50 | 1.73 | 1,225 | 427 | 798 | 58,888 | 70.18 | 61.9 / 690 |
| 9 | 88.12 | 90.23 | 2.85 | 1,456 | 456 | 1,000 | 57,618 | 70.18 | 60.6 / 816 |
| 10 | **86.68** | **89.88** | **4.58** | 1,620 | 458 | 1,162 | 56,526 | 70.18 | 56.4 / 660 |

\* Task 1 includes run init (Ray + FSDP + vLLM + anchor).

## Comparison vs. `rapo_s1990` and Paper Table 1

| Metric (Task 10) | `rapo s1990` | `rapo s1993` | 2-Seed Mean | Paper Table 1 (3 orders) |
|---|---:|---:|---:|---:|
| **`last_acc` (%)** | 84.18 | **86.68** | **85.43** | 85.92 ± 1.82 |
| **`forgetting_rate` (%)** | 8.33 | **4.58** | **6.46** | 4.69 ± 1.71 |
| **`average_acc` (%)** | 87.59 | **89.88** | **88.73** | — |

### Key findings
1. **Direct match to Table 1:** `rapo s1993` lands squarely on the paper's Table 1 mean (`86.68%` vs. `85.92 ± 1.82%`; forgetting `4.58%` vs. `4.69 ± 1.71%`). Across our first 2 seeds (`1990`, `1993`), RaPO averages **85.43% `last_acc`** and **6.46% `FR`**.
2. **No response-length explosion on `s1993`:** Unlike `s1990` (where mean response length grew 8× from `76 → 605` tokens and hit the `2048` cap), `s1993` stayed concise throughout (`54–72` tokens mean, `816` max, zero clipping). That kept both forgetting low (`T1: 92.3 → 83.4%`, vs. `91.0 → 59.3%` on `s1990`) and runtime fast.
3. **Cost & health on HF Jobs `a100-large`:** Env install `66 s`, dataset `29 s`, model download `11 s`, run total **9,615 s (2 h 40 min)**, billed job time **2.753 h = `$6.88`** (~half Lor's `$13.86`). Peak VRAM `71,140 MiB` (`70.18 GB` torch reserved out of `80 GB`, ~10 GB headroom). Zero OOMs, zero prompt/response clipping.
