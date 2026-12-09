# RaPO (2605.09640) full 10-task sequential GRPO baseline, seed 1990: Lor 1×H100 (provisioned H200 141GB) (2026-12-09): COMPLETED rc0

- **VM:** `91491e3f-e05a-43c2-bef2-7dcb2c47ba94` (`rapo-grpo-s1990-r2`, requested 1×H100 80GB / provisioned `NVIDIA H200` 141 GiB, 8 vCPU, 96 GiB RAM, `$4.906/h`): running `2026-12-09T05:50:00Z`, job launched `06:06:18Z`, deleted automatically by local watchdog at `2026-12-09T08:48:47Z` (**2.980 h, `$14.62`**; includes ~16 min idle wait before launch after previous CLI tool-call error). Lor balance after deletion: **`$9.99`** (`lor vm list` empty).
- **Scripts:** `prep/rapo/run_probe_h100.sh` (unchanged, `RAPO_MAX_TASKS=0 SEEDS=1990 ARM=grpo RAPO_CFG=/root/rapo-work/grpo_cfg.json`), launched detached by `prep/rapo/launch_grpo_s1990.sh`, monitored by `prep/rapo/vm_hf_uploader.sh` (pushing live status to private HF dataset `Ruo-ning/rapo-repro-runs`) and local detached watchdog `prep/rapo/watch_and_finish_grpo_s1990.sh`. `prep/rapo/summarize_grpo_s1990.py` wrote `runs/rapo/grpo_s1990/summary_s1990.json`.
- **Arm config (`prep/rapo/grpo_cfg.json`, verified in `cil_cfg.json`):** `ctan.enable=false`, `retention_reward.enable=false`, `anchor_ref.activate_from_task=999`, standard GRPO KL loss kept (`algorithm.kl_coef=2e-3`). Same hyperparameters as RaPO `s1990`: `NUM_GPUS=1`, `rollout_batch_size=8`, `global_batch_size=8`, `micro=4/4`, `n=8`, `2 epochs`, `prompt_seen_labels=true`, `gpu_memory_utilization=0.55`, `--save_task_ckpt none`, plus the 4 dependency pins.
- **Logs:** local `logs/` (`timings.tsv`, `vram.csv`, `hostmem_used_mib.log`, `grpo_inr_s1990.log.gz`, `summary_grpo_s1990.json`, `task_metrics_grpo_s1990.log`, `pip_freeze.txt`), `run_grpo_s1990.log.gz`, and `out/` (per-task configs, `experiment_log.jsonl`, `generations.log`; no checkpoints).

## Results (upstream metrics; eval sampled at T=0.6)

| Task | GRPO `last_acc` | RaPO `last_acc` | GRPO `avg_acc` | GRPO `FR` | RaPO `FR` | wall s | train s | eval+other s | peak RAM MiB | resp len mean/max |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 91.62 | 91.02 | 91.62 | — | — | 484* | 206 | 278* | 51,513 | 75 / 505 |
| 2 | 92.05 | 90.66 | 91.83 | 0.00 | 0.00 | 387 | 176 | 211 | 53,297 | 83 / 431 |
| 3 | 91.89 | 90.53 | 91.85 | 0.00 | 0.00 | 443 | 185 | 258 | 53,627 | 70 / 840 |
| 4 | 90.99 | 90.87 | 91.64 | 1.80 | 0.33 | 697 | 211 | 486 | 54,215 | 157 / 1153 |
| 5 | 88.58 | 90.18 | 91.03 | 3.97 | 1.50 | 857 | 277 | 581 | 54,117 | 238 / 2048 |
| 6 | 88.57 | 88.46 | 90.62 | 3.92 | 3.60 | 946 | 278 | 668 | 54,208 | 230 / 2048 |
| 7 | 85.50 | 84.93 | 89.89 | 8.12 | 8.29 | 1215 | 304 | 911 | 54,463 | 253 / 2048 |
| 8 | 81.20 | 83.35 | 88.80 | 11.56 | 9.59 | 1388 | 297 | 1091 | 54,810 | 185 / 2048 |
| 9 | 77.48 | 81.74 | 87.54 | 14.63 | 10.96 | 1494 | 291 | 1204 | 55,594 | 185 / 1191 |
| 10 | **78.18** | **84.18** | 86.61 | **14.62** | **8.33** | 1503 | 315 | 1188 | 55,155 | 170 / 1408 |

\* Task 1 includes run init (Ray + FSDP + vLLM).

## Paired seed `1990` summary vs. paper Table 1

| Metric (Task 10) | Our RaPO (`s1990`) | Our GRPO (`s1990`) | Our RaPO − GRPO | Paper Table 1 (3 orders) | Paper RaPO − GRPO |
|---|---:|---:|---:|---:|---:|
| **`last_acc` (%)** | **84.18** | **78.18** | **+6.00 pp** | 85.92 ± 1.82 vs. 74.67 ± 1.27 | +11.25 pp |
| **`forgetting_rate` (%)** | **8.33** | **14.62** | **−6.29 pp** | 4.69 ± 1.71 vs. 20.02 ± 4.91 | −15.33 pp |
| **`average_acc` (%)** | 87.59 | 86.61 | +0.98 pp | — | — |

### Key findings
1. **Direction matches the paper on paired seed `1990`:** RaPO beats sequential GRPO by **+6.00 pp** on final `last_acc` (well above the organizer's 2 pp falsification threshold) and cuts forgetting by **−6.29 pp** (`8.33%` vs. `14.62%`). Early tasks collapse hardest under GRPO (`T1: 91.6→47.3%`, `T2: 90.4→53.6%`), whereas RaPO retains `T1: 59.3%`, `T2: 75.9%`.
2. **Smaller gap than paper Table 1 (single seed):** Both arms sit inside the same ordering as Table 1, with our RaPO slightly lower (`84.18` vs `85.92 ± 1.82`, forgetting `8.33` vs `4.69 ± 1.71`) and our GRPO slightly higher (`78.18` vs `74.67 ± 1.27`, forgetting `14.62` vs `20.02 ± 4.91`), giving roughly half the paper's gap on this single seed.
3. **High stochastic RL variance across identical-seed reruns:** Compare this clean run against our expired partial GRPO `s1990` attempt 1 (`prep/logs/rapo/grpo_s1990_partial_notes.md`, identical class order `1990` and `cil_cfg.json`): attempt 1 stayed at `mean=92.7` tokens and reached `86.04%` (`FR=6.96%`) at Task 8, whereas this clean rerun grew to `mean=230–253` tokens in Tasks 5–7 and dropped to `81.20%` (`FR=11.56%`) at Task 8 and `78.18%` (`FR=14.62%`) at Task 10. Multi-seed evaluation (`1993`, `1996`) is needed for a full-claim verdict.
4. **Timings & health:** Env install 63 s, dataset 68 s, model download 15 s, run total **9,420 s (2 h 37 min)** (train 2,540 s; eval+other 6,880 s — **73% of wall time is evaluation**). Peak host RAM `55,594 MiB` (`54.3 / 96 GiB`), peak VRAM `95,074 MiB` on H200 141 GB (`torch` reserved `74.02 GB`). Zero OOMs, zero prompt clipping.
