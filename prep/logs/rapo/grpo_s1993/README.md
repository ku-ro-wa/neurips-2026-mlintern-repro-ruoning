# RaPO (2605.09640) full 10-task sequential GRPO baseline, seed 1993: HF Jobs `a100-large` (2026-12-09): COMPLETED rc0

- **Job:** `Ruo-ning/6b195f6c126924c4c852b89b` (`grpo-s1993`, HF Jobs `a100-large`: 1× `NVIDIA A100-SXM4-80GB`, 12 vCPU, 142 GB RAM, `$2.50/h`): started `2026-12-09T14:16:10Z`, finished `2026-12-09T16:08:01Z` (**6,710 s = 1.864 h, `$4.66`**; ~`$4.86` HF balance remaining).
- **Scripts:** `prep/rapo/hf_job_rapo.sh` wrapping `prep/rapo/run_probe_h100.sh` (`RAPO_MAX_TASKS=0 SEED=1993 ARM=grpo RAPO_CFG=/root/rapo-work/grpo_cfg.json ROLLOUT_GPU_UTIL=0.50`). Summarized by `prep/rapo/summarize_run.py` into `runs/rapo/grpo_s1993/summary_s1993.json`.
- **Arm config (verified in `cil_info/cil_cfg.json` & `task_10/experiment_log.jsonl`):** `ctan.enable=false`, `retention_reward.enable=false`, `anchor_ref.activate_from_task=999`, standard GRPO KL loss kept (`algorithm.kl_coef=2e-3` against frozen pretrained `Qwen2-VL-2B-Instruct`, matching `image_cls_cil_rapo.py`). No `retention_drift` or `retention_reward` keys logged; `critic.rewards == critic.score`.
- **Archive:** Full raw bundle stored in private HF dataset `Ruo-ning/rapo-repro-runs` under `grpo_s1993/grpo_s1993_bundle.tar.gz`.

## Results (upstream metrics; eval sampled at T=0.6)

| Task | GRPO `last_acc` | RaPO `last_acc` | GRPO `avg_acc` | GRPO `FR` | RaPO `FR` | wall s | train s | eval+other s | peak VRAM MiB | resp len mean / max |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 92.31 | 92.31 | 92.31 | — | — | 682* | 349 | 333* | 55,092 | 65.7 / 440 |
| 2 | 92.29 | 91.34 | 92.30 | 0.00 | 0.00 | 388 | 258 | 130 | 55,074 | 36.4 / 163 |
| 3 | 91.91 | 90.03 | 92.17 | 0.00 | 0.00 | 488 | 272 | 216 | 57,454 | 40.4 / 267 |
| 4 | 91.53 | 90.25 | 92.01 | 0.87 | 0.42 | 531 | 277 | 254 | 60,224 | 40.3 / 285 |
| 5 | 91.47 | 90.71 | 91.90 | 0.96 | 0.58 | 591 | 299 | 292 | 57,252 | 41.2 / 280 |
| 6 | 90.64 | 90.19 | 91.69 | 1.65 | 0.86 | 618 | 309 | 309 | 57,632 | 39.4 / 123 |
| 7 | 89.13 | 90.09 | 91.33 | 3.72 | 1.22 | 660 | 311 | 349 | 59,020 | 27.4 / 87 |
| 8 | 89.38 | 89.04 | 91.08 | 2.95 | 1.73 | 721 | 324 | 397 | 60,912 | 27.5 / 72 |
| 9 | 89.35 | 88.12 | 90.89 | 3.12 | 2.85 | 807 | 349 | 458 | 55,220 | 30.8 / 520 |
| 10 | **87.65** | **86.68** | **90.57** | **4.97** | **4.58** | 894 | 361 | 533 | 54,950 | 34.3 / 87 |

\* Task 1 includes run init (Ray + FSDP + vLLM).

## Paired seed `1993` & 2-seed (`1990` + `1993`) summary vs. paper Table 1

| Metric (Task 10) | `s1990` RaPO vs GRPO | **`s1993` RaPO vs GRPO** | **2-Seed Mean RaPO vs GRPO** | **2-Seed RaPO − GRPO** | Paper Table 1 (3 orders) | Paper RaPO − GRPO |
|---|---:|---:|---:|---:|---:|---:|
| **`last_acc` (%)** | 84.18 vs 78.18 (+6.00) | **86.68 vs 87.65 (−0.97)** | **85.43 vs 82.92** | **+2.52 pp** | 85.92 ± 1.82 vs 74.67 ± 1.27 | +11.25 pp |
| **`forgetting_rate` (%)** | 8.33 vs 14.62 (−6.29) | **4.58 vs 4.97 (−0.39)** | **6.46 vs 9.80** | **−3.34 pp** | 4.69 ± 1.71 vs 20.02 ± 4.91 | −15.33 pp |
| **`average_acc` (%)** | 87.59 vs 86.61 (+0.98) | **89.88 vs 90.57 (−0.69)** | **88.73 vs 88.59** | **+0.14 pp** | — | — |

### Key findings
1. **Sequential GRPO beat RaPO on seed `1993`:** With `ctan`, `retention_reward`, and `anchor_ref` all verified disabled (leaving standard GRPO with `kl_coef=2e-3` to the frozen pretrained ref), GRPO reached **`87.65%` `last_acc`** and **`4.97%` `FR`** — **+0.97 pp higher** than paired `rapo s1993` (`86.68%` / `4.58%` FR), and **+12.98 pp above** the paper's Table 1 GRPO baseline (`74.67 ± 1.27%`).
2. **Concise responses track low forgetting across both arms:** `grpo s1993` stayed at `27–41` mean tokens (Tasks 2–10; max `87` at Task 10, zero clipping), mirroring `rapo s1993` (`54–72` mean tokens) and `grpo s1990` attempt 1 (`92.7` tokens, `86.04%` at T8). Only runs that underwent response-length inflation (`rapo s1990` → `605` tok, `grpo s1990` clean rerun → `230–253` tok) suffered large forgetting.
3. **Important baseline-protocol hypothesis to investigate:** Because `LMMMEng/RaPO` ships no separate sequential-GRPO launcher, running GRPO via `image_cls_cil_rapo.py` keeps the KL `ref` frozen at the original pretrained `Qwen2-VL-2B-Instruct` across all 10 tasks (rather than resetting `ref` to task `t−1` or setting `kl_coef=0`). Even so, the exact same config dropped to `78.18%` on `s1990` attempt 2 while hitting `87.65%` on `s1993`. Seed `1996` (currently running on Colab) + a `kl_coef=0` or per-task-ref check will separate genuine falsification from KL-ref protocol mismatch.
4. **Timings & health:** Env install `50 s`, dataset `28 s`, model download `12 s`, run total **6,386 s (1 h 46 min)**, billed job time **1.864 h = `$4.66`**. Peak VRAM `60,912 MiB` (`60.0 GB` torch reserved), zero OOMs, zero clipping.
