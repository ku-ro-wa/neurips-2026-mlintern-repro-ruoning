# RaPO (2605.09640) full 10-task run, seed 1990, RaPO arm: Lor 1xH100 (2026-12-08): COMPLETED rc0

- VM `be28b074-10c9-46a9-9249-78a30f3b1c0e` (rapo-s1990, 1xH100 80GB, 8 vCPU, 96 GiB, $4.906/h): running
  17:14:58Z, deleted 20:04:28Z (2.825 h, **$13.86**). Lor balance after deletion: **$47.61** (this also reflects the
  ADAS VM that ran at the same time).
- Scripts: `prep/rapo/run_probe_h100.sh` (unchanged, `RAPO_MAX_TASKS=0 SEEDS=1990 ARM=rapo`), launched detached by
  `prep/rapo/launch_full_s1990.sh` and monitored with `prep/rapo/status_s1990.sh` (every ~10 min through
  `lor vm exec`). `prep/rapo/summarize_s1990.py` writes `runs/rapo/rapo_s1990/summary_s1990.json`.
- Settings are the same as the probe: NUM_GPUS=1, rollout_batch 8, global_batch 8, micro 4/4, n=8, 2 epochs, kl 2e-3,
  `rapo_cfg.json`, vLLM gpu_memory_utilization 0.55, `--save_task_ckpt none`, plus the 4 dependency pins.
- Logs: `logs/` (timings.tsv, vram.csv at 5 s, hostmem_used_mib.log at 10 s, full timestamped run log `.gz`, upstream
  summary and task_metrics, pip_freeze), `run_s1990.log.gz` (console), and `out/` (per-task config, experiment_log.jsonl,
  generations.log, ema_online_stats.json; no checkpoints).

## Results (upstream metrics; eval sampled at T=0.6)

| Task | last_acc | average_acc | FR | wall s | train s | eval+other s | peak host RAM MiB | peak VRAM MiB | resp len mean/max |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 91.02 | 91.02 | – | 503* | 213 | 290* | 51,365 | 60,798 | 76 / 505 |
| 2 | 90.66 | 90.84 | 0.00 | 365 | 218 | 147 | 62,362 | 62,076 | 73 / 651 |
| 3 | 90.53 | 90.73 | 0.00 | 456 | 226 | 230 | 63,072 | 61,970 | 83 / 564 |
| 4 | 90.87 | 90.77 | 0.33 | 657 | 274 | 383 | 63,532 | 66,242 | 113 / 1197 |
| 5 | 90.18 | 90.65 | 1.50 | 834 | 320 | 514 | 63,747 | 71,922 | 153 / 1546 |
| 6 | 88.46 | 90.29 | 3.60 | 1006 | 382 | 624 | 63,695 | 67,952 | 236 / 2048 |
| 7 | 84.93 | 89.52 | 8.29 | 1375 | 392 | 982 | 63,830 | 61,824 | 328 / 2048 |
| 8 | 83.35 | 88.75 | 9.59 | 1448 | 486 | 962 | 63,889 | 78,912 | 429 / 2048 |
| 9 | 81.74 | 87.97 | 10.96 | 1479 | 497 | 982 | 64,430 | 77,372 | 514 / 2048 |
| 10 | **84.18** | 87.59 | **8.33** | 1790 | 568 | 1222 | 64,518 | 73,782 | 605 / 2048 |

\* Task 1 includes the run init (Ray + FSDP + vLLM + anchor, ~118 s in the probe).

**Final vs paper Table 1 (RaPO, ImageNet-R 10-task, mean ± std over 3 orders):** last_acc 84.18 vs 85.92 ± 1.82
(inside 1 std); forgetting 8.33 vs 4.69 ± 1.71 (~2.1 std higher). This is one seed, so no verdict yet.
Task 1 drops the most (91.0 → 59.3 by Task 10); most of the forgetting comes from Tasks 6–9.

## Health checks
- **Host RAM** peaked at 64,518 MiB (63.0 of 96 GiB), flat at ~62.4–64.5k MiB from Task 2 to Task 10, with no late-task creep. 96 GiB is comfortable.
- **VRAM**: peak 78.9 GB used out of 80 GB (Task 8; torch-reserved 77.7 GB in Task 10). There was no OOM, but there is only ~1 GB of
  headroom. If a later seed or the GRPO arm OOMs, lower `worker.rollout.gpu_memory_utilization` to 0.5.
- **Prompt length**: max 836 tokens (limit 2048) and clip_ratio 0 throughout, so prompts are never truncated.
- **Response length grows ~8x across tasks** (mean 76 → 605 tokens). From Task 6 on, a few rollouts hit
  `max_response_length=2048` (clip_ratio ≤ 4.7% per step, usually 0). This growth is why later tasks are slower and why the
  probe extrapolation (86 min) underestimated the run.

## Timings
Env install 48 s (cold), dataset 82 s, model download 25 s. Run total **9,921 s (2 h 45 min)**; script total 10,077 s.
Train is 3,576 s and eval/other is 6,345 s; eval dominates in late tasks (cumulative seen-class test sets plus longer responses).

## Projection for the remaining 5 runs (RaPO s1993/s1996, GRPO s1990/s1993/s1996)
- Per run, about 2.8 h of VM time including setup and copy-back → **≈ $14 per run** at $4.906/h. If response lengths behave
  similarly, the GRPO arm should cost about the same; it could be shorter or longer, since response growth may be arm-specific.
- 5 runs ≈ 14 h ≈ **$70**, which is more than the current balance of $47.61. The balance covers about 3 more runs (~$42). Parallel VMs halve
  the wall time but not the cost. Budget at least 3.5 h of `--expires-at` per run (this run needed an extension from 3 h).
