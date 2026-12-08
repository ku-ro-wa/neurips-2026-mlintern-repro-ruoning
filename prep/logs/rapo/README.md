# RaPO (2605.09640) 2-task H100 timing probe (2026-12-08): PASSED on attempt 3

Script: `prep/rapo/run_probe_h100.sh` (+ `limit_tasks.py`, `sync_logs.sh`). Results: `runs/rapo_probe/`
(`probe_summary.json`, upstream `summary_rapo_s1990.json`, per-step `task{1,2}_experiment_log.jsonl`).

| Attempt | VM | Outcome |
|---|---|---|
| 1 | `59202d16` 48 GiB RAM | First 3 launches failed on dependencies (fixed with 4 pins). The 4th launch got into Task 1, then the VM was lost about 20 min later (it hung waiting for the Lor runtime to reconnect). Notes: `probe_attempt1_notes.md`. ~$2.75 |
| 2 | `dca9f3e4` 96 GiB RAM | Task 1 OK (last_acc 92.02%). Task 2 hit a **CUDA OOM** when vLLM woke from sleep (anchor model now on the GPU, vLLM pool 0.8). Logs: `attempt2/` |
| 3 | same VM | `worker.rollout.gpu_memory_utilization=0.55`: **Tasks 1+2 OK**. Logs: `attempt3/` |

Host RAM peaked at 58.6 GB, which confirms that 48 GiB was too small. VM 2 cost ~$3.30. Probe total ~$6.05.

## Results (seed 1990, RaPO, tasks 1-2 of inr 10-task)
- Task 1: last_acc **92.61%** (attempt 2 got 92.02%; eval samples at T=0.6, so expect about ±0.6 pp noise).
- Task 2: last_acc **91.88%**, average_acc 92.25%, T1 94.41% / T2 89.91%, forgetting_rate **0.00%**
  (T1 improved after Task 2).
- RaPO components were active in Task 2: `reward.retention_drift` / `reward.retention_reward` were logged, the anchor was
  copied at the task boundary, and `ema_online_stats.json` was written.

## Timings (attempt 3, warm env; cold numbers from attempt 2)
- Env install cold 77 s; dataset (download + build) cold 121 s; model download 34 s.
- Run init (Ray + FSDP + vLLM + anchor): 118 s.
- Task 1: 298 s = train 201 s (24 steps, ~8.4 s/step) + eval ~97 s (1,200 samples: task1 + overall_seen).
- Task 2: 344 s = train 201 s + eval ~143 s (2,400 samples).
- Peak VRAM 62.1 GB (with the 0.55 vLLM pool); peak host RAM 58.6 GB.

## Full-claim extrapolation (10 tasks x 3 seeds x 2 arms)
Eval time is fitted as ~51 s fixed per task + 0.038 s/sample. Task t evaluates t task chunks plus overall_seen (the
same t chunks again), i.e. ~1,200·t samples, so 66,000 samples over 10 tasks.
- Per run: init 118 + train 10x201 = 2,010 + eval (10x51 + 66,000x0.038 ≈ 3,040) ≈ **5,170 s ≈ 86 min**.
- The GRPO arm is about the same (it only saves the retention/anchor `adv` time, ~17 s/task).
- 6 runs ≈ 8.6 h + ~4 min cold setup ≈ **8.7 h ≈ $43 at $4.906/h** (96 GiB is needed; at the 48 GiB price it would be
  ~$39, but 48 GiB fails). Running 2 VMs in parallel halves the wall time at about the same cost.
- Uncertainty: response lengths and host RAM may change over 10 tasks. Budget ~$50.

## Notes for full runs
- There is no upstream sequential-GRPO launcher (`image_cls_cil.py` is library-only). Run the GRPO arm through
  `image_cls_cil_rapo` with a cfg that sets `ctan.enable=false` and `retention_reward.enable=false`.
- Reuse: `RAPO_MAX_TASKS=0 SEEDS="1990 1993 1996" ARM=rapo bash run_probe_h100.sh`, and `ARM=grpo RAPO_CFG=<grpo cfg>`.
