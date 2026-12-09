# RaPO (2605.09640) sequential GRPO baseline seed 1990 — partial run notes (2026-12-08/09)

- **VM:** `ed7e272f-adfb-492e-8b87-8df7e0ba4426` (`rapo-grpo-s1990`, 1×H100 80GB, 8 vCPU, 96 GiB RAM, `$4.906/h`), running `2026-12-08 20:26 UTC`, auto-expired & deleted `2026-12-09 00:56 UTC` (4.5 h, **~$22.35**; Lor balance `$47.54` → **`$25.19`**).
- **Config verified in `cil_cfg.json`:** `class_order_seed=1990`, `prompt_seen_labels=true`, `save_task_ckpt=none`, `ctan.enable=false`, `retention_reward.enable=false`, `anchor_ref.activate_from_task=999`, `algorithm.kl_coef=2e-3`, `ROLLOUT_GPU_UTIL=0.55`.
- **Incident:** At `21:46 UTC` (Task 8 finished, Task 9 running, ~25–30 min remaining), a 25-min timer was scheduled in the CLI session, but the local machine/session paused from `21:46 UTC` to `05:23 UTC` (7.5 h), so the VM sat idle after completing ~`22:15 UTC` and auto-expired at `00:56 UTC` before logs were downloaded.
- **Process fix:** Any future Lor run must upload `logs/` + `summary.json` directly from the VM upon completion (e.g. to a private HF dataset repo or `lor storage`) rather than relying solely on a local polling timer.

## Captured per-task metrics (Tasks 1–8 from live status checks, vs. completed RaPO seed `1990`)

| Task | GRPO `last_acc` | RaPO `last_acc` | GRPO `average_acc` | GRPO `FR` | RaPO `FR` | GRPO wall s | RaPO wall s |
|---|---|---|---|---|---|---|---|
| 1 | **92.02%** | 91.02% | 92.02% | — | — | 450 | 503 |
| 2 | **92.31%** | 90.66% | 92.17% | **0.00%** | 0.00% | 309 | 365 |
| 3 | **92.05%** | 90.53% | 92.13% | 0.30% | 0.00% | 396 | 456 |
| 4 | **91.90%** | 90.87% | 92.07% | 0.86% | 0.33% | 474 | 657 |
| 5 | *(not printed in tail)* | 90.18% | — | — | 1.50% | ~656 | 834 |
| 6 | 88.21% | 88.46% | 91.10% | 5.38% | 3.60% | ~604 | 1006 |
| 7 | **87.94%** | 84.93% | 90.65% | **6.14%** | 8.29% | 636 | 1375 |
| 8 | **86.04%** | 83.35% | 90.08% | **6.96%** | 9.59% | 910 | 1448 |
| 9 | *(lost on VM expiry)* | 81.74% | — | — | 10.96% | — | 1479 |
| 10 | *(lost on VM expiry)* | 84.18% | — | — | 8.33% | — | 1790 |

### Task 8 per-task decomposition (GRPO vs RaPO)
- **GRPO T8:** `T1:69.46% T2:87.27% T3:85.25% T4:84.21% T5:89.38% T6:91.25% T7:94.59% T8:84.54%`
- **RaPO T8:** `T1:56.09% T2:80.75% T3:87.08% T4:83.08% T5:83.17% T6:90.24% T7:96.56% T8:84.36%`

### Key observations
1. **No response-length explosion in GRPO:** At Task 9, GRPO `response_length` was `mean=92.66, max=322, clip_ratio=0.0` (vs. RaPO Task 9 `mean=514.4, max=2048`). Full 10-task GRPO wall time is only **~1.75–1.9 h (~$9)** if stopped on completion.
2. **Host RAM & VRAM:** Peak host RAM `55.1 / 96 GiB`, peak VRAM `68.4 / 80 GB` (lower than RaPO's `64.5 GiB` / `78.9 GB`).
3. **Major discrepancy with paper Table 1 / Table 8:** Paper reports sequential GRPO (with KL loss) at `last_acc = 74.67 ± 1.27%`, `FR = 20.02 ± 4.91%` (and without KL loss at `73.63 ± 1.73%`, `FR = 22.87 ± 4.37%`), well below RaPO (`85.92 ± 1.82%`, `FR = 4.69 ± 1.71%`). Yet on seed `1990` through Task 8, sequential GRPO **outperformed** our RaPO run (`86.04%` vs `83.35%` `last_acc`; `6.96%` vs `9.59%` `FR`). Needs a clean full 10-task rerun (with automatic result upload) to verify Tasks 9–10 and check whether this reflects persistent optimizer/KL-ref differences or a genuine failure to reproduce the paper's GRPO baseline collapse.
