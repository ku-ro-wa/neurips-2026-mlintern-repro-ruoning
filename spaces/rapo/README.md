---
title: RaPO (2605.09640) · Falsification & Code Audit
emoji: 🧨
colorFrom: red
colorTo: yellow
sdk: static
pinned: false
short_description: Nuanced falsification of arXiv 2605.09640 Table 1 across 7 full 10-task runs + upstream code audit
tags:
  - neurips-2026
  - reproduction
  - falsification
  - open-artifact
  - arxiv:2605.09640
---

# RaPO (`2605.09640`) — Nuanced Falsification, KL=0 Diagnostic & Upstream Code Audit

- **Paper:** *Overcoming Catastrophic Forgetting in Visual Continual Learning with Retention-Aware Policy Optimization* ([arXiv:2605.09640](https://arxiv.org/abs/2605.09640))
- **Claim source:** Table 1 (ImageNet-R 10-task, 5-shot rehearsal-free CIL, `Qwen2-VL-2B-Instruct`, 3 seeds `1990`, `1993`, `1996`) and Table 8 (`GRPO w/o KL`)
- **Upstream repository:** `LMMMEng/RaPO` @ `b6f76fe` (unmodified)
- **Verdict:** **`FALSIFIED`** *(nuanced — see full reasoning below)*
- **Falsification script:** `falsify_rapo.py` (offline verification on all 7 runs + CTAN bug proof in `<1s`; `--run-live` runs full GPU reproduction via `run.sh`)
- **Falsification kind:** *The result doesn't hold under the paper's own setup* (plus upstream code-vs-paper discrepancies documented below)
- **Open Artifact dataset (full raw logs, `experiment_log.jsonl`, `generations.log`, `pip_freeze.txt`):** `https://huggingface.co/datasets/Ruo-ning/rapo-repro-runs`
- **Agent trace:** `https://huggingface.co/datasets/Ruo-ning/neurips26-repro-traces/tree/main/rapo` *(pending upload)*

## Headline Results (Ours vs. Paper Table 1 & Table 8)

All 7 runs ran full 10-task ImageNet-R (`20` classes/task, `24` steps/task, `global_batch_size=64`, `lr=1e-6`, exact upstream seeds `1990`, `1993`, `1996`) on paired identical 80 GB GPUs per seed.

| Method | Ours `last_acc` (mean ± SD) | Ours `FR` (mean ± SD) | Ours `avg_acc` | Paper `last_acc` | Paper `FR` |
|---|---:|---:|---:|---:|---:|
| **RaPO (3 seeds)** | **85.14 ± 1.35%** | **6.13 ± 1.96%** | 88.57 ± 1.18% | 85.92 ± 1.82% | 4.69 ± 1.71% |
| **Sequential GRPO (3 seeds)** | **82.32 ± 4.85%** | **10.69 ± 5.07%** | **89.01 ± 2.11%** | 74.67 ± 1.27% | 20.02 ± 4.91% |
| **Paired RaPO − GRPO** | **+2.82 ± 3.52 pp** ($t_2=1.39, p=0.30$) | **−4.56 ± 3.63 pp** ($t_2=-2.17, p=0.16$) | **−0.44 ± 1.32 pp** ($p=0.62$) | +11.25 pp | −15.33 pp |
| **GRPO w/o KL (`s1993`, Table 8 check)** | **84.42%** *(single seed)* | **9.74%** | 88.24% | 73.63 ± 1.73% | 22.87 ± 4.37% |

### Per-Seed Breakdown

| Seed | Hardware (paired) | RaPO `last_acc` | GRPO `last_acc` | Δ `last_acc` | RaPO `FR` | GRPO `FR` | Δ `FR` |
|---|---|---:|---:|---:|---:|---:|---:|
| `1990` | Lor 1×H100 / H200 | 84.18% | 78.18% | +6.00 pp | 8.33% | 14.62% | −6.29 pp |
| `1993` | HF Jobs `a100-large` | 86.68% | **87.65%** | **−0.97 pp** | 4.58% | 4.97% | −0.39 pp |
| `1996` | Colab A100-80GB | 84.55% | 81.12% | +3.43 pp | 5.48% | 12.49% | −7.01 pp |
| `1993` (`KL=0`) | HF Jobs `a100-large` | — | **84.42%** | — | — | **9.74%** | — |

## Why the Verdict Is `FALSIFIED` (Nuanced)

The organizer falsification rule asks whether RaPO's last accuracy on 10-task ImageNet-R is clearly above sequential GRPO (*"gap within about 2 points, i.e. roughly one std"*) and its forgetting clearly lower.

1. **RaPO reproduces Table 1, but sequential GRPO refuses to collapse:** Our RaPO matches Table 1 within 1 SD (`85.14%` vs. `85.92%`, `6.13%` vs. `4.69%` FR). However, sequential GRPO under the exact unmodified upstream pipeline (`grpo_cfg.json` disabling CTAN, retention reward, and anchor ref, matching Appendix A.1) achieves **`82.32 ± 4.85%`** — **+7.65 pp above** Table 1's `74.67 ± 1.27%` (6 paper-SDs higher!).
2. **Paired gap shrinks ~4× and sits within 1 SD of zero:** Paired RaPO − GRPO is **`+2.82 ± 3.52 pp`** ($t_2=1.39, p=0.30$) — smaller than 1 SD — and reverses on seed `1993` (`GRPO 87.65% > RaPO 86.68%`). Across all 3 seeds, **GRPO leads RaPO on 3-seed mean accuracy from Task 1 through Task 8** and wins overall `average_acc` (`89.01%` vs. `88.57%`).
3. **Killing KL completely STILL does not reproduce collapse:** To test whether keeping KL anchored to frozen `Qwen2-VL-2B` secretly saved our GRPO baseline, we ran a 7th 10-task experiment (`grpo_kl0_s1993`: `disable_kl=true`, `use_kl_loss=false`, `kl_coef=0.0`). It still finished at **`84.42%` / `9.74%` FR** — **+10.79 pp above** Paper Table 8 (`73.63 ± 1.73%`).
4. **Honest nuance:** We do *not* claim RaPO does literally zero — RaPO shows tighter run-to-run stability (`±1.35%` vs. GRPO's `±4.85%`) and directionally lower forgetting on 3/3 seeds (`−4.56 ± 3.63 pp`, $p=0.16$). What is falsified is Table 1's headline `+11.25 pp / −15.33 pp FR` rescue from catastrophic GRPO collapse.

## Four Upstream Code & Log Audit Findings (`LMMMEng/RaPO@b6f76fe`)

1. **`NUM_GPUS=1` vs. `4` is mathematically equivalent:** `verl/workers/actor/dp_actor.py:287` multiplies microbatch loss by `world_size / total_response_tokens`, canceling FSDP's `1/world_size` gradient averaging (`global_batch_size=64`, `ppo_epochs=1`, constant `lr=1e-6`, `24` steps/task are identical on 1 vs. 4 GPUs up to bf16/vLLM rollout noise).
2. **No baseline scripts & post-paper refactor:** `LMMMEng/RaPO@b6f76fe` ships zero GRPO/SFT/L2/EWC/LwF launch scripts (`image_cls_cil.py:516-521` exits), and `image_cls_cil_rapo.py` was refactored into a persistent-worker architecture reusing in-memory FSDP/AdamW state across tasks.
3. **Code-vs-paper bug in CTAN (`_rapo_components.py:266-275`):** The paper claims CTAN maintains a persistent EMA std across task boundaries, but `EMAAdvNormalizer.__init__` overwrites `ema_std` with single-batch `last_batch_reward_std` at the start of every task ≥ 2, causing `ema_std` spikes that trigger an undocumented `guard_abs_max=5.0` fallback to vanilla GRPO **14× (`s1993`)** and **34× (`s1996`)**.
4. **Late-task drops are reversible output drift, not irreversible forgetting:** On `grpo_kl0_s1993`, Task 1/3/4 accuracy fell sharply at Tasks 8–9 (`T1: 77.6% → 58.5%`, overall `79.27%`), then **recovered at Task 10 with zero replay** (`T1 +13.8 pp`, `T3 +12.9 pp`, `T4 +10.4 pp`, overall `84.42%`), pointing to unstable prompt-recency / response-length drift under `--prompt_seen_labels` + stochastic `temperature=0.6` validation.

## Failed / Partial Runs (Disclosed in `logs/`)

- `logs/probe_attempt1_notes.log`: 2-task probe OOM'd on 48 GiB host RAM before moving to 96 GiB RAM + `gpu_memory_utilization=0.55` + 4 dependency pins (`xgrammar==0.1.17`, `pyarrow==20.0.0`, `omegaconf==2.3.0`, `setuptools<80`).
- `logs/grpo_s1990_partial_notes.log`: First `grpo s1990` VM hit its 4.5h `--expires-at` during Task 8 (revealing ~5 pp same-seed RL rollout variance between attempt 1 `86.04%` and attempt 2 `81.20%` at Task 8).

## Author Takeaway

> [USER_TODO: Write your own-words takeaway in the submission form (and optionally here) before submitting!]

## How to Verify / Reproduce

```bash
# Instant offline verification of all 4 falsification proofs on the 7 completed runs (<1s, CPU)
python3 falsify_rapo.py

# Full GPU reproduction from scratch (1x 80GB GPU, >=96 GiB host RAM; ~2.5-3h per 10-task run)
bash run.sh all

# Single run (e.g., KL-free GRPO diagnostic on seed 1993)
bash run.sh grpo_kl0 1993
```
