---
title: RaPO (2605.09640) falsification and code audit
emoji: 🧨
colorFrom: red
colorTo: yellow
sdk: static
pinned: false
short_description: 7-run falsification and code audit for arXiv 2605.09640
tags:
  - neurips-2026
  - reproduction
  - falsification
  - open-artifact
  - arxiv:2605.09640
---

# RaPO (`2605.09640`): nuanced falsification, KL=0 diagnostic, and code audit

- Paper: *Overcoming Catastrophic Forgetting in Visual Continual Learning with Retention-Aware Policy Optimization* ([arXiv:2605.09640](https://arxiv.org/abs/2605.09640))
- Claim: Table 1 on 10-task ImageNet-R (5-shot rehearsal-free continual learning on `Qwen2-VL-2B-Instruct`, seeds `1990`, `1993`, `1996`) and Table 8 (`GRPO w/o KL`)
- Upstream code: `LMMMEng/RaPO` at commit `b6f76fe` (unmodified)
- Verdict: `FALSIFIED` (nuanced; details below)
- Falsification script: `falsify_rapo.py` runs offline checks on all 7 completed runs and reproduces the CTAN bug in under 1 second; `--run-live` launches full GPU runs via `run.sh`
- Falsification kind: The result does not hold under the paper's own setup, alongside upstream code-vs-paper discrepancies
- Open artifact dataset: Full raw logs, `experiment_log.jsonl`, `generations.log`, and `pip_freeze.txt` at [`Ruo-ning/rapo-repro-runs`](https://huggingface.co/datasets/Ruo-ning/rapo-repro-runs)
- Agent trace: [`Ruo-ning/neurips26-repro-traces`](https://huggingface.co/datasets/Ruo-ning/neurips26-repro-traces)

## Results: ours vs. paper Table 1 and Table 8

All 7 runs completed 10-task ImageNet-R (20 classes per task, 24 steps per task, `global_batch_size=64`, `lr=1e-6`, seeds `1990`, `1993`, and `1996`) on paired 80 GB GPUs per seed.

| Method | Ours `last_acc` (mean ± SD) | Ours `FR` (mean ± SD) | Ours `avg_acc` | Paper `last_acc` | Paper `FR` |
|---|---:|---:|---:|---:|---:|
| RaPO (3 seeds) | 85.14 ± 1.35% | 6.13 ± 1.96% | 88.57 ± 1.18% | 85.92 ± 1.82% | 4.69 ± 1.71% |
| Sequential GRPO (3 seeds) | 82.32 ± 4.85% | 10.69 ± 5.07% | 89.01 ± 2.11% | 74.67 ± 1.27% | 20.02 ± 4.91% |
| Paired RaPO minus GRPO | +2.82 ± 3.52 pp ($t_2=1.39, p=0.30$) | -4.56 ± 3.63 pp ($t_2=-2.17, p=0.16$) | -0.44 ± 1.32 pp ($p=0.62$) | +11.25 pp | -15.33 pp |
| GRPO without KL (`s1993`, Table 8) | 84.42% (single seed) | 9.74% | 88.24% | 73.63 ± 1.73% | 22.87 ± 4.37% |

### Per-seed breakdown

| Seed | Hardware (paired) | RaPO `last_acc` | GRPO `last_acc` | Delta `last_acc` | RaPO `FR` | GRPO `FR` | Delta `FR` |
|---|---|---:|---:|---:|---:|---:|---:|
| `1990` | Lor 1x H100 / H200 | 84.18% | 78.18% | +6.00 pp | 8.33% | 14.62% | -6.29 pp |
| `1993` | HF Jobs `a100-large` | 86.68% | 87.65% | -0.97 pp | 4.58% | 4.97% | -0.39 pp |
| `1996` | Colab A100-80GB | 84.55% | 81.12% | +3.43 pp | 5.48% | 12.49% | -7.01 pp |
| `1993` (`KL=0`) | HF Jobs `a100-large` | n/a | 84.42% | n/a | n/a | 9.74% | n/a |

## Why the verdict is `FALSIFIED` (nuanced)

The organizer falsification check asks whether RaPO's final accuracy on 10-task ImageNet-R beats sequential GRPO by more than about 2 points ("roughly one std") with lower forgetting.

1. **RaPO reproduces Table 1, but sequential GRPO does not collapse.** Our RaPO runs match Table 1 within 1 SD (`85.14%` vs. `85.92%`, `6.13%` vs. `4.69%` FR). Under the same unmodified upstream pipeline with `grpo_cfg.json` disabling CTAN, retention reward, and anchor reference (matching Appendix A.1), sequential GRPO reaches `82.32 ± 4.85%`. That is +7.65 pp (6 paper SDs) above Table 1's `74.67 ± 1.27%`.
2. **The paired gap shrinks fourfold and falls within 1 SD of zero.** Paired RaPO minus GRPO is `+2.82 ± 3.52 pp` ($t_2=1.39, p=0.30$), smaller than 1 SD, and reverses on seed `1993` (`GRPO 87.65%` vs. `RaPO 86.68%`). Across the 3-seed mean, GRPO leads RaPO on every task from Task 1 through Task 8 and finishes ahead on `average_acc` (`89.01%` vs. `88.57%`).
3. **Disabling KL does not produce collapse either.** To check whether keeping KL anchored to frozen `Qwen2-VL-2B` kept our GRPO baseline high, we ran a 7th 10-task experiment (`grpo_kl0_s1993` with `disable_kl=true`, `use_kl_loss=false`, `kl_coef=0.0`). It finished at `84.42%` with `9.74%` FR, which is +10.79 pp above Table 8 (`73.63 ± 1.73%`).
4. **Scope of the falsification.** We do not claim RaPO has zero effect. RaPO shows lower run-to-run variance (`±1.35%` vs. `±4.85%`) and lower forgetting on all 3 seeds (`-4.56 ± 3.63 pp`, $p=0.16$). What fails to reproduce is Table 1's headline +11.25 pp accuracy and -15.33 pp forgetting rescue from catastrophic GRPO collapse.

## Four upstream code and log audit findings (`LMMMEng/RaPO@b6f76fe`)

1. **`NUM_GPUS=1` and `NUM_GPUS=4` compute the same update.** `verl/workers/actor/dp_actor.py:287` multiplies microbatch loss by `world_size / total_response_tokens`, which cancels FSDP's `1/world_size` gradient averaging. With `global_batch_size=64`, `ppo_epochs=1`, constant `lr=1e-6`, and 24 steps per task, 1-GPU and 4-GPU updates match up to bf16 and vLLM rollout noise.
2. **Missing baseline scripts and a post-paper refactor.** `LMMMEng/RaPO@b6f76fe` contains no GRPO, SFT, L2, EWC, or LwF launch scripts (`image_cls_cil.py:516-521` exits immediately). The authors also refactored `image_cls_cil_rapo.py` into a persistent-worker loop that reuses in-memory FSDP and AdamW state across tasks.
3. **CTAN task-boundary reset bug (`_rapo_components.py:266-275`).** The paper describes CTAN as keeping a persistent EMA standard deviation across task boundaries. In code, `EMAAdvNormalizer.__init__` overwrites `ema_std` with single-batch `last_batch_reward_std` at the start of every task >= 2. That causes `ema_std` spikes that trigger an undocumented `guard_abs_max=5.0` fallback to vanilla GRPO 14 times on `s1993` and 34 times on `s1996`.
4. **Late-task drops reverse without replay.** On `grpo_kl0_s1993`, accuracy on Tasks 1, 3, and 4 fell at Tasks 8 and 9 (`T1` dropped from `77.6%` to `58.5%`, overall `79.27%`), then rose at Task 10 with no replay (`T1 +13.8 pp`, `T3 +12.9 pp`, `T4 +10.4 pp`, overall `84.42%`). That pattern points to reversible prompt-recency or response-length drift under `--prompt_seen_labels` and `temperature=0.6` validation rather than permanent erasure.

## Failed and partial runs (in `logs/`)

- `logs/probe_attempt1_notes.log`: The 2-task probe hit host OOM on 48 GiB RAM before we moved to 96 GiB RAM, `gpu_memory_utilization=0.55`, and four dependency pins (`xgrammar==0.1.17`, `pyarrow==20.0.0`, `omegaconf==2.3.0`, `setuptools<80`).
- `logs/grpo_s1990_partial_notes.log`: The first `grpo s1990` VM hit its 4.5-hour `--expires-at` during Task 8. Comparing attempt 1 (`86.04%` at Task 8) against attempt 2 (`81.20%` at Task 8) also showed about 5 pp of same-seed RL rollout variance.

## How to verify and reproduce

```bash
# Offline verification of all 4 falsification checks on the 7 completed runs (<1s, CPU)
python3 falsify_rapo.py

# Full GPU reproduction from scratch (1x 80 GB GPU, >=96 GiB host RAM; 2.5 to 3h per 10-task run)
bash run.sh all

# Single run example (KL-free GRPO diagnostic on seed 1993)
bash run.sh grpo_kl0 1993
```
