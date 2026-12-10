# RaPO (`2605.09640`) — Full 3-Seed ImageNet-R 10-Task Reproduction Summary

Code: `LMMMEng/RaPO@b6f76fe` (unmodified upstream code; sequential GRPO arm disables CTAN, retention reward, and anchor ref via `prep/rapo/grpo_cfg.json`, keeping `algorithm.kl_coef=2e-3` against the frozen pretrained `Qwen2-VL-2B-Instruct` reference, matching `main.tex` §3 and `scripts/img_cls/inr/train_10task.sh`).
Class-order seeds: `1990`, `1993`, `1996` (exact upstream `CLASS_ORDER_SEEDS`).
Disclosed deviations: `NUM_GPUS=1` (upstream script defaults to 4; identical `global_batch_size=8`, `rollout_batch_size=8`, `n=8`, `24` steps/task), `gpu_memory_utilization=0.55` (`s1990`) / `0.50` (`s1993`, `s1996`), `--save_task_ckpt none`, 4 dependency pins (`xgrammar==0.1.17`, `pyarrow==20.0.0`, `omegaconf==2.3.0`, `setuptools<80`).

## Full 3-Seed Results (Task 10, 200 classes)

| Seed | Hardware | RaPO `last_acc` | GRPO `last_acc` | Diff `last_acc` | RaPO `FR` | GRPO `FR` | Diff `FR` | RaPO `avg_acc` | GRPO `avg_acc` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `1990` | Lor 1×H100 / H200 | 84.18% | 78.18% | +6.00 pp | 8.33% | 14.62% | −6.29 pp | 87.59% | 86.61% |
| `1993` | HF Jobs `a100-large` | 86.68% | 87.65% | −0.97 pp | 4.58% | 4.97% | −0.39 pp | 89.88% | 90.57% |
| `1996` | Colab A100-80GB | 84.55% | 81.12% | +3.43 pp | 5.48% | 12.49% | −7.01 pp | 88.25% | 89.86% |
| **Our 3-seed mean ± SD** | *(sample SD; pop SD)* | **85.14 ± 1.35%** *(±1.10)* | **82.32 ± 4.85%** *(±3.96)* | **+2.82 ± 3.52 pp** | **6.13 ± 1.96%** *(±1.60)* | **10.69 ± 5.07%** *(±4.14)* | **−4.56 ± 3.63 pp** | **88.57 ± 1.18%** | **89.01 ± 2.11%** |
| **Paper Table 1 (3 orders)** | 4× GPU | **85.92 ± 1.82%** | **74.67 ± 1.27%** | **+11.25 pp** | **4.69 ± 1.71%** | **20.02 ± 4.91%** | **−15.33 pp** | — | — |

## Key Findings

1. **RaPO itself matches Paper Table 1 within 1 SD:** Our 3-seed RaPO mean (`85.14 ± 1.35%` `last_acc`, `6.13 ± 1.96%` `FR`) aligns closely with Table 1 (`85.92 ± 1.82%`, `4.69 ± 1.71%`).
2. **Sequential GRPO performs much stronger than Table 1 reports — cutting the RaPO advantage by ~4×:**
   - Our sequential GRPO averages **`82.32 ± 4.85%` `last_acc`** and **`10.69 ± 5.07%` `FR`** — **+7.65 pp higher accuracy** and **nearly half the forgetting** of Table 1 (`74.67 ± 1.27%`, `20.02 ± 4.91%`).
   - Paired RaPO − GRPO across the 3 seeds is **`+2.82 ± 3.52 pp` `last_acc`** (paired $t_2 = 1.39, p = 0.30$) and **`−4.56 ± 3.63 pp` `FR`** (paired $t_2 = -2.18, p = 0.16$). On `average_acc` across tasks 1–10, GRPO (`89.01%`) actually edges out RaPO (`88.57%`) because GRPO outperforms RaPO through Tasks 1–8/9 on `s1993` and `s1996` and only drops on Task 10 in `s1996` (and beats RaPO outright on `s1993`).
3. **High stochastic rollout variance in GRPO:** Even on the identical `s1990` seed and config, GRPO attempt 1 held `86.04%` (`FR 6.96%`) through Task 8 while clean rerun 2 dropped to `81.20%` (`FR 11.56%`) at T8 and `78.18%` at T10. Across seeds, GRPO `last_acc` spanned `78.18%` to `87.65%` (`SD = 4.85%` vs. paper's `1.27%`).
4. **Open diagnostic (recommended before final verdict):** Upstream `LMMMEng/RaPO` ships no standalone sequential-GRPO launcher; running GRPO through `image_cls_cil_rapo.py` keeps the KL reference (`kl_coef=2e-3`) frozen at the original pretrained `Qwen2-VL-2B-Instruct`. While `main.tex` §3 describes standard GRPO KL as having a fixed reference model and Table 8 reports `GRPO (w/o KL Loss) = 73.63 ± 1.73%` vs `GRPO (w/ KL Loss) = 74.67 ± 1.27%`, a 1-seed `kl_coef=0` control run on `s1993` will directly test whether standard KL-to-pretrained accounts for our GRPO baseline's +7.65 pp over Table 1.

## Cost Summary
- Lor 1×H100/H200 (`s1990` + probe + expired partial): probe `$6.05`, `rapo s1990` `$13.86`, `grpo s1990` partial `$22.35`, `grpo s1990` clean `$14.62` (balance `$9.99`).
- HF Jobs `a100-large` (`s1993`): `rapo s1993` `$6.88` (2.753 h), `grpo s1993` `$4.66` (1.864 h) → `$11.54` total (~`$4.86` HF balance left).
- Colab A100-80GB (`s1996`): `rapo s1996` 4.558 h (~59.7 CUs), `grpo s1996` 2.213 h (~29.0 CUs) → ~88.7 CUs total (~107 CUs left).
