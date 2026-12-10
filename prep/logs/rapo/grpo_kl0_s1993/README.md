# RaPO (2605.09640) diagnostic: `GRPO (w/o KL Loss)` on seed 1993: HF Jobs `a100-large` (2026-12-10): COMPLETED rc0

- **Job:** `Ruo-ning/6b1a1f1c27757469b9716859` (`grpo-kl0-s1993`, HF Jobs `a100-large`: 1× `NVIDIA A100-SXM4-80GB`, 12 vCPU, 142 GB RAM, `$2.50/h`): started `2026-12-10T03:40:19Z`, finished `2026-12-10T05:24:25Z` (**6,246 s = 1.735 h, `$4.34`**; ~`$0.52` HF balance left).
- **Config:** `prep/rapo/grpo_cfg.json` (`ctan=false, retention_reward=false, anchor_ref=999`) + `EXTRA_OVERRIDES="algorithm.disable_kl=true algorithm.use_kl_loss=false algorithm.kl_coef=0.0"`. Verified in startup log (`KL is disabled, no KL metrics will be logged`) and `task_10/experiment_log.jsonl` (no `kl_loss` or `kl_coef` keys in `actor`).
- **Archive:** Full raw bundle in private HF dataset `Ruo-ning/rapo-repro-runs` under `grpo_kl0_s1993/grpo_kl0_s1993_bundle.tar.gz`.

## Results (seed `1993`, upstream metrics, eval T=0.6)

| Task | GRPO w/o KL `last_acc` | GRPO w/ KL `last_acc` | RaPO `last_acc` | GRPO w/o KL `FR` | wall s | train s | eval+other s | peak VRAM MiB | resp len mean / max |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 90.88 | 92.31 | 92.31 | — | 588* | 241 | 347* | 48,458 | 73.1 / 499 |
| 2 | 92.77 | 92.29 | 91.34 | 0.00 | 365 | 237 | 128 | 48,458 | 40.2 / 209 |
| 3 | 93.02 | 91.91 | 90.03 | 1.25 | 417 | 225 | 192 | 48,464 | 27.3 / 236 |
| 4 | 92.65 | 91.53 | 90.25 | 1.28 | 506 | 247 | 259 | 48,954 | 26.7 / 66 |
| 5 | 91.67 | 91.47 | 90.71 | 2.36 | 549 | 255 | 294 | 50,828 | 26.8 / 60 |
| 6 | 90.76 | 90.64 | 90.19 | 2.77 | 612 | 276 | 336 | 52,276 | 28.5 / 73 |
| 7 | 87.39 | 89.13 | 90.09 | 6.80 | 647 | 272 | 375 | 52,276 | 23.5 / 51 |
| 8 | 79.58 | 89.38 | 89.04 | 14.77 | 696 | 283 | 413 | 50,408 | 21.9 / 31 |
| 9 | 79.27 | 89.35 | 88.12 | 15.10 | 810 | 289 | 521 | 48,458 | 22.5 / 37 |
| 10 | **84.42** | **87.65** | **86.68** | **9.74** | 838 | 302 | 536 | 50,444 | 23.2 / 37 |

## Diagnostic conclusion
1. **Rules out the frozen-pretrained KL excuse:** Removing KL entirely lowered `s1993` modestly relative to `GRPO w/ KL` (`87.65% → 84.42%`, `FR 4.97% → 9.74%`, with sharper intermediate forgetting at T8–T9 `79.27%` / `15.10% FR` and entropy collapse to `0.12` / `22–23` mean tokens), **yet even completely unconstrained GRPO still scored `84.42%` (`FR 9.74%`) — +10.79 pp higher and less than half the forgetting of paper Table 8's `GRPO (w/o KL Loss)` (`73.63 ± 1.73%`, `FR 22.87 ± 4.37%`)**.
2. **Even without KL, RaPO (`86.68%`) beats unconstrained GRPO (`84.42%`) by only `+2.26 pp` on `s1993`** (vs. paper Table 8's `+12.29 pp`: `85.92` vs `73.63`).
