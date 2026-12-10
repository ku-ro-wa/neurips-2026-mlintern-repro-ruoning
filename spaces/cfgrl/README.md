---
title: CFGRL (2505.23458) · OGBench Reproduction
emoji: 🧭
colorFrom: blue
colorTo: green
sdk: static
pinned: false
short_description: Full 40-run (8 seeds × 5 cells) OGBench reproduction of arXiv 2505.23458 Table 3
tags:
  - neurips-2026
  - reproduction
  - open-artifact
  - arxiv:2505.23458
---

# CFGRL (`2505.23458`) — OGBench Navigation Reproduction & Open Evaluation Harness

- **Paper:** *Diffusion Guidance Is a Controllable Policy Improvement Operator* ([arXiv:2505.23458](https://arxiv.org/abs/2505.23458))
- **Claim source:** Table 3 (v1, p. 9) / Table 2 (v2) — OGBench `pointmaze-giant-navigate-oraclerep-v0` and `humanoidmaze-medium-navigate-oraclerep-v0`, 8 seeds each
- **Upstream repository:** `kvfrans/cfgrl` @ `14bd57b53bea27a3951687387520f11fbbe44abb`
- **Verdict:** **`VERIFIED`**
- **Award entry (Open Artifact):** Reusable OGBench checkpoint evaluator (`eval_ckpt.py`, 5 goals × 50 episodes across 800K/900K/1M checkpoints), offline W&B-free launcher (`run_nowandb.py`), and complete 40-run per-seed / per-checkpoint dataset (`results.json` + `logs/`).
- **Hardware & cost:** Local 1× NVIDIA RTX 3080 (10 GB VRAM), ~36 GPU-hours across 40 runs ($0 cloud compute)
- **Agent trace:** `https://huggingface.co/datasets/Ruo-ning/neurips26-repro-traces/tree/main/cfgrl` *(pending upload)*

## Results (Ours vs. Paper Table 3)

All 40 runs trained for `1,000,000` steps (`batch=1024`, `lr=3e-4`, MLP `4×512` GELU, `16` flow steps, `w=3` for CFGRL) and evaluated with the standard OGBench protocol (`5` goals × `50` episodes at `800K`, `900K`, and `1M` checkpoints = `750` episodes/seed; `±` = sample SD over 8 seeds `0–7`).

| Task | Method | Ours Success (%) | Per-seed (0–7) | Paper (%) | 800K / 900K / 1M Means (%) |
|---|---|---:|---|---:|---|
| `pointmaze-giant` | CFGRL (`w=3`) | **32.2 ± 7.9%** | 37.3, 24.5, 16.7, 41.2, 36.3, 31.3, 34.4, 35.6 | 30 ± 10% | 30.9 / 32.1 / 33.5 |
| `pointmaze-giant` | Flow GCBC (`gcfbc`) | **5.6 ± 1.7%** | 6.7, 4.0, 4.4, 4.5, 8.8, 5.3, 6.9, 4.4 | 4 ± 2% | 4.8 / 7.2 / 4.9 |
| `pointmaze-giant` | Gaussian GCBC (`gcbc`) | **1.6 ± 1.5%** | 0.7, 0.1, 2.9, 4.1, 0.8, 0.7, 3.2, 0.7 | 2 ± 2% | 1.9 / 1.1 / 2.0 |
| `humanoidmaze-medium` | CFGRL (`w=3`) | **17.8 ± 1.3%** | 19.1, 17.3, 17.2, 19.1, 18.9, 16.3, 15.9, 18.8 | 19 ± 6% | 19.1 / 16.9 / 17.4 |
| `humanoidmaze-medium` | Flow GCBC (`gcfbc`) | **7.0 ± 0.8%** | 6.1, 7.6, 7.2, 6.3, 8.1, 7.3, 7.5, 5.9 | 8 ± 3% | 7.2 / 7.4 / 6.3 |

### Statistical Tests & Verdict Checks

- **`pointmaze-giant` CFGRL vs. Flow GCBC:** **`+26.5 pp`** (Welch $t = 9.25$, $\text{df} = 7.63$, $p = 2.07 \times 10^{-5}$)
- **`pointmaze-giant` CFGRL vs. Gaussian GCBC:** **`+30.5 pp`** (Welch $t = 10.68$, $\text{df} = 7.51$, $p = 8.31 \times 10^{-6}$)
- **`humanoidmaze-medium` CFGRL vs. Flow GCBC:** **`+10.8 pp`** (Welch $t = 19.78$, $\text{df} = 11.62$, $p = 2.61 \times 10^{-10}$)
- **All 5/5 cells** land within 1 paper SD; neither organizer falsification condition is met.

### Disclosed Scope Notes

1. **Evaluation protocol:** The paper omits evaluation episode counts and checkpoint averaging; we followed the OGBench standard (`5 goals × 50 episodes × 3 checkpoints {800K, 900K, 1M} = 750 episodes/seed`) implemented in `eval_ckpt.py` rather than the repo's lightweight `eval_episodes=15` default.
2. **Baseline comparison:** Reproduces the published Table 3 comparison against separately trained Flow GCBC (`agents/gcfbc.py`, 0% goal dropout) and Gaussian GCBC (`agents/gcbc.py`). A paired same-checkpoint `w=1` vs. `w=3` ablation on the 10%-dropout CFGRL checkpoints (mentioned in the organizer add-on card) was not run here.
3. **Failed / retried runs:** `logs/` includes all 48 queue logs (including interrupted/restarted runs where `CFGRL_REUSE_CHECKPOINTS=1` resumed evaluation cleanly).

## Author Takeaway

> [USER_TODO: Optional brief summary in your own words — and remember to write your own-words takeaway in the submission form!]

## How to Reproduce

```bash
# Full 40-run suite + aggregation
bash run.sh

# Single run example (pointmaze-giant, CFGRL w=3, seed 0)
bash run.sh pointmaze-giant cfgrl 0

# Re-aggregate existing outputs
python3 collect.py runs/ .
```

## Files in This Space

- `index.html` — Interactive dashboard of all 40 runs (per-seed & per-checkpoint breakdown).
- `run.sh` — Single entry-point reproduction script.
- `eval_ckpt.py` — Reusable OGBench 750-episode checkpoint evaluator (Open Artifact).
- `run_nowandb.py` — Offline W&B stub wrapper around upstream `main.py`.
- `collect.py` — Aggregates all 40 runs, runs Welch's t-tests, and checks falsification criteria.
- `results.json` — Machine-readable paper vs. measured results and per-seed / per-checkpoint metrics.
- `logs/` — All 50 scrubbed logs (48 queue logs incl. retried runs + humanoid timing & VRAM probes; tqdm `\r` redraws collapsed cleanly).
- `requirements.lock` — Exact pinned Python environment *(to be exported from 3080 desktop venv)*.
