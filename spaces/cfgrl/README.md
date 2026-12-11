---
title: CFGRL (2505.23458) OGBench reproduction
emoji: 🧭
colorFrom: blue
colorTo: green
sdk: static
pinned: false
short_description: 40-run OGBench reproduction of arXiv 2505.23458 Table 3
tags:
  - neurips-2026
  - reproduction
  - open-artifact
  - arxiv:2505.23458
---

# CFGRL (`2505.23458`): OGBench navigation reproduction

- Paper: *Diffusion Guidance Is a Controllable Policy Improvement Operator* ([arXiv:2505.23458](https://arxiv.org/abs/2505.23458))
- Claim: Table 3 (v1, p. 9) / Table 2 (v2) on OGBench `pointmaze-giant-navigate-oraclerep-v0` and `humanoidmaze-medium-navigate-oraclerep-v0`, 8 seeds per cell
- Upstream code: `kvfrans/cfgrl` at commit `14bd57b53bea27a3951687387520f11fbbe44abb`
- Verdict: `VERIFIED`
- Open artifact: Reusable OGBench checkpoint evaluator (`eval_ckpt.py`, 5 goals x 50 episodes across the 800K, 900K, and 1M checkpoints), offline W&B-free launcher (`run_nowandb.py`), and the 40-run per-seed and per-checkpoint dataset (`results.json` and `logs/`)
- Hardware and cost: Local 1x NVIDIA RTX 3080 (10 GB VRAM), about 36 GPU-hours across 40 runs ($0 cloud compute)
- Agent trace: [`Ruo-ning/neurips26-repro-traces`](https://huggingface.co/datasets/Ruo-ning/neurips26-repro-traces)

## Results: ours vs. paper Table 3

All 40 runs trained for 1,000,000 steps (`batch=1024`, `lr=3e-4`, 4x512 GELU MLP, 16 flow steps, `w=3` for CFGRL). We evaluated each run using the standard OGBench protocol (5 goals x 50 episodes at the 800K, 900K, and 1M checkpoints, totaling 750 episodes per seed). Standard deviations are sample SD over seeds 0 to 7.

| Task | Method | Ours success (%) | Per-seed (0 to 7) | Paper (%) | 800K / 900K / 1M means (%) |
|---|---|---:|---|---:|---|
| `pointmaze-giant` | CFGRL (`w=3`) | 32.2 ± 7.9% | 37.3, 24.5, 16.7, 41.2, 36.3, 31.3, 34.4, 35.6 | 30 ± 10% | 30.9 / 32.2 / 33.5 |
| `pointmaze-giant` | Flow GCBC (`gcfbc`) | 5.6 ± 1.7% | 6.7, 4.0, 4.4, 4.5, 8.8, 5.3, 6.9, 4.4 | 4 ± 2% | 4.8 / 7.2 / 4.9 |
| `pointmaze-giant` | Gaussian GCBC (`gcbc`) | 1.6 ± 1.5% | 0.7, 0.1, 2.9, 4.1, 0.8, 0.7, 3.2, 0.7 | 2 ± 2% | 1.9 / 1.1 / 2.0 |
| `humanoidmaze-medium` | CFGRL (`w=3`) | 17.8 ± 1.3% | 19.1, 17.3, 17.2, 19.1, 18.9, 16.3, 15.9, 18.8 | 19 ± 6% | 19.2 / 17.0 / 17.4 |
| `humanoidmaze-medium` | Flow GCBC (`gcfbc`) | 7.0 ± 0.8% | 6.1, 7.6, 7.2, 6.3, 8.1, 7.3, 7.5, 5.9 | 8 ± 3% | 7.3 / 7.4 / 6.4 |

### Statistical tests and verdict checks

All five cells land within 1 paper SD, and neither organizer falsification condition triggers.

- On `pointmaze-giant`, CFGRL beats Flow GCBC by +26.5 pp (Welch $t = 9.25$, $\text{df} = 7.63$, $p = 2.07 \times 10^{-5}$) and Gaussian GCBC by +30.5 pp (Welch $t = 10.68$, $\text{df} = 7.51$, $p = 8.31 \times 10^{-6}$).
- On `humanoidmaze-medium`, CFGRL beats Flow GCBC by +10.8 pp (Welch $t = 19.78$, $\text{df} = 11.62$, $p = 2.61 \times 10^{-10}$).

### Disclosed scope notes

1. **Evaluation protocol.** The paper omits evaluation episode counts and checkpoint averaging. We used the standard OGBench setup (5 goals x 50 episodes across the 800K, 900K, and 1M checkpoints, totaling 750 episodes per seed) in `eval_ckpt.py` instead of the repository's default `eval_episodes=15`.
2. **Baseline comparison.** These 40 runs reproduce the Table 3 comparison against separately trained Flow GCBC (`agents/gcfbc.py`, 0% goal dropout) and Gaussian GCBC (`agents/gcbc.py`). We did not run the same-checkpoint `w=1` vs. `w=3` ablation on the 10%-dropout CFGRL checkpoints mentioned in the organizer add-on card.
3. **Failed and retried runs.** `logs/` includes all 48 queue logs, including interrupted runs where `CFGRL_REUSE_CHECKPOINTS=1` resumed evaluation from saved checkpoints.

## How to reproduce

```bash
# Run all 40 trainings, checkpoint evaluations, and aggregation
bash run.sh

# Single run example (pointmaze-giant, CFGRL w=3, seed 0)
bash run.sh pointmaze-giant cfgrl 0

# Re-aggregate existing outputs
python3 collect.py runs/ .
```

## Files in this Space

- `index.html` shows the 40-run summary, per-seed scores, and checkpoint breakdown.
- `run.sh` runs the reproduction end to end.
- `eval_ckpt.py` runs the 750-episode OGBench checkpoint evaluation (open artifact).
- `run_nowandb.py` wraps upstream `main.py` with an offline W&B stub.
- `collect.py` aggregates all 40 runs, computes Welch's t-tests, and checks falsification criteria.
- `results.json` stores the paper vs. measured metrics, per-seed values, and per-checkpoint averages.
- `logs/` contains all 50 scrubbed logs (48 queue logs including retried runs, plus humanoid timing and VRAM probes, with tqdm carriage returns collapsed).
- `requirements.lock` pins the Python 3.11 environment exported from the RTX 3080 reproduction venv.
