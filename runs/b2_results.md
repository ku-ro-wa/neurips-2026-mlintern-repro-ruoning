# B2 (`2605.11936`) — Random Soft Prompts Reproduction Summary

Base `Qwen2.5-Math-{1.5B,7B}` + ChatML prompt (format mismatch) + suffix RSP (`L=20`, fresh Gaussian draw per rollout from input-embedding `N(mu_E, sigma_E^2)`, greedy, max 3,072 new tokens).
- 1.5B: local RTX 3080 ($0), `runs/b2_probe/`
- 7B: Lor 1×H100 (12m 14s, $1.08), `runs/b2_7b/`

| Model | Bench | Ours Base | Ours RSP (5-seed mean ± SD) | Seeds (s0..s4) | Ours Gain | Paper Table 2 (5-seed) | Claim (1-seed) | Trunc Base → RSP |
|---|---|---:|---:|---|---:|---:|---:|---:|
| 1.5B | MATH500 | 33.80% | **47.12% ± 1.04** | 48.20, 46.60, 47.80, 45.60, 47.40 | **+13.32 pp** | 34.40 → 48.80 ± 2.09 | 34.40 → 51.00 | 209/500 → 68/500 |
| 1.5B | GSM8K | 40.56% | **51.34% ± 1.28** | 50.72, 49.43, 51.93, 52.69, 51.93 | **+10.78 pp** | 37.45 → 50.24 ± 2.09 | 37.45 → 50.64 | 620/1319 → 107/1319 |
| 7B | MATH500 | 52.20% | **70.12% ± 0.83** | 69.40, 69.20, 70.20, 70.60, 71.20 | **+17.92 pp** | 52.20 → 69.40 ± 1.03 | 52.20 → 70.40 | 92/500 → 19/500 |
| 7B | GSM8K | 60.12% | **77.57% ± 0.85** | 77.26, 79.00, 77.56, 76.72, 77.33 | **+17.45 pp** | 58.30 → 75.88 ± 0.36 | 58.30 → 75.97 | 233/1319 → 71/1319 |

## Verdict Check
- Organizer falsification criterion: improvement < ~5 pp on any of the 4 cells, or gain disappears when averaged over independent RSP draws.
- Result: **VERIFIED** (all 4 cells gain +10.8 to +17.9 pp across 5 independent draws; all cells ≥ 5 pp: `True`).
- Mechanism note: in all 4 cells, RSP sharply cuts 3,072-token rambling/truncation under the mismatched ChatML template (e.g., 1.5B GSM8K 620/1319 → ~107/1319; 7B GSM8K 233/1319 → ~71/1319; 7B MATH-500 92/500 → ~19/500).
- Disclosed differences: clean-room reimplementation (no official code released) using vLLM 0.34.0 `prompt_embeds` and `math_verify` symbolic grading. GSM8K baseline & RSP sit ~1.7–3.1 pp above paper (likely last-number fallback extraction), while GSM8K 7B gain (+17.45 pp) closely matches the paper (+17.58 pp).
