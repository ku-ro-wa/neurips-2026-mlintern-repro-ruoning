# CFGRL (`2505.23458`) — OGBench Navigation Reproduction

- **Upstream repo:** `kvfrans/cfgrl` @ `14bd57b53bea27a3951687387520f11fbbe44abb`
- **Protocol:** 40/40 runs (`8` seeds `0–7` × `5` cells), `1M` gradient steps (`batch=1024`, `lr=3e-4`, MLP `4×512`, `16` flow steps, `w=3`), local RTX 3080.
- **Evaluation:** OGBench protocol (`5` goals × `50` episodes at `800K`, `900K`, `1M` checkpoints = `750` episodes/seed; paper is silent on eval protocol).
- **± convention:** sample SD across 8 seeds.

## Headline Comparison (Ours vs. Paper Table 3 / v2 Table 2)

| Task | Method | Ours Success (%) | Per-seed (0–7) | Paper (%) | 800K / 900K / 1M Means (%) |
|---|---|---:|---|---:|---|
| `pointmaze-giant` | CFGRL (w=3) | **32.2 ± 7.9%** | 37.3, 24.5, 16.7, 41.2, 36.3, 31.3, 34.4, 35.6 | 30 ± 10% | 30.9 / 32.1 / 33.5 |
| `pointmaze-giant` | Flow GCBC | **5.6 ± 1.7%** | 6.7, 4.0, 4.4, 4.5, 8.8, 5.3, 6.9, 4.4 | 4 ± 2% | 4.8 / 7.2 / 4.9 |
| `pointmaze-giant` | Gaussian GCBC | **1.6 ± 1.5%** | 0.7, 0.1, 2.9, 4.1, 0.8, 0.7, 3.2, 0.7 | 2 ± 2% | 1.9 / 1.1 / 2.0 |
| `humanoidmaze-medium` | CFGRL (w=3) | **17.8 ± 1.3%** | 19.1, 17.3, 17.2, 19.1, 18.9, 16.3, 15.9, 18.8 | 19 ± 6% | 19.1 / 16.9 / 17.4 |
| `humanoidmaze-medium` | Flow GCBC | **7.0 ± 0.8%** | 6.1, 7.6, 7.2, 6.3, 8.1, 7.3, 7.5, 5.9 | 8 ± 3% | 7.2 / 7.4 / 6.3 |

## Statistical Tests & Verdict

- **`pointmaze-giant` CFGRL vs. Flow GCBC:** **+26.5 pp** (Welch $t = 9.25$, $\text{df} = 7.63$, $p = 2.07e-05$).
- **`pointmaze-giant` CFGRL vs. Gaussian GCBC:** **+30.5 pp** (Welch $t = 10.68$, $\text{df} = 7.51$, $p = 8.31e-06$).
- **`humanoidmaze-medium` CFGRL vs. Flow GCBC:** **+10.8 pp** (Welch $t = 19.78$, $\text{df} = 11.62$, $p = 2.61e-10$).
- **Organizer falsification criterion:** On `pointmaze-giant` (8 seeds), CFGRL `w=3` does not exceed flow GCBC by more than the seed SD (e.g. CFGRL < ~15%), or on `humanoidmaze-medium` CFGRL is not above flow GCBC.
- **Checks:** `{"pointmaze_cfgrl_exceeds_gcfbc_by_gt_1sd": true, "pointmaze_cfgrl_above_15pct": true, "pointmaze_cfgrl_beats_gcbc": true, "pointmaze_welch_p_below_001": true, "humanoid_cfgrl_above_gcfbc": true, "humanoid_cfgrl_exceeds_gcfbc_by_gt_1sd": true, "humanoid_welch_p_below_001": true, "all_5_cells_within_1_paper_sd": true}`
- **Verdict: `VERIFIED`** — All 5/5 cells (40 runs, 8 seeds each) reproduce within 1 paper SD: pointmaze-giant CFGRL 32.2 ± 7.9% vs. flow GCBC 5.6 ± 1.7% (Welch p=2.07e-05) and Gaussian GCBC 1.6 ± 1.5% (paper 30±10 / 4±2 / 2±2); humanoidmaze-medium CFGRL 17.8 ± 1.3% vs. flow GCBC 7.0 ± 0.8% (Welch p=2.61e-10; paper 19±6 / 8±3).
- **Scope note:** Reproduces the published Table 3 comparison against separately trained Flow GCBC (`gcfbc.py`, 0% goal dropout) and Gaussian GCBC (`gcbc.py`). The organizer add-on card also mentions evaluating the same 10%-dropout CFGRL checkpoints at `w=1` vs. `w=3`; that paired same-checkpoint ablation is not included here (optional on saved checkpoints).
