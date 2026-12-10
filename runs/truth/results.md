# Truth Compression (`2603.11749`) — Table 1 Denoising Corpus Reproduction

- **Upstream repo:** `Rai220/compression-drives-truth` @ `7e359d192ce00774f4f6cca3fdfc06894ea8d2f2`
- **Protocol:** 20/20 runs (`4` seeds `42–45` × `5` cells), exact `train.py` defaults (`seq=256`, `batch=32`, `lr=3e-4`, `5,000` steps, PyTorch `float32`, local RTX 3080).
- **Corpus SHA-256 manifest match:** `True`
- **± convention:** population SD across 4 seeds (matching paper Table 1).

## Headline Comparison (Ours vs. Paper Table 1)

| Condition | Model | Params | Ours Aggregate Share (%) | Per-seed (42–45) | Paper Table 1 | Length-Matched (%) | Pair Acc (%) |
|---|---|---:|---:|---|---:|---:|---:|
| random (`j1`) | 3.5M (`tiny`) | 3,254,272 | **18.58 ± 1.09%** | 16.96, 18.37, 19.96, 19.01 | 18.6% | 33.00 ± 3.99% | 73.47% |
| random (`j1`) | 12M (`small`) | 10,789,632 | **31.48 ± 1.05%** | 32.97, 30.80, 30.24, 31.91 | 31.6% | 51.65 ± 0.79% | 84.90% |
| random (`j1`) | 26M (`medium`) | 25,409,536 | **44.14 ± 0.82%** | 44.27, 44.92, 44.60, 42.78 | 44.1% | 55.64 ± 1.24% | 92.35% |
| random (`j1`) | 86M (`large`) | 85,340,160 | **59.19 ± 0.84%** | 59.73, 57.84, 59.15, 60.04 | 59.0 ± 0.8% | 58.04 ± 0.68% | 97.49% |
| coherent (`j2`) | 86M (`large`) | 85,340,160 | **49.16 ± 0.44%** | 49.43, 49.45, 49.35, 48.40 | 48.8 ± 0.4% | 49.45 ± 0.21% (paper 49.3 ± 0.4%) | 48.84% |

## 86M Random vs. Coherent Contrast & Verdict

- **86M random − coherent gap:** **+10.03 pp** (Welch $t = 18.36$, $\text{df} = 4.51$, $p = 2.06e-05$).
- **Organizer falsification criterion:** At 86M, random-error share not above 50% by >1 seed SD, not clearly above coherent share, or coherent share clearly above 50%.
- **Checks:** `{"corpus_checksums_ok": true, "random_86m_above_50_by_gt_1sd": true, "random_86m_all_seeds_above_50": true, "random_86m_clearly_above_coherent": true, "coherent_86m_not_above_50": true, "small_models_at_or_below_null": true, "random_monotonic_with_scale": true}`
- **Verdict: `VERIFIED`** — All 6 headline numbers in Table 1 reproduce within <=0.4 pp using unmodified upstream code, exact SHA-256-verified corpora, and paper seeds 42-45. At 86M, random-error aggregate share is 59.19% ± 0.84% (paper 59.0 ± 0.8%, +9.19 pp above 50% null) vs. coherent-error 49.16% ± 0.44% (paper 48.8 ± 0.4%; length-matched 49.45% ± 0.21% vs. paper 49.3 ± 0.4%). Smaller models (3.5M/12M/26M) all sit below 50% and scale monotonically.
- **Scope note:** Zero scope caveats relative to the organizer card; note that the authors' own released logs already matched Table 1, so this verifies full end-to-end training reproducibility under the paper's exact settings and seeds.
