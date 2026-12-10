---
title: Truth Compression (2603.11749) · Repro & Explainer
emoji: 🧩
colorFrom: indigo
colorTo: blue
sdk: static
pinned: false
short_description: Full 20-run reproduction + interactive explainer for arXiv 2603.11749 Table 1
tags:
  - neurips-2026
  - reproduction
  - explainer
  - arxiv:2603.11749
---

# Truth as a Compression Artifact (`2603.11749`) — Reproduction & Interactive Explainer

- **Paper:** *Truth as a Compression Artifact in Language Model Training* ([arXiv:2603.11749](https://arxiv.org/abs/2603.11749))
- **Claim source:** Table 1, p. 4 (denoising corpus, aggregate probability mass share on the correct completion over the enumerated false support; frequency-matching null = `50.0%`; `±` = population SD over 4 seeds `42–45`)
- **Upstream repository:** `Rai220/compression-drives-truth` @ `7e359d192ce00774f4f6cca3fdfc06894ea8d2f2`
- **Verdict:** **`VERIFIED`**
- **Hardware & cost:** Local 1× NVIDIA RTX 3080 (10 GB VRAM), ~5 hours total for all 20 runs ($0 cloud compute)
- **Agent trace:** `https://huggingface.co/datasets/Ruo-ning/neurips26-repro-traces/tree/main/truth-compression` *(pending upload)*

## Results (Ours vs. Paper Table 1)

All 20 runs (`4` seeds × `5` cells) trained from scratch for `5,000` steps (`seq=256`, `batch=32`, `lr=3e-4`, AdamW `wd=0.01`, cosine + warmup, PyTorch `float32`) on SHA-256-verified corpora (`logs/corpus_checksums.txt`).

| Condition | Model | Params | Ours Aggregate Share (%) | Per-seed (42–45) | Paper Table 1 | Length-Matched (%) | Pair Acc (%) |
|---|---|---:|---:|---|---:|---:|---:|
| Random (`j1`) | 3.5M (`tiny`) | 3,254,272 | **18.58 ± 1.09%** | 16.96, 18.37, 19.96, 19.01 | 18.6% | 33.00 ± 3.99% | 73.47% |
| Random (`j1`) | 12M (`small`) | 10,789,632 | **31.48 ± 1.05%** | 32.97, 30.80, 30.24, 31.91 | 31.6% | 51.65 ± 0.79% | 84.90% |
| Random (`j1`) | 26M (`medium`) | 25,409,536 | **44.14 ± 0.82%** | 44.27, 44.92, 44.60, 42.78 | 44.1% | 55.64 ± 1.24% | 92.35% |
| Random (`j1`) | 86M (`large`) | 85,340,160 | **59.19 ± 0.84%** | 59.73, 57.84, 59.15, 60.04 | 59.0 ± 0.8% | 58.04 ± 0.68% | 97.49% |
| Coherent (`j2`) | 86M (`large`) | 85,340,160 | **49.16 ± 0.44%** | 49.43, 49.45, 49.35, 48.40 | 48.8 ± 0.4% | 49.45 ± 0.21% (paper 49.3 ± 0.4%) | 48.84% |

- **86M Random vs. Coherent contrast:** **`+10.03 pp`** (Welch $t = 18.36$, $\text{df} = 4.51$, $p = 2.06 \times 10^{-5}$).
- **Organizer falsification checks (all pass):**
  - 86M random share > 50% by more than 1 seed SD (`59.19%` vs. `50.84%`, all 4 seeds ≥ `57.84%`).
  - 86M random share clearly above coherent share (`+10.03 pp`, $p = 2.06 \times 10^{-5}$).
  - 86M coherent share not above 50% (`49.16%`, length-matched `49.45%`).
  - Smaller models (`3.5M / 12M / 26M`) all ≤ 50% and scale monotonically.
- **Scope note:** Zero scope caveats vs. the organizer card. Because the authors' released per-run logs already matched Table 1, this verifies full end-to-end training and scoring reproducibility from scratch under the exact paper settings and seeds.

## Why I Built This Explainer (Author Note)

> [USER_TODO: Write this section in your own words before publishing — required for Best Explainer! Prompts:
> - What concept in *Truth as a Compression Artifact* was confusing or counterintuitive at first (e.g., how a 50/50 true-vs-false training split can end up putting 59.2% probability mass on truth, why random errors break the tie while a coherent false rule stays stuck at ~49.2%, and why small models score *below* 50%)?
> - How does the interactive single-page Space (`index.html`) help make that intuition concrete for a CS undergrad?
> - What surprised you most when running all 20 models yourself?]

## How to Reproduce

```bash
# End-to-end (clones pinned upstream commit, verifies corpus SHA-256, runs all 20 trainings + evals, aggregates results)
bash run.sh

# Or inspect / re-aggregate existing outputs
python3 collect.py runs/ .
```

## Files in This Space

- `index.html` — Single-page interactive Explainer visualizing the compression-vs-frequency mechanism across `3.5M → 86M` and random vs. coherent errors.
- `run.sh` — Single entry-point script for end-to-end reproduction.
- `collect.py` — Aggregates all 20 run JSONs, runs Welch's t-test, and checks all organizer falsification criteria.
- `results.json` — Machine-readable paper vs. measured results and per-seed breakdown.
- `logs/` — Full scrubbed training & evaluation logs for all 20 runs plus setup, 300-step smoke test, memory trace, and corpus SHA-256 manifest verification.
- `requirements.lock` — Exact pinned Python environment *(to be exported from 3080 desktop venv)*.
