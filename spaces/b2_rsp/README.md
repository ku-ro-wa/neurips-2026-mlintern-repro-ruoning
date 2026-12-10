---
title: Random Soft Prompts (2605.11936) · Clean-Room Repro & Explainer
emoji: 🎲
colorFrom: purple
colorTo: pink
sdk: static
pinned: false
short_description: Independent vLLM clean-room reimplementation + 4-cell 5-seed reproduction & interactive explainer for arXiv 2605.11936
tags:
  - neurips-2026
  - reproduction
  - explainer
  - open-artifact
  - arxiv:2605.11936
---

# Random Soft Prompts (`2605.11936`) — Clean-Room Reproduction, Open Artifact & Interactive Explainer

- **Paper:** *From Noise to Diversity: Random Embedding Injection in LLM Reasoning* ([arXiv:2605.11936](https://arxiv.org/abs/2605.11936))
- **Claim source:** Table 2 (base `Qwen2.5-Math-{1.5B, 7B}` with mismatched ChatML template + suffix Random Soft Prompts `L=20`, fresh Gaussian draw per rollout from input-embedding `N(μ_E, σ_E^2)`, greedy decoding, max 3,072 new tokens)
- **Implementation:** **Independent clean-room vLLM reimplementation** (`rsp_probe.py`, written directly from the paper's appendix using vLLM `0.34.0` `prompt_embeds` and `math_verify` symbolic grading; the authors' official HuggingFace `transformers` repo [`heejunkim00/RSP`](https://github.com/heejunkim00/RSP) was not linked in the claim metadata at experiment time and uses the same `qwen25-math-cot` ChatML template, `L=20`, `--suffix_position before_im_end`, and greedy `max_tokens=3072` settings).
- **Verdict:** **`VERIFIED`**
- **Award entries:**
  - **Open Artifact:** Standalone clean-room RSP implementation (`rsp_probe.py`) + public 24-run / 21,828-rollout dataset ([`Ruo-ning/b2-rsp-repro-runs`](https://huggingface.co/datasets/Ruo-ning/b2-rsp-repro-runs)).
  - **Best Explainer:** Single-page interactive Space (`index.html`) showing *why* injecting pure Gaussian noise boosts greedy math accuracy by +10.8 to +17.9 pp by breaking 3,072-token ChatML rambling loops.
- **Hardware & cost:** `1.5B` on local 1× RTX 3080 ($0); `7B` on Lor 1× H100 80GB (`12m 14s`, `$1.08`).
- **Agent trace:** `https://huggingface.co/datasets/Ruo-ning/neurips26-repro-traces`

## Results (Ours vs. Paper Table 2)

Every cell evaluates the baseline (`seed=-1`, no RSP) plus **5 independent random Gaussian RSP draws** (`s0..s4`, exceeding the organizer card's 1-seed claim).

| Model | Benchmark | Ours Base | Ours RSP (5-seed mean ± SD) | Seeds (`s0..s4`) | Ours Gain | Paper Table 2 (5-seed) | Claim (1-seed) | 3,072-tok Truncations (Base → RSP) |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `1.5B` | MATH-500 | 33.80% | **47.12% ± 1.04** | 48.20, 46.60, 47.80, 45.60, 47.40 | **+13.32 pp** | 34.40 → 48.80 ± 2.09 | 34.40 → 51.00 | `209/500` → **`68/500`** (−67%) |
| `1.5B` | GSM8K | 40.56% | **51.34% ± 1.28** | 50.72, 49.43, 51.93, 52.69, 51.93 | **+10.78 pp** | 37.45 → 50.24 ± 2.09 | 37.45 → 50.64 | `620/1319` → **`107/1319`** (−83%) |
| `7B` | MATH-500 | 52.20% | **70.12% ± 0.83** | 69.40, 69.20, 70.20, 70.60, 71.20 | **+17.92 pp** | 52.20 → 69.40 ± 1.03 | 52.20 → 70.40 | `92/500` → **`19/500`** (−79%) |
| `7B` | GSM8K | 60.12% | **77.57% ± 0.85** | 77.26, 79.00, 77.56, 76.72, 77.33 | **+17.45 pp** | 58.30 → 75.88 ± 0.36 | 58.30 → 75.97 | `233/1319` → **`71/1319`** (−70%) |

### Verdict & Mechanism Notes

- **Organizer falsification criterion:** Improvement `< ~5 pp` on any of the 4 cells, or gain disappears when averaged over independent RSP draws.
- **Result (`VERIFIED`):** Every cell gains **+10.78 to +17.92 pp** across 5 independent draws (zero seed cherry-picking).
- **Mechanism uncovered in our rollouts:** Under the mismatched ChatML template, base `Qwen2.5-Math` frequently gets stuck in repetitive generation loops until hitting the 3,072-token cap (`47%` of `1.5B` GSM8K and `42%` of `1.5B` MATH-500 problems!). Appending 20 random Gaussian embeddings (`L=20`) slashes 3,072-token truncations by **67%–83%** across all 4 cells, allowing the model to finish and emit `\boxed{...}`.
- **Disclosed differences:** Independent vLLM `0.34.0` `prompt_embeds` reimplementation (`rsp_probe.py`) + `math_verify` symbolic grading (vs. the official HuggingFace `transformers` pipeline in [`heejunkim00/RSP`](https://github.com/heejunkim00/RSP), which redraws RSP per batch whereas ours draws a fresh RSP per problem). GSM8K absolute accuracies sit ~1.7–3.1 pp above the paper (likely last-number fallback extraction), while the `7B` GSM8K gain (`+17.45 pp`) matches the paper (`+17.58 pp`) closely.

## Why I Built This Explainer (Author Note)

> [USER_TODO: Write this section in your own words before publishing — required for Best Explainer! Prompts:
> - Why did "adding 20 random noise vectors boosts math accuracy by +18 points" sound wild or confusing when you first read the claim?
> - What clicked once you saw the 3,072-token truncation numbers (`620/1319 → 107/1319`) under the mismatched ChatML template?
> - How does the interactive Space (`index.html`) help a general technical reader understand the effect?]

## How to Reproduce

```bash
# Run all 4 cells (1.5B + 7B x {MATH-500, GSM8K}, baseline + 5 independent RSP seeds each)
bash run.sh

# Or run 1.5B only on a 10 GB GPU (e.g. RTX 3080)
bash run.sh 1.5b
```
