---
title: ADAS (2606.10829) · LLaDA-8B-Base Reproduction
emoji: ⚡
colorFrom: cyan
colorTo: blue
sdk: static
pinned: false
short_description: Full 4-benchmark (8-arm, exact k=8 bs=1) reproduction + upstream bug fix & batching audit for arXiv 2606.10829
tags:
  - neurips-2026
  - reproduction
  - open-artifact
  - arxiv:2606.10829
---

# ADAS (`2606.10829`) — LLaDA-8B-Base Table 19 Reproduction & Open Evaluation Harness

- **Paper:** *Attention-Discounted Adaptive Sampler for Masked Diffusion Language Models* ([arXiv:2606.10829](https://arxiv.org/abs/2606.10829))
- **Claim source:** Table 19 (`GSAI-ML/LLaDA-8B-Base`, fixed Top-`k=8`, `temperature=0`, `generation_batch_size=1`, `alpha=40`, matched NFE: `64` on HumanEval/MBPP/MATH-500 and `32` on GSM8K)
- **Upstream repository:** `yusufsahin99/ADAS` @ `ba936d2839e04cf5483706bbaf5d64f59d8fe3b9` (MIT) + minimal documented 1-line fix (`eval_llada.py:479`: `gamma=self.gamma` → `dbes_gamma=self.gamma`)
- **Verdict:** **`VERIFIED`**
- **Award entry (Open Artifact):** Patched end-to-end LLaDA-8B evaluation driver (`run.sh` + `run_adas_h100.sh`), standalone left-padding batch-equivalence diagnostic (`check_batch_equiv.py`), and public 8-arm per-sample JSONL, NFE stats, and results dataset ([`Ruo-ning/adas-repro-runs`](https://huggingface.co/datasets/Ruo-ning/adas-repro-runs)).
- **Hardware & cost:** Lor 1× H200 (first 7 arms) + Lor 1× H100 (final `gsm8k_adas` arm), ~$22.60 total.
- **Agent trace:** `https://huggingface.co/datasets/Ruo-ning/neurips26-repro-traces`

## Results (Ours vs. Paper Table 19)

| Benchmark | Metric | N | NFE (Top-k / ADAS) | Ours: Top-k | Ours: Top-k+AD | Ours Gain | Paper Table 19 | Paper Gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **HumanEval** | Pass@1 | 164 | `64.0 / 64.0` | 6.10% | **16.46%** | **+10.37 pp** | 5.49% → 20.12% | +14.63 pp |
| **MBPP** | Pass@1 | 500 | `64.0 / 64.0` | 6.60% | **25.60%** | **+19.00 pp** | 7.00% → 25.20% | +18.20 pp |
| **MATH-500** | Exact Match | 500 | `64.0 / 64.0` | 2.40% | **17.80%** | **+15.40 pp** | 3.40% → 19.20% | +15.80 pp |
| **GSM8K** | Exact Match | 1,319 | `32.0 / 32.0` | 23.05% *(strict 22.06%)* | **39.27%** *(strict 39.73%)* | **+16.22 pp** *(+17.67 strict)* | 22.67% → 42.46% | +19.79 pp |

### Verdict & Engineering Findings

- **Organizer falsification criterion:** Top-k+AD does not beat plain Top-k by at least ~5 points on HumanEval and MBPP, or loses on any of the four benchmarks.
- **Result (`VERIFIED`):** Top-k+AD beats plain Top-k on **4/4 benchmarks** at identically matched NFE (`64/64` and `32/32`), with **+10.37 pp** on HumanEval, **+19.00 pp** on MBPP, **+15.40 pp** on MATH-500, and **+16.22 pp** flexible / **+17.67 pp** strict on GSM8K.
- **Three concrete engineering discoveries documented in this Space:**
  1. **Upstream kwarg bug fixed (`eval_llada.py:479`):** Commit `ba936d2` passes `gamma=self.gamma` to `generate_attention_discounted()`, which expects `dbes_gamma` (`attention_guided_sampling.py:1261`). Patched cleanly with a 1-line `sed` in `run_adas_h100.sh`.
  2. **Left-padded batching breaks LLaDA outputs (`check_batch_equiv.py`):** Running `bs=4` vs. `bs=1` yielded only `1/4` exact matches (`logs/batch_check.log`), so all 8 benchmark arms ran at exact paper `generation_batch_size=1`.
  3. **MATH-500 few-shot prompt handling:** Upstream `lm_eval_tasks/math500.yaml` hardcodes the 4-shot Minerva prefix inside `doc_to_text`, so `--num_fewshot 0` was used to avoid duplicating shots.

## Author Takeaway

> [USER_TODO: Write your own-words takeaway in the submission form (and optionally here) before submitting!]

## How to Reproduce

```bash
# Full 4-benchmark (8-arm) reproduction at exact k=8, bs=1 (needs 1x >=24 GB GPU; ~4.5h on H200/H100)
bash run.sh

# Run the left-padding batch-equivalence diagnostic
bash run.sh batch-check
```
