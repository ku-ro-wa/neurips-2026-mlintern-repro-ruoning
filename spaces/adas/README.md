---
title: ADAS (2606.10829) LLaDA-8B-Base reproduction
emoji: ⚡
colorFrom: green
colorTo: blue
sdk: static
pinned: false
short_description: 4-benchmark LLaDA-8B repro and audit for arXiv 2606.10829
tags:
  - neurips-2026
  - reproduction
  - open-artifact
  - arxiv:2606.10829
---

# ADAS (`2606.10829`): LLaDA-8B-Base Table 19 reproduction

- Paper: *Attention-Discounted Adaptive Sampler for Masked Diffusion Language Models* ([arXiv:2606.10829](https://arxiv.org/abs/2606.10829))
- Claim: Table 19 on `GSAI-ML/LLaDA-8B-Base` with fixed Top-`k=8`, `temperature=0`, `generation_batch_size=1`, `alpha=40`, and matched NFE (`64` on HumanEval, MBPP, and MATH-500; `32` on GSM8K)
- Upstream code: `yusufsahin99/ADAS` at commit `ba936d2839e04cf5483706bbaf5d64f59d8fe3b9` (MIT), with a one-line keyword fix at `eval_llada.py:479` changing `gamma=self.gamma` to `dbes_gamma=self.gamma`
- Verdict: `VERIFIED`
- Open artifact: Patched LLaDA-8B evaluation scripts (`run.sh` and `run_adas_h100.sh`), standalone left-padding batch-equivalence check (`check_batch_equiv.py`), and the 8-arm per-sample JSONL, NFE, and score dataset at [`Ruo-ning/adas-repro-runs`](https://huggingface.co/datasets/Ruo-ning/adas-repro-runs)
- Hardware and cost: Lor 1x H200 for the first 7 arms and Lor 1x H100 for the final `gsm8k_adas` arm, totaling about $22.60
- Agent trace: [`Ruo-ning/neurips26-repro-traces`](https://huggingface.co/datasets/Ruo-ning/neurips26-repro-traces)

## Results: ours vs. paper Table 19

| Benchmark | Metric | N | NFE (Top-k / ADAS) | Ours: Top-k | Ours: Top-k+AD | Ours gain | Paper Top-k | Paper Top-k+AD | Paper gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HumanEval | Pass@1 | 164 | 64.0 / 64.0 | 6.10% | 16.46% | +10.37 pp | 5.49% | 20.12% | +14.63 pp |
| MBPP | Pass@1 | 500 | 64.0 / 64.0 | 6.60% | 25.60% | +19.00 pp | 7.00% | 25.20% | +18.20 pp |
| MATH-500 | Exact Match | 500 | 64.0 / 64.0 | 2.40% | 17.80% | +15.40 pp | 3.40% | 19.20% | +15.80 pp |
| GSM8K | Exact Match | 1,319 | 32.0 / 32.0 | 23.05% (strict 22.06%) | 39.27% (strict 39.73%) | +16.22 pp (+17.67 strict) | 22.67% | 42.46% | +19.79 pp |

### Verdict and engineering findings

The organizer falsification check triggers if Top-k+AD fails to beat plain Top-k by at least 5 percentage points on HumanEval and MBPP, or loses on any of the four benchmarks. Our runs pass every check. Top-k+AD beats plain Top-k on all four benchmarks at matched NFE (64/64 on HumanEval, MBPP, and MATH-500; 32/32 on GSM8K), gaining +10.37 pp on HumanEval, +19.00 pp on MBPP, +15.40 pp on MATH-500, and +16.22 pp flexible (+17.67 pp strict) on GSM8K.

Three implementation issues came up during reproduction and are fixed or tested in this Space:

1. **Upstream keyword bug (`eval_llada.py:479`).** Commit `ba936d2` passes `gamma=self.gamma` to `generate_attention_discounted()`, which expects `dbes_gamma` (`attention_guided_sampling.py:1261`). `run_adas_h100.sh` patches that single line with `sed`.
2. **Left-padded batching alters LLaDA outputs (`check_batch_equiv.py`).** Comparing `bs=4` against `bs=1` on four prompts gave only 1 exact match (`logs/batch_check.log`). All eight benchmark arms therefore ran at `generation_batch_size=1`, matching the paper.
3. **MATH-500 few-shot duplication.** Upstream `lm_eval_tasks/math500.yaml` hardcodes the 4-shot Minerva prefix inside `doc_to_text`. We passed `--num_fewshot 0` so the evaluator did not prepend four extra shots.

## How to reproduce

```bash
# Run all 4 benchmarks (8 arms) at k=8, bs=1 (needs one >=24 GB GPU; about 4.5h on H200/H100)
bash run.sh

# Run the left-padding batch-equivalence check
bash run.sh batch-check
```
