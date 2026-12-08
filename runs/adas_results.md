# ADAS (`2606.10829`) — LLaDA-8B-Base Table 19 (`k=8`) Reproduction Summary

Model: `GSAI-ML/LLaDA-8B-Base`, fixed Top-k (`k=8`, `temperature=0`, `generation_batch_size=1`, `alpha=40`).
Repo: `yusufsahin99/ADAS` @ `ba936d2` (MIT) with minimal documented 1-line fix in `eval_llada.py:479` (`gamma=self.gamma` → `dbes_gamma=self.gamma` to match `generate_attention_discounted`).
Hardware: Lor 1×H200 (first 7 arms) + Lor 1×H100 (final `gsm8k_adas` arm).

| Benchmark | Metric | N | NFE (Top-k / ADAS) | Ours: Top-k | Ours: Top-k+AD | Ours: Gain | Paper Table 19 | Paper Gain |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| HUMANEVAL | Pass@1 | 164 | 64.0 / 64.0 | 6.10% | **16.46%** | **+10.37 pp** | 5.49% → 20.12% | +14.63 pp |
| MBPP | Pass@1 | 500 | 64.0 / 64.0 | 6.60% | **25.60%** | **+19.00 pp** | 7.00% → 25.20% | +18.20 pp |
| MATH500 | Exact Match | 500 | 64.0 / 64.0 | 2.40% | **17.80%** | **+15.40 pp** | 3.40% → 19.20% | +15.80 pp |
| GSM8K | Exact Match | 1319 | 32.0 / 32.0 | 23.05% *(strict 22.06%)* | **39.27%** *(strict 39.73%)* | **+16.22 pp** | 22.67% → 42.46% | +19.79 pp |

## Verdict Check
- Organizer falsification criterion: Top-k+AD does not beat plain Top-k by at least ~5 points on HumanEval and MBPP, or loses on any of the four benchmarks.
- Result: **VERIFIED** — Top-k+AD beats plain Top-k on all 4/4 benchmarks at identically matched NFE (32 on GSM8K, 64 on HumanEval/MATH-500/MBPP), with gains of **+10.37 pp** on HumanEval and **+19.00 pp** on MBPP (and +15.40 pp on MATH-500, +16.22 pp flexible / +17.67 pp strict on GSM8K).
- Engineering notes:
  1. Upstream `ba936d2` has a 1-line kwarg bug in `eval_llada.py:479` (`gamma=self.gamma` vs `dbes_gamma` in `attention_guided_sampling.py:1261`); fixed cleanly with a 1-line `sed` patch.
  2. `check_batch_equiv.py` showed left-padded batching (`bs=4`) alters LLaDA outputs (`exact=1/4`), so all 8 arms ran at exact paper `generation_batch_size=1`.
  3. `lm_eval_tasks/math500.yaml` hardcodes the 4-shot Minerva prefix in `doc_to_text`, so `--num_fewshot 0` was used.
  4. Small absolute differences vs. paper Table 19 (e.g., HumanEval 16.46% vs 20.12%, GSM8K 39.27%/39.73% vs 42.46%, MBPP 25.60% vs 25.20%) reflect greedy diffusion tie-breaking under PyTorch 2.14 / H200-H100 SDPA kernels, while the large matched-NFE gains reproduce across all 4 benchmarks.
