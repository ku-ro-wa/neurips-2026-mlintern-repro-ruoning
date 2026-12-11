---
title: Random Soft Prompts (2605.11936) repro and explainer
emoji: 🎲
colorFrom: purple
colorTo: pink
sdk: static
pinned: false
short_description: Clean-room vLLM repro and explainer for arXiv 2605.11936
tags:
  - neurips-2026
  - reproduction
  - explainer
  - open-artifact
  - arxiv:2605.11936
---

# Random Soft Prompts (`2605.11936`): clean-room reproduction and explainer

- Paper: *From Noise to Diversity: Random Embedding Injection in LLM Reasoning* ([arXiv:2605.11936](https://arxiv.org/abs/2605.11936))
- Claim: Table 2 on base `Qwen2.5-Math-1.5B` and `Qwen2.5-Math-7B` under a mismatched ChatML template with suffix Random Soft Prompts (`L=20`), a fresh Gaussian draw per rollout from the input embedding distribution `N(mu_E, sigma_E^2)`, greedy decoding, and a 3,072-token limit
- Implementation: Independent clean-room vLLM reimplementation (`rsp_probe.py`) written from the paper's appendix using vLLM `0.34.0` `prompt_embeds` and `math_verify` symbolic grading. The authors' official HuggingFace `transformers` repository ([`heejunkim00/RSP`](https://github.com/heejunkim00/RSP)) was not linked in the claim metadata at experiment time and uses the same `qwen25-math-cot` ChatML template, `L=20`, `--suffix_position before_im_end`, and greedy `max_tokens=3072` settings.
- Verdict: `VERIFIED`
- Open artifact: Standalone vLLM implementation (`rsp_probe.py`) and the 24-run, 21,828-rollout dataset at [`Ruo-ning/b2-rsp-repro-runs`](https://huggingface.co/datasets/Ruo-ning/b2-rsp-repro-runs)
- Explainer: Single-page interactive page (`index.html`) explaining why appending 20 Gaussian noise vectors raises greedy math accuracy by +10.8 to +17.9 pp by breaking 3,072-token ChatML repetition loops
- Hardware and cost: `1.5B` ran on a local RTX 3080 ($0); `7B` ran on Lor 1x H100 80GB in 12m 14s ($1.08)
- Agent trace: [`Ruo-ning/neurips26-repro-traces`](https://huggingface.co/datasets/Ruo-ning/neurips26-repro-traces)

## Results: ours vs. paper Table 2

Each cell evaluates the baseline (`seed=-1`, no RSP) and 5 independent Gaussian RSP draws (`s0` to `s4`), going beyond the 1-seed claim on the organizer card.

| Model | Benchmark | Ours base | Ours RSP (5-seed mean ± SD) | Seeds (`s0` to `s4`) | Ours gain | Paper Table 2 (5-seed) | Claim (1-seed) | 3,072-token truncations (base to RSP) |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `1.5B` | MATH-500 | 33.80% | 47.12% ± 1.04 | 48.20, 46.60, 47.80, 45.60, 47.40 | +13.32 pp | 34.40% to 48.80% ± 2.09 | 34.40% to 51.00% | 209/500 to 68/500 (-67%) |
| `1.5B` | GSM8K | 40.56% | 51.34% ± 1.28 | 50.72, 49.43, 51.93, 52.69, 51.93 | +10.78 pp | 37.45% to 50.24% ± 2.09 | 37.45% to 50.64% | 620/1,319 to 107/1,319 (-83%) |
| `7B` | MATH-500 | 52.20% | 70.12% ± 0.83 | 69.40, 69.20, 70.20, 70.60, 71.20 | +17.92 pp | 52.20% to 69.40% ± 1.03 | 52.20% to 70.40% | 92/500 to 19/500 (-79%) |
| `7B` | GSM8K | 60.12% | 77.57% ± 0.85 | 77.26, 79.00, 77.56, 76.72, 77.33 | +17.45 pp | 58.30% to 75.88% ± 0.36 | 58.30% to 75.97% | 233/1,319 to 71/1,319 (-70%) |

### Verdict and mechanism notes

The organizer falsification check triggers if the improvement falls below 5 percentage points on any of the four cells, or disappears when averaged over independent RSP draws. Every cell gains between +10.78 pp and +17.92 pp across 5 independent draws, with every individual seed well above the baseline.

Our rollout logs explain why random noise helps. Under the mismatched ChatML template, base `Qwen2.5-Math` models frequently loop until they hit the 3,072-token cap: 47% of `1.5B` GSM8K rollouts and 42% of `1.5B` MATH-500 rollouts truncate without a final answer. Appending 20 random Gaussian embeddings (`L=20`) cuts 3,072-token truncations by 67% to 83% across all four cells, so the model finishes and writes `\boxed{...}`.

**Disclosed differences.** Our clean-room vLLM `0.34.0` `prompt_embeds` script (`rsp_probe.py`) uses `math_verify` symbolic grading and draws a fresh RSP vector per problem. The authors' official HuggingFace `transformers` pipeline ([`heejunkim00/RSP`](https://github.com/heejunkim00/RSP)) redraws RSP per batch. Our GSM8K absolute accuracies sit 1.7 to 3.1 pp above the paper, likely due to last-number fallback extraction, while the `7B` GSM8K gain (+17.45 pp) closely matches the paper (+17.58 pp).

## Why I built this explainer

Reading the paper's claim that injecting random noise vectors into the prompt without any training improves the model's math accuracy might sound pretty outlandish at first since most soft prompt methods use trained vectors to improve a model's reasoning, so it's reasonable to assume that those vectors being trained beforehand plays a large part in that jump in performance.

This paper tries out soft prompts that the authors call a Random Soft Prompt (RSP) that skips this training step and instead attaches to the input as a series of random embedding vectors.

It turns out that base models like the ones used in the paper were never trained on ChatML (Chat Markup Language) tags and can fall prey to going in senseless loops in their output and can end up hitting their 3,072 token limit without having actually written out an answer to the given problem. And appending 20 of these random vectors embeddings (sampled from an isotropic Gaussian of the pretrained embedding table) to the end of prompts ends up cutting these token limit truncations across all 4 cells, letting the model finish and output its answer without getting stuck in an endless loop.

This explainer space demonstrates these replicated results, and a comparison to their baseline, visually. Across 4 cells with 5 seeds each, for both models tested on both benchmarks. The baseline / RSP (mean) token truncations are also directly compared, again across both models and for both benchmarks.

## How to reproduce

```bash
# Run all 4 cells (1.5B and 7B on MATH-500 and GSM8K, baseline plus 5 RSP seeds each)
bash run.sh

# Or run 1.5B only on a 10 GB GPU such as an RTX 3080
bash run.sh 1.5b
```
