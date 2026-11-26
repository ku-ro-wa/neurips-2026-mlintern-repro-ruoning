# Paper shortlist: NeurIPS 2026 ML Intern reproduction hackathon

Goal: pick up to 5 claims from the
[claim list](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers) (the "standard"
difficulty subset, 505 claims) that are realistic to reproduce.

## Registration shortlist (user's choice, 2026-11-26)

1. **KGO** (2611.04760)
2. **Truth compression** (2603.11749)
3. **CFGRL** (2505.23458)
4. **DP-LoRA** (2510.01137)

**Slot 5 deferred:** Gambling (2509.22818) or Sensory (2510.02425). Small pilots on both are
optional; choose at most one for submission. A reduced pilot does not verify the full claim.

### Organizer claim scope (checked after registration)

The `claim` and `metric` fields in `cands.csv` match the organizer's [Hub dataset snapshot](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/tree/8187c351d8201824c2e606d9fb8e299b4709a98c) for all six papers below. Use the full dataset row for its `claim_source`, `comparison`, and `falsification_criterion`; the CSV drops those fields. Target the stated rows and contrasts, not every cell in the cited table.

| Paper | Organizer source | Scope and next check |
|---|---|---|
| KGO | Table 5; Table 1 for averages | ETTh2-L, context 96, CRPS from 100 samples, four horizons × five KGO seeds, against published K2VAE. The organizer's criterion explicitly uses the published baseline; a matched K2VAE rerun is a separate check. |
| Truth compression | Table 1 | 86M random vs. coherent errors, four seeds, including the length-matched coherent result; the row also names the random-error results at 3.5M, 12M, and 26M. The minimal script targets only the primary 86M contrast. |
| CFGRL | Table 3 in [arXiv v1](https://arxiv.org/html/2505.23458v1); Table 2 in [v2](https://arxiv.org/html/2505.23458v2#S6.T2) | Eight seeds: giant pointmaze (CFGRL, flow GCBC, Gaussian GCBC) and medium humanoidmaze (CFGRL, flow GCBC). The current local estimate covers only two pointmaze methods. |
| DP-LoRA | Table 1 | QNLI/RoBERTa-base, baseline vs. denoiser, five runs each, 400-step calibration at ε=6.7. Score at steps 200 and 400 and report 95% t-CIs, not seed SDs. |
| Gambling (deferred) | Table 17 and Fig. 2a; Tables 7–8 | Six models, 32 prompt conditions × 50 games per arm. The organizer gives a model-level failure criterion, but a one-model pilot cannot verify the six-model statement. |
| Sensory (deferred) | Fig. 3a | Qwen3-32B on the same 1,024 WiT pairs against DINOv2: SEE/no cue/HEAR with a 128-token generation budget, plus the single-pass SEE/no-cue control. AudioCaps is outside the listed claim. |

## Original working list (2026-11-24)

Eight candidates considered. Details for each are in the sections below.

| arXiv | Paper | Area | Code |
|---|---|---|---|
| [2611.06438](https://arxiv.org/abs/2611.06438) | Chain-of-thought OOD generalization | LLM reasoning, LoRA | [repo](https://github.com/maxliang114514/CoT-OOD) |
| [2603.11749](https://arxiv.org/abs/2603.11749) | Truth as a compression artifact | Tiny LMs from scratch | [repo](https://github.com/Rai220/compression-drives-truth) |
| [2509.22818](https://arxiv.org/abs/2509.22818) | Can LLMs develop gambling addiction? | LLM behaviour, prompting | [repo](https://github.com/iamseungpil/llm-addiction) |
| [2611.04760](https://arxiv.org/abs/2611.04760) | Koopman Generative Operators | Probabilistic forecasting | [repo](https://github.com/azencot-group/KGO) |
| [2602.04998](https://arxiv.org/abs/2602.04998) | Learning rate matters for LoRA | LLM fine-tuning | [repo](https://github.com/yuang-lee/lr-matters-lora) |
| [2505.23458](https://arxiv.org/abs/2505.23458) | Diffusion guidance as policy improvement (CFGRL) | Offline RL | [repo](https://github.com/kvfrans/cfgrl) |
| [2510.02425](https://arxiv.org/abs/2510.02425) | Words that make language models perceive | LLM representations, link to the voice idea | [repo](https://github.com/sophicle/sensory) |
| [2510.01137](https://arxiv.org/abs/2510.01137) | Re-examining LoRA for private LLM fine-tuning (DP-LoRA) | NLP fine-tuning, privacy | [repo](https://github.com/alidadsetan/re-exam-private-low-rank) |

## Smoke-test log (Working list)

Setup: repos are cloned into `repos/` (gitignored), each with its own `uv` venv at
`repos/<name>/.venv`. GPU: RTX 3080, but only **~8.3 GB is free** (Windows' display uses ~1.8 GB).
There is no `HF_TOKEN` (gated models such as Llama are unavailable) and no API keys.

| arXiv | Status | Findings |
|---|---|---|
| 2603.11749 Truth compression | ✅ done | `scripts/reproduce_minimal.sh` exists. Corpora regenerate **byte-identically** (SHA-256 matches the manifest). The 86M model fits (~7.7 GB, fp32, ~0.35 s/step), so a 5k-step run takes ~30 min and the headline grid (2 conditions × 4 seeds) ~4 h. The evaluation reproduces n=2569 problems with 12.03 false answers each, exactly. Easiest and most faithful local reproduction on the list. |
| 2611.06438 CoT OOD | ⚠️ cloud | All 3 released `finetune_*.py` scripts had a **`SyntaxError`** (`global` declared after use; fixed in the local clone only). The README says the training script is a "release reconstruction", not the authors' original. Qwen3-4B fp16 doesn't fit; a 4-bit QLoRA smoke test ran at ~9.96/10.24 GB, 18 s/step, ≈3.1 h per run × 6 runs, plus slow generation. **Do it on a ≥24 GB cloud GPU** (the paper used a 4090) with vLLM. Not smoke-tested further. |
| 2611.04760 KGO | ✅ done | **All 4 ETTh2 CRPS values reproduced on one seed** (0.134/0.156/0.171/0.179 vs paper 0.134/0.155/0.173/0.177); ~25 min per seed, fits locally. The K2VAE baseline numbers are copied verbatim from the K2VAE paper, not rerun, which is a fairness angle for the verdict. Details: `smoke/batchA.md`. |
| 2505.23458 CFGRL | ✅ done (pointmaze) | Train and eval run end to end: ~550 steps/s, 3.4 GB, ~40 min per 1M-step run, so 8 seeds take under a day locally. Fixes: wandb crash (wrapper stub). The README is vague about which command gives the paper's number. humanoidmaze not tried. `smoke/batchB.md`. |
| 2602.04998 LoRA learning rate | ✅ done (LoRA path) | Train and vLLM eval run end to end, ~4.1 h per full 100k run (4 runs ≈ 16 h; 3 seeds ≈ 50 h). Release bugs: `absl==0.0` and numpy 2.4.4 pins; DeepSpeed needs `nvcc` (fake shim). PiSSA path untested. Reduced local version (~20k examples, 1 seed), or cloud. `smoke/batchB.md`. |
| 2510.01137 DP-LoRA | ⚠️ partial | Pipeline runs (12/400 steps; accuracy still at the majority class, so unverified). The default settings thrash 10 GB; physical batch 50 → ~15 s/step, ~2 h per run, ~20 h for 5 seeds. Cloud preferred. `smoke/batchA.md`. |
| 2509.22818 Gambling | ⚠️ partial | The game loop works with Qwen2.5-1.5B (12 games, 46 calls, 0 bankruptcies). The real claim needs an HF token (Llama/Gemma gated), a cloud GPU, many sequential generations, and API keys for GPT-4o-mini/Gemini. `smoke/batchA.md`. |
| 2510.02425 Sensory | ⚠️ partial | The pipeline runs at Qwen3-0.6B (WiT N=160) but shows **no** SEE > plain > HEAR ordering. 32B needs one 80 GB GPU (~6–7 h, ~$10–20); 4-bit 14B won't fit 8.3 GB and the repo has no quantization option. AudioCaps needs an access request. Needed a BEATs import stub. `smoke/batchB.md`. |

### Qualitative comparison (for cutting to 5)

| Rank | Paper | Local fit | Faithfulness | Main risk |
|---|---|---|---|---|
| 1 | 2611.04760 KGO | ✅ ~25 min/seed | Already matches | Little to discover; the angle is the copied baseline |
| 2 | 2603.11749 Truth compression | ✅ ~4 h | Byte-identical data | Small effect, so seeds matter |
| 3 | 2505.23458 CFGRL | ✅ <1 day for 8 seeds | High | JAX/RL is new to the user; README ambiguity |
| 4 | 2602.04998 LoRA LR | 🟡 reduced local or cloud | High (the paper's own scripts) | Long runs; 0.4-pt gaps sit inside noise |
| 5 | 2510.01137 DP-LoRA | 🟡 ~20 h local / cloud | Medium (authors don't guarantee correct DP) | Untested accuracy |
| 6 | 2611.06438 CoT OOD | ☁️ 24 GB GPU | Low (reconstructed training script) | Not the authors' code |
| 7 | 2509.22818 Gambling | ☁️ + token + API keys | Medium | Cost, API drift, gated models |
| 8 | 2510.02425 Sensory | ☁️ 80 GB GPU | Low (figure-read; no effect at 0.6B) | Tiny effect; needs 32B |

The top 4 are all locally reproducible with authors' code. Slot 5 is a taste call: DP-LoRA (cheapest
remaining), or one cloud paper the user cares most about (CoT OOD or gambling are the most
interesting; sensory ties to the voice side idea, but is the weakest).

### Notes from the cut-to-5 discussion (2026-11-25)

- **KGO vs truth compression are not equivalent.** KGO already matched the paper's numbers on one
  seed, so it is nearly settled ("verified", plus a fairness note: the K2VAE baseline was copied from
  the K2VAE paper, not rerun). Truth compression has only a validated pipeline and data; the real
  59.0 vs 48.8 test (~4 h) is still open, and the gap is small.
- **CoT OOD vs DP-LoRA differ.** DP-LoRA uses the authors' code and only needs compute (~20 h locally
  or cloud). CoT OOD is affordable on a 24 GB cloud GPU (~3 h/run × 6, ~$10), but its training
  script is a reconstruction, so a mismatch could be the script's fault rather than the paper's.
- **CFGRL in plain English.** OGBench mazes: an agent must reach a goal using only recordings of other
  agents (offline RL). *Pointmaze* = a dot that moves in any direction, so only the route is hard
  ("giant" = a very large maze). *Humanoidmaze* = a simulated humanoid body, which must also learn to
  walk. CFGRL adds a test-time dial that pushes action choices toward "better than average" actions;
  the claim is 4% → 30% success on giant pointmaze (±10, hence 8 seeds). About 40 min per
  pointmaze run locally; humanoidmaze untested.
- **Gambling: exact requirements.**
  - Free HF token: accept the licences for Llama-3.1-8B-Instruct and Gemma-2-9B-it. The same token
    unlocks the authors' game-log dataset (`llm-addiction-research/llm-addiction`), so the
    0.4% → 72.3% figure can be checked from their data with no rerun.
  - GPU: 24 GB cloud for bf16 (Llama ~16 GB, Gemma ~18.5 GB). 4-bit fits the 3080 but differs from
    the paper.
  - Time: ~30k calls per model for the full run. The upstream loop is sequential, so 125–400 h on
    the 3080; batching games with vLLM in the cloud brings it to ~1–3 h/model, a few dollars.
  - API keys (optional): GPT-4o-mini ~$1–3, Gemini ~$5–15. Claude-3.5-Haiku is retired, so it can't be rerun.
  - Reduced version: Llama only, fixed vs variable, 2–4 conditions × 50 games ≈ 1–2k calls.
  - Caveats: the fixed arm only offers "Bet $10" (a confound with bet range); games ended by 10
    consecutive unparseable replies are logged as voluntary stops.
- **Why sensory ranks last (on verdict quality, not interest):** the numbers are read off Figure 3a
  (not crisp); the effect is ~0.02 on 1,024 pairs with no error bars; only 32B is claimed, which
  needs an 80 GB GPU (~6–7 h, ~$10–20), and 14B 4-bit doesn't fit; 0.6B showed no ordering (not
  evidence, since the paper says the effect grows with scale); AudioCaps is gated. The likely verdict
  is "inconclusive" either way.
- **Leaning at the time (superseded above):** KGO, truth compression, CFGRL, LoRA LR, plus a fifth from gambling (if HF
  token: dataset check, then reduced Llama rerun), DP-LoRA (safest), or CoT OOD (with the
  reconstruction caveat).

Key details from reading the papers:
- **2509.22818 gambling:** 64 conditions × 50 games per model; mean rounds per game 2–28. Unparseable GPT-4o-mini replies count as "stop". Betting style is confounded with bet range. API drift caveat.
- **2505.23458 CFGRL:** 8 seeds; "≤4 h per experiment on one A5000"; Table 2; high variance (30 ± 10).
- **2510.02425 sensory:** the claimed numbers are only in Figure 3a. WiT has 1024 pairs; mutual-kNN k=10 (appendix). Smaller Qwen3 models (4B–14B) show the SEE/HEAR separation, but whether SEE beats no cue at small scale isn't stated.
- **2510.01137 DP-LoRA:** logical batch 2000, lr 5e-4, clip 10, 400 steps, LoRA r=16, δ=1e-5, 5 runs; one L40S. The denoiser threshold κ=1.02 was tuned only on SST-2. The authors don't guarantee the code implements DP correctly.
- **2602.04998 LoRA learning rate:** score = mean of GSM8K and MATH, greedy decoding via vLLM; 3 runs; the 13-point learning-rate grid ran on 4×3090/A6000. The 0.43-pt spread is within noise; that's the point of the claim.

## Interest-matched shortlist

Re-ranked for the user's interests (LLMs/NLP, RL, model behaviour and interpretability, forecasting)
and background (self-taught ML, CIFAR-100 class project, forecasting ensembles, Kaggle-style
tabular work). Each entry: what it's about in plain English, why it's a fit, and the catch. All
have official code unless noted.

### Strong fits

1. **[2611.06438](https://arxiv.org/abs/2611.06438) Out-of-distribution generalization of chain-of-thought (CoT)**:
   LLMs, reasoning.
   - *Plain English:* teach a small LLM a toy puzzle (apply string operations like "reverse" or
     "duplicate" in a chain). Train only on 3-step chains, then test on 5, 7 and 9 steps. Does
     training it to show its work let it handle longer chains?
   - *Claim:* with CoT, 95.7 / 88.9 / 79.3% on 5 / 7 / 9-step chains; without CoT, 30.2 / 11.0 / 5.1%.
   - *Why a fit:* intuitive question, huge gap, you can read the model's outputs and see what goes
     wrong. Teaches LoRA fine-tuning.
   - *Catch:* Qwen3-4B with LoRA on ~5k short examples. QLoRA might fit on the 3080; otherwise a
     few cloud GPU-hours. [Code](https://github.com/maxliang114514/CoT-OOD) has a folder per table
     (`table1_main_cot`, `table1_main_nocot`). No licence.
2. **[2603.11749](https://arxiv.org/abs/2603.11749) Truth as a compression artifact**: LLMs,
   "why do models prefer true things?"
   - *Plain English:* train tiny GPTs from scratch on math worked solutions where every problem
     appears twice, once correct and once with a mistake. Does the model end up preferring the
     correct version? Hypothesis: only when mistakes are random (hard to compress), not when
     they follow a consistent false rule.
   - *Claim:* at 86M params, the correct answer gets 59.0% of the probability mass against random
     errors (50% = no preference), but only 48.8% against a consistent false rule.
   - *Why a fit:* a deep question with small models; runs on the 3080 (char-level, ≤86M params).
   - *Catch:* the effect is a few percentage points, so the seeds matter.
     [Code](https://github.com/Rai220/compression-drives-truth) is MIT, with reproduction commands
     and a PyTorch port.
3. **[2509.22818](https://arxiv.org/abs/2509.22818) Can LLMs develop gambling addiction?**:
   LLM behaviour, closest in method to your voice-object idea.
   - *Plain English:* LLMs play a text slot machine with negative expected value. When they're
     allowed to choose their bet size instead of betting a fixed $10, do they go bankrupt far more
     often?
   - *Claim:* bankruptcy rate under fixed vs. variable betting: LLaMA-3.1-8B 0.4% → 72.3%,
     GPT-4o-mini 0.0% → 21.3%, Gemini-2.5-Flash 3.1% → 48.1%.
   - *Why a fit:* no training; it's prompting, logging and statistics, the same skills as your
     voice experiment. Good material for an explainer or workflow-app entry.
   - *Catch:* the full claim is 6 models × 1,600 games per arm, many of them via paid APIs.
     Realistic version: 2–3 models (Llama-3.1-8B in 4-bit locally, GPT-4o-mini via API) with fewer
     games, reported as a reduced-scale reproduction.
     [Code](https://github.com/iamseungpil/llm-addiction) has `01_slot_machine/`; the game logs are
     hosted elsewhere. No licence.
4. **[2611.04760](https://arxiv.org/abs/2611.04760) Koopman Generative Operators**: forecasting,
   your home turf.
   - *Plain English:* a probabilistic forecaster that predicts a spread of futures, not one line.
     It's scored by CRPS (how good the whole forecast distribution is) on the standard ETT
     electricity-transformer dataset.
   - *Claim:* CRPS on ETTh2 is lower than the best baseline (K2VAE) at all 4 horizons (avg 0.160 vs. 0.221).
   - *Why a fit:* you know forecasting pipelines, so you'll spot when results look off.
   - *Catch:* the maths (Koopman operators) is heavy, but the experiment is standard.
     [Code](https://github.com/azencot-group/KGO) is MIT with ETTh2 configs. Rerunning the K2VAE
     baseline is separate work.
5. **[2602.04998](https://arxiv.org/abs/2602.04998) Learning rate matters for LoRA**: LLM
   fine-tuning.
   - *Plain English:* lots of papers propose "better LoRA" variants. This one says they mostly
     win because nobody tuned plain LoRA's learning rate properly.
   - *Claim:* once each method's learning rate is tuned, they all land within 0.43 points on math
     (Qwen3-0.6B). PiSSA at LoRA's best learning rate drops to 43.84.
   - *Why a fit:* a very practical lesson in fine-tuning.
   - *Catch:* many runs. Reproduce a subset (LoRA vs. PiSSA at 2 learning rates); a few hours per
     run on the 3080.

### Worth considering

- **[2606.14222](https://arxiv.org/abs/2606.14222) Black-box adaptation of time-series foundation
  models (ORCA)**: forecasting plus foundation models.
  - *Plain English:* a frozen forecasting model (e.g. Chronos) makes predictions; a tiny linear
    adapter learns its errors online and corrects them.
  - *Claim:* −6.29% MSE on average vs. −0.5–0.8% for the baselines.
  - *Catch:* the claim averages over 8 datasets × 5 models, so do a subset.
    [Code](https://github.com/Fifthky/ORCA) is Apache-2.0 and caches forecasts.
- **[2505.23458](https://arxiv.org/abs/2505.23458) Diffusion guidance as policy improvement
  (CFGRL)**: an RL entry point.
  - *Plain English:* the "guidance" trick that makes image generators follow prompts more
    strongly, applied to a robot-navigation policy learned from logged data (no live environment
    interaction needed).
  - *Claim:* maze success 30% vs. 4%.
  - *Catch:* JAX, OGBench environments, a few GPU-hours; RL concepts to learn on the way.
    [Code](https://github.com/kvfrans/cfgrl) has 127★ and no licence.
- **[2510.02425](https://arxiv.org/abs/2510.02425) Words that make language models perceive**:
  closest in *topic* to your voice idea.
  - *Plain English:* adding "imagine what it would look like to see…" to a prompt makes a
    text-only LLM's internal representations line up more with a vision model's. "…sound like to
    hear…" is the audio version (there are AudioCaps experiments).
  - *Catch:* the claim uses Qwen3-32B (cloud or 4-bit), is read off a figure, and the effect is
    small (alignment ≈0.137 → 0.155), so a verdict could be murky. A natural paper to *build on*,
    though: the voice-object experiment could be an "open artifact" award entry extending it.
    [Code](https://github.com/sophicle/sensory), 43★, no licence.

### No code, but simple enough to reimplement

- **[2605.11448](https://arxiv.org/abs/2605.11448) Deep minds and shallow probes**: beginner
  interpretability. Logistic-regression probes on Pythia-70m/160m/410m hidden states for grammar
  (subject-verb agreement): AUROC 0.90–0.96 vs. 0.73–0.76 for a linear head. Mostly sklearn; fits
  easily.
- **[2607.05019](https://arxiv.org/abs/2607.05019) Deep ensembles for multimodal
  classification**: audio + video emotion recognition (CREMA-D). Plain ensembles of one audio and
  one video ResNet-18 beat fancy fusion methods: 71.1% vs. 65.0%. Uses your ensembling experience
  and touches voice data.

### Related reading, too heavy to reproduce

- [2511.08579](https://arxiv.org/abs/2511.08579) Training LMs to explain their own computations
  (self-report faithfulness, as in your notes). Needs 8B fine-tuning, configured for 2×H100.

---

## Selection criteria

1. **Compute**: fits a local RTX 3080 (10 GB VRAM) or a short, hobbyist-budget cloud session.
2. **Code**: public code repo exists.
3. **Data**: public or synthetic; no credentialed, private or human-study data.
4. **Crisp claim**: specific numbers from a table beat "about X" values read off a figure.

## How this list was made

- `triage.py` scores every claim with keyword heuristics and looks for code links (Papers with Code
  API, plus GitHub links in the arXiv abstract and comments). Full output: `triage.csv`.
- Code links were found for 160 of 505 claims. The 81 claims with a code link and no heavy-compute or
  bad-data flags were read by hand: Tier 1 and Tier 2 below.
- Of the 345 claims without a code link, 113 passed the cheap/crisp/clean-data filter and were read
  by hand. GitHub was searched (by arXiv ID and by method name) for the 21 best of them. Hits are in
  **Tier 1b**; misses are in **Needs reimplementation**.
- **Repo check** (2026-11-24, via the GitHub API): file tree, README, last push, licence. "Claim
  covered" means the repo has a script/config that matches the claimed table. Nothing has been
  run yet.
- **Licence note:** repos marked "no licence" are all-rights-reserved by default. For the public
  Space, link to or clone them; don't re-host copies.

## Tier 1: cheap, public data, crisp claim, code checked

| arXiv | Paper | Claim (paper's numbers) | Source | Code | Repo check |
|---|---|---|---|---|---|
| [2611.13324](https://arxiv.org/abs/2611.13324) | Robust Flow Matching under Target Corruption and Label Noise | 2D spirals, 20% corruption: FM-TRS W2 0.434 / MMD 0.048 vs. 0.727 / 0.129 (FM-DeepGUM) and 1.199 / 0.279 (OT-FM) | Table 1 | [repo](https://github.com/mertcankurucu/robust-flow-matching) | ✅ `robust_fm/toy/` + `scripts/run_2d.sh`. CC-BY-NC licence |
| [2601.21951](https://arxiv.org/abs/2601.21951) | Diffusion Path Samplers via Sequential Monte Carlo | Bayesian logistic regression, test log-lik: −83.73 vs. −87.79 (Ionosphere), −108.23 vs. −110.88 (Sonar) | Table 1 | [repo](https://github.com/akyildiz-group/dpsmc) | ✅ Hydra configs for ionosphere/sonar, data bundled. MIT. ⚠️ Baselines (AIS/SMC, SLIPS) don't appear to be included |
| [2606.15332](https://arxiv.org/abs/2606.15332) | Probabilistic Signature Inversion | log-GBM, depth 4: path MSE 0.261 (≈ closed-form oracle 0.260); log-signature version 0.197 | Table 7 | [repo](https://github.com/Junoh-Kang/ProbSigInv) | ✅ `configs/dataset/gbm_default.yaml`, full train/eval CLI. Licence unclear |
| [2605.06466](https://arxiv.org/abs/2605.06466) | Diversity Curves for Graph Representation Learning | 240 synthetic graphs: silhouette 0.42 vs. 0.28 (best kernel baseline) | Table 1 | [repo](https://github.com/aidos-lab/diversity_curves) | ✅ `simulations/sim_distributions.py`, baselines included. Pushed 2026-11-23. No licence |
| [2608.21729](https://arxiv.org/abs/2608.21729) | Guidance for Prior Change via Density Ratio Estimation | Gaussian Linear 6D, OOD prior: C2ST 0.58 vs. 0.69 / 0.67 | Table 2 (App. H) | [repo](https://github.com/a-chenchen/dre-based-prior-guidance) | ✅ `experiments/posterior/run_guidance.py` + sbibm tasks (JAX). No licence. C2ST is noisy, so check the seeds |
| [2610.37906](https://arxiv.org/abs/2610.37906) | Frequency-Selective Spiking Reservoirs | sMNIST 93.64 ± 0.25% vs. 67.00 ± 1.04% (LIF); SHD 83.48 vs. 72.95% | Table 1 | [repo](https://github.com/AuroraMicheli/HRF-Res) | ✅✅ `configs/table1/*` + "Reproducing the paper" README section; SHD is a manual download. MIT |
| [2610.17221](https://arxiv.org/abs/2610.17221) | Compute-optimal Data Scaling via Multi-fidelity Training | 1D Poisson U-Net: rel. L2 0.295 vs. 0.770 at B̃=100 | Table 14 (App. J.1) | [repo](https://github.com/psetinek/multi-fidelity-neural-surrogates) | ✅ `grid/` Poisson + multigrid + Hydra sweeps (SLURM launchers; adapt to run locally). MIT |
| [2611.04760](https://arxiv.org/abs/2611.04760) | Koopman Generative Operators | ETTh2 CRPS beats K2VAE at all 4 horizons (avg 0.160 vs. 0.221) | Table 5 | [repo](https://github.com/azencot-group/KGO) | ✅ `configs/ltsf/etth2/KGO.yaml` in ProbTS. MIT, 61★. ⚠️ Rerunning the K2VAE baseline is separate work |
| [2605.19889](https://arxiv.org/abs/2605.19889) | GLUT: 3D Gaussian Lookup Table | Hald set: 45.47 dB vs. 38.84 dB PSNR (NILUT) with 716 params | Table 1 | [repo](https://github.com/CVC-Color/glut) | ✅ `train_glut.py`, `data/prepare_hald_dataset.sh`, NILUT included. Apache-2.0. The CUDA kernel is optional (set `sm_86` for a 3080) |

## Tier 1b: code found by GitHub search (official unless noted)

| arXiv | Paper | Claim | Code | Repo check |
|---|---|---|---|---|
| [2610.24509](https://arxiv.org/abs/2610.24509) | Denoising Implicit Variational Inference | 100-d conditioned diffusion: ELBO-type log-ML 75.162 vs. 74.687 (AISIVI), 74.808 (KSIVI), SGLD reference 75.316 | [repo](https://github.com/VincentWangzt/DIVI) | ✅ Official, uses `uv`, OmegaConf configs. No licence. ⚠️ Gaps are small (~0.4 nats), so check the seed variance |
| [2605.22507](https://arxiv.org/abs/2605.22507) | Generative Modeling by Value-Driven Transport | 2D benchmarks: 10-step W2 matches 100-step (0.626 vs. 0.652); path energy ≈ OT oracle (29.99 vs. 30.02) | [repo](https://github.com/adrianlmueller/dynamicot) | ✅ Official (author), configs. MIT. Claim is "matches within one std", which is softer |
| [2510.26401](https://arxiv.org/abs/2510.26401) | Outlier-Robust Multi-Output GPs | UCI Energy, 10% outliers: RMSE 0.17 vs. 2.27 (standard MOGP) | [repo](https://github.com/joshuarooijakkers/rmogp) | ✅ Official. MIT. CPU-scale GP; huge gap |
| [2604.22355](https://arxiv.org/abs/2604.22355) | SOC-ICNN | d=50, 10 convex targets: mean rel. L2 0.099 vs. 0.127 (Quad-ICNN), 0.763 (Softplus-ICNN) | [repo](https://github.com/Kanyooo/SOC-ICNN) | ✅ `exp1-3.py` map to the paper's experiments. No licence; authorship not confirmed in README |
| [2611.10186](https://arxiv.org/abs/2611.10186) | Projected Neural Additive Models | Knot classification: 95.0 ± 0.2% vs. 92.4 ± 0.2% (NAM, same params) | [repo](https://github.com/nhonphan7/pnam) | ✅ Official README. MIT. Small MLPs |
| [2410.13735](https://arxiv.org/abs/2410.13735) | Generative Conformal Prediction (ORCA) | Blog/Fb1/Fb2 set size 3.61/3.70/5.68 vs. 8.27/7.79/9.35 (PCP) | [3rd-party](https://github.com/Baiqing-Nancy-Ge/orca-conformal-prediction) | ⚠️ Not by the authors ("ongoing research demo"). CPU-scale; would need checking |

## Tier 2: feasible but heavier or messier

| arXiv | Paper | Claim | Code | Why tier 2 / repo check |
|---|---|---|---|---|
| [2602.04998](https://arxiv.org/abs/2602.04998) | Learning Rate Matters: Vanilla LoRA May Suffice | Qwen3-0.6B math: tuned LoRA 49.60 vs. PiSSA/DoRA/... 49.17–49.45; PiSSA at LoRA's lr only 43.84 | [repo](https://github.com/yuang-lee/lr-matters-lora) | Each run is a few hours on a 3080 and the full claim needs many runs. Reproduce a subset (LoRA vs. PiSSA at 2e-4 / 2e-5). ✅ `run-lora/scripts/qwen/math.sh`, init code for PiSSA/MiLoRA etc. Uses DeepSpeed configs. No licence |
| [2510.01137](https://arxiv.org/abs/2510.01137) | Re-examining LoRA for Private LLM Fine-tuning | RoBERTa-base DP-LoRA on QNLI: 50.3 → 78.2 (step 200), 80.7 → 84.4 (step 400) | [repo](https://github.com/alidadsetan/re-exam-private-low-rank) | ✅✅ `scripts/table1_glue.sh` + `glue/denoise.py`, one script per table/figure. No licence. Fits fine; DP-SGD is slower per step |
| [2610.02344](https://arxiv.org/abs/2610.02344) | Drive vs. Decay: Training Dynamics of JEPAs | I-JEPA linear probe: CIFAR-10 64.55 → 68.61, CIFAR-100 36.83 → 40.85, STL-10 71.25 → 75.31 | [repo](https://github.com/jose-melo/drive-vs-decay) | ✅✅ `reproduce.sh`, per-dataset configs, **per-seed result JSONs committed** (easy comparison). No licence. 100 ep × 3–5 seeds × 2 variants ≈ 1–2 GPU-days |
| [2611.02174](https://arxiv.org/abs/2611.02174) | Invariant Bases for Stable State Space Dynamics | N-body momentum drift ~1e-6 (KC) vs. ≥1.25 for all baselines | [repo](https://github.com/Jiaqian-Janelle/NeurIPS26-Kronecker-Cayley-Stable-State-Space-Dynamics) | ✅ `training/nbody_train.py <system> <arm> <decoder> <seed>`; README says **~2–7 min/run on 1 GPU**, data download script. MIT. Could be Tier 1. Gap this large should give a clear-cut verdict (falsification candidate) |
| [2605.04230](https://arxiv.org/abs/2605.04230) | Layerwise LQR (LLQR) | ResNet-18 CIFAR-100 200 ep, SGDM: 78.97 → 79.96 with LLQR | [repo](https://github.com/SimonDufLab/LLQR) | ✅ Official, `REPRODUCTION.md`, JAX. No licence. ~1-point gain needs several 200-epoch seeds ⇒ ~1–2 GPU-days |
| [2610.03939](https://arxiv.org/abs/2610.03939) | TreeWalker | 8–15× speedup on Intel at G=128 | [repo](https://github.com/Shopify/treewalker) | ✅ Rust, `experiments/` with retime scripts. MIT. CPU-only, but speedups depend on hardware; can't check the Arm numbers |
| [2512.12602](https://arxiv.org/abs/2512.12602) | Exact Flow Linear Attention | sMNIST robustness: ~58% vs. ~23% at intensity scale 3 | [repo](https://github.com/declare-lab/EFLA) | ✅ Single `mnist.py` (needs flash-linear-attention). CC-BY-4.0. Very cheap, but the claim is read off a figure ("about") |
| [2602.04042](https://arxiv.org/abs/2602.04042) | Partition Tree | Digits/Letter log-loss 0.45 / 0.62 vs. 1.48 / 1.42 (CART) | [repo](https://github.com/felipeangelimvieira/partition_tree) | ⬇️ Demoted from Tier 1: the repo is the Rust/Python **library only**, with no script for Table 1a, so the 5-fold CV and Optuna benchmark would have to be written. No licence |

## Needs reimplementation (cheap and crisp, but no code found)

Only worth picking if the method is simple enough for the agent to implement from the paper.
Check OpenReview supplementary material first.

- [2602.07603](https://arxiv.org/abs/2602.07603) Closed-form INR (ELM-INR): Kodak **~79 dB PSNR** vs. ~31 dB (SIREN).
  Simple closed-form least squares, and an unusually high number, so a good **falsification** candidate.
- [2511.22688](https://arxiv.org/abs/2511.22688) Flow-map test-time scaling: 2D ring/zigzag, MMD 0.043 vs. ≥0.46.
  Project site only.
- [2605.09498](https://arxiv.org/abs/2605.09498) Spectral Transformer NPs: periodic-GP 1D log-lik 1.12 vs. 0.44.
- [2602.12021](https://arxiv.org/abs/2602.12021) Block-diagonal LRU: S5 permutation acc 0.923 vs. ≤0.30.
- [2605.01874](https://arxiv.org/abs/2605.01874) Symmetry-aware cutstats: synthetic SO(d), 74.3% vs. 60.5% clean.
- [2605.05873](https://arxiv.org/abs/2605.05873) CITE anytime-valid self-consistency: simulation, certify rate
  0.932 vs. 0.002. Pure statistics.
- [2605.11841](https://arxiv.org/abs/2605.11841) SCATE tree-ensemble compression: UCI R² 0.561 vs. 0.504.
- [2502.03503](https://arxiv.org/abs/2502.03503) Transformers and distribution-independent ICL: small GPT.

## Excluded despite having code (examples)

- Too much compute: needs 4–8B LLMs (CoT OOD 2611.06438, CopyGen 2610.28393, TabDLM 2602.22586,
  power self-distillation 2605.04542); nanochat at 3e18 FLOPs (2609.15126); 400M–1.6B
  pre-pre-training (2603.10055).
- Heavy data/sim: nuScenes / Argoverse 2 (2503.07338, 2610.10759), RoboTwin VLA (2607.01804),
  JUMP-CP (2611.10497).
- Restricted data: CourtoisNeuroMod (RABBiT, 2607.05171).

## Earlier draft pick (superseded by the registration shortlist)

- [ ] 2611.06438 Chain-of-thought OOD generalization: LLM reasoning, huge gap
- [ ] 2603.11749 Truth as a compression artifact: tiny LMs from scratch, runs on the 3080
- [ ] 2509.22818 LLM gambling: prompting/behaviour, reduced-scale reproduction
- [ ] 2611.04760 Koopman forecasting: matches your forecasting background
- [ ] 2602.04998 LoRA learning rate: practical fine-tuning, subset of runs

Swap-ins:
- 2505.23458 CFGRL: if you want one RL paper.
- 2606.14222 ORCA: a forecasting alternative.
- 2510.02425 Sensory prompts: a link to the voice idea, but riskier.

Safe fallbacks from the cost-based ranking (cheap, well-documented):

- **2510.01137 DP-LoRA** (also an interest match: NLP fine-tuning). Fine-tune a language model with
  differential privacy (noise added to every update so it can't memorise examples). The useful
  part of a LoRA update is low-rank and the noise isn't, so filter the noise out. Mid-training
  accuracy 50% → 78%.
- **2611.13324 Robust Flow Matching.** Generative models (the family behind modern image
  generators) trained when 20% of the data is junk. Down-weight the examples the model keeps
  being "surprised" by. Shown on a toy 2D spiral.
- **2610.37906 Spiking reservoirs.** Brain-inspired spiking networks; only a simple readout is
  trained. Neurons that "resonate" at certain frequencies: pixel-by-pixel MNIST 67% → 94%,
  spoken digits (SHD) 73% → 83%.
- **2611.02174 Kronecker-Cayley.** A neural physics simulator built so momentum *can't* leak over
  long rollouts: drift ~0.000002 vs. ≥1 for the alternatives. Minutes per run.

Interest sweep of the cost-based tiers below (2026-11-24): the only other good match is
2502.03503 (small GPTs and in-context learning, no code). Partial matches: 2512.12602 EFLA (an
attention variant), 2605.05873 CITE (trusting LLM majority votes, simulation only), 2602.12021
BD-LRU (sequence models), and 2610.02344 / 2605.04230 (CIFAR, but vision/optimiser topics). The
rest are off-topic (generative modelling, Bayesian sampling, graphs, physics/PDEs, colour).

## Next steps

- [x] Register; leave slot 5 open.
- [x] For each selected paper: use the organizer claim scope above to plan the next claim-scale experiment (see `PREP_PLAN.md`).
- [ ] Optional: pilot Gambling and Sensory before deciding whether to fill slot 5.
- [ ] Check OpenReview supplementary material for the "needs reimplementation" papers, if any are of
      interest.
