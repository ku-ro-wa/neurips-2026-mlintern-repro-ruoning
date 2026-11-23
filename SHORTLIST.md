# Paper shortlist: NeurIPS 2026 ML Intern reproduction hackathon

Goal: pick up to 5 claims from the
[claim list](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers) (the "standard"
difficulty subset, 505 claims) that are realistic to reproduce.

## Selection criteria

1. **Compute**: fits a local RTX 3080 (10 GB VRAM) or a short, hobbyist-budget cloud session.
2. **Code**: public code repo exists.
3. **Data**: public or synthetic; no credentialed, private or human-study data.
4. **Crisp claim**: specific numbers from a table beat "about X" values read off a figure.

## How this list was made

- `triage.py` scores every claim with keyword heuristics and looks for code links (Papers with Code
  API, plus GitHub links in the arXiv abstract and comments). Full output: `triage.csv`.
- Code links were found for 160 of 505 claims. The rest are *unknown*, not *no code*.
- The 81 claims with a code link and no heavy-compute or bad-data flags were then read by hand.
- **Not yet checked:** whether each repo actually contains runnable code for the claimed
  table, and the paper details (training budget, seeds, hardware).

## Tier 1: cheap, public data, crisp claim, code linked

| arXiv | Paper | Claim (paper's numbers) | Source | Code | Notes |
|---|---|---|---|---|---|
| [2611.13324](https://arxiv.org/abs/2611.13324) | Robust Flow Matching under Target Corruption and Label Noise | 2D spirals, 20% corruption: FM-TRS W2 0.434 / MMD 0.048 vs. 0.727 / 0.129 (FM-DeepGUM) and 1.199 / 0.279 (OT-FM) | Table 1 | [repo](https://github.com/mertcankurucu/robust-flow-matching) | Toy 2D; minutes on CPU/GPU |
| [2601.21951](https://arxiv.org/abs/2601.21951) | Diffusion Path Samplers via Sequential Monte Carlo | Bayesian logistic regression, test log-lik: −83.73 vs. −87.79 (Ionosphere), −108.23 vs. −110.88 (Sonar) | Table 1 | [repo](https://github.com/akyildiz-group/dpsmc) | UCI data; CPU-scale |
| [2606.15332](https://arxiv.org/abs/2606.15332) | Probabilistic Signature Inversion | log-GBM, depth 4: path MSE 0.261 (≈ closed-form oracle 0.260); log-signature version 0.197 | Table 7 | [repo](https://github.com/Junoh-Kang/ProbSigInv) | Synthetic with analytic oracle, a built-in sanity check |
| [2605.06466](https://arxiv.org/abs/2605.06466) | Diversity Curves for Graph Representation Learning | 240 synthetic graphs: silhouette 0.42 vs. 0.28 (best kernel baseline) | Table 1 | [repo](https://github.com/aidos-lab/diversity_curves) | CPU; many baselines to rerun |
| [2602.04042](https://arxiv.org/abs/2602.04042) | Partition Tree | Test log-loss 0.45 vs. 1.48 (Digits), 0.62 vs. 1.42 (Letter) against CART | Table 1a | [repo](https://github.com/felipeangelimvieira/partition_tree) | sklearn-scale; Optuna tuning adds runtime |
| [2608.21729](https://arxiv.org/abs/2608.21729) | Guidance for Prior Change via Density Ratio Estimation | Gaussian Linear 6D, OOD prior: C2ST 0.58 vs. 0.69 / 0.67 | Table 2 (App. H) | [repo](https://github.com/a-chenchen/dre-based-prior-guidance) | Small simulation-based inference (SBI) problem; C2ST is noisy, so check the seeds |
| [2610.37906](https://arxiv.org/abs/2610.37906) | Frequency-Selective Spiking Reservoirs | sMNIST 93.64 ± 0.25% vs. 67.00 ± 1.04% (LIF); SHD 83.48 vs. 72.95% | Table 1 | [repo](https://github.com/AuroraMicheli/HRF-Res) | Reservoir + logistic regression; no backprop |
| [2610.17221](https://arxiv.org/abs/2610.17221) | Compute-optimal Data Scaling via Multi-fidelity Training | 1D Poisson U-Net: rel. L2 0.295 vs. 0.770 at B̃=100 | Table 14 (App. J.1) | [repo](https://github.com/psetinek/multi-fidelity-neural-surrogates) | Small PDE surrogates |
| [2611.04760](https://arxiv.org/abs/2611.04760) | Koopman Generative Operators | ETTh2 CRPS beats K2VAE at all 4 horizons (avg 0.160 vs. 0.221) | Table 5 | [repo](https://github.com/azencot-group/KGO) | Standard time-series benchmark data |
| [2605.19889](https://arxiv.org/abs/2605.19889) | GLUT: 3D Gaussian Lookup Table | Hald set: 45.47 dB vs. 38.84 dB PSNR (NILUT) with 716 params | Table 1 | [repo](https://github.com/CVC-Color/glut) | Tiny models; check that the 75-LUT set is downloadable |

## Tier 2: feasible but heavier or messier

| arXiv | Paper | Claim | Code | Why tier 2 |
|---|---|---|---|---|
| [2602.04998](https://arxiv.org/abs/2602.04998) | Learning Rate Matters: Vanilla LoRA May Suffice | Qwen3-0.6B math: tuned LoRA 49.60 vs. PiSSA/DoRA/... 49.17–49.45; PiSSA at LoRA's lr only 43.84 | [repo](https://github.com/yuang-lee/lr-matters-lora) | Each run is a few hours on a 3080 and the full claim needs many runs. Reproduce a subset, e.g. LoRA vs. PiSSA at 2e-4 and 2e-5 |
| [2510.01137](https://arxiv.org/abs/2510.01137) | Re-examining LoRA for Private LLM Fine-tuning | RoBERTa-base DP-LoRA on QNLI: 50.3 → 78.2 (step 200), 80.7 → 84.4 (step 400) | [repo](https://github.com/alidadsetan/re-exam-private-low-rank) | Fits fine; DP-SGD is slower per step |
| [2610.02344](https://arxiv.org/abs/2610.02344) | Drive vs. Decay: Training Dynamics of JEPAs | I-JEPA linear probe: CIFAR-10 64.55 → 68.61, CIFAR-100 36.83 → 40.85, STL-10 71.25 → 75.31 | [repo](https://github.com/jose-melo/drive-vs-decay) | 100 epochs × 3–5 seeds × 2 variants ≈ 1–2 GPU-days |
| [2611.02174](https://arxiv.org/abs/2611.02174) | Invariant Bases for Stable State Space Dynamics | N-body momentum drift ~1e-6 (KC) vs. ≥1.25 for all baselines | [repo](https://github.com/Jiaqian-Janelle/NeurIPS26-Kronecker-Cayley-Stable-State-Space-Dynamics) | Gap this large should give a clear-cut verdict (falsification candidate) |
| [2610.03939](https://arxiv.org/abs/2610.03939) | TreeWalker | 8–15× speedup on Intel at G=128 | [repo](https://github.com/Shopify/treewalker) | CPU-only, but speedups depend on hardware; can't check the Arm numbers |
| [2512.12602](https://arxiv.org/abs/2512.12602) | Exact Flow Linear Attention | sMNIST robustness: ~58% vs. ~23% at intensity scale 3 | [repo](https://github.com/declare-lab/EFLA) | Very cheap, but the claim is read off a figure ("about") |

## Excluded despite having code (examples)

- Too much compute: needs 4–8B LLMs (CoT OOD 2611.06438, CopyGen 2610.28393, TabDLM 2602.22586,
  power self-distillation 2605.04542); nanochat at 3e18 FLOPs (2609.15126); 400M–1.6B
  pre-pre-training (2603.10055).
- Heavy data/sim: nuScenes / Argoverse 2 (2503.07338, 2610.10759), RoboTwin VLA (2607.01804),
  JUMP-CP (2611.10497).
- Restricted data: CourtoisNeuroMod (RABBiT, 2607.05171).

## Draft pick (5)

- [ ] 2611.13324 Robust Flow Matching: safest
- [ ] 2601.21951 DPSMC: safe, CPU
- [ ] 2610.37906 Spiking reservoirs: cheap, big gap
- [ ] 2602.04998 LoRA learning rate: LLM fine-tuning, subset of runs
- [ ] 2510.01137 DP-LoRA denoiser: specific numbers, fits on the 3080

Alternate: 2611.02174 (Kronecker-Cayley), if aiming for a falsification entry.

## Next steps

- [ ] Check shortlisted repos: non-empty, README/run instructions, scripts for the claimed
      table, recent commits, licence.
- [ ] Scan the 345 claims with no detected code link for more Tier 1 options (search GitHub,
      OpenReview supplementary material).
- [ ] Read the claimed table/section of each final pick and estimate GPU-hours.
