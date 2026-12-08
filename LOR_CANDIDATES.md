# Replacement Paper Candidates (Lor GPU Credits)

Context for sibling agents: we have 5 finished local/HF reproductions (all verified; see `SESSION_2026-12-07.md`) and ~$99.90 in Lor GPU credits (H100 80 GB / B300 288 GB, preemptible at half price). Deadline is **Dec 13, 2026**. The user is replacing **Gambling (`2509.22818`)** first and is open to swapping a second paper (likely **DP-LoRA** or **KGO**).

Full organizer rows (`claim`, `metric`, `falsification_criterion`, `method`) for all six papers are in `triage.csv`. Conventions: clone into `repos/<name>` (gitignored), one `uv` venv per repo (except StraTA's micromamba envs in `~/runs-work/strata-envs/`), never edit upstream code except documented minimal fixes. **Do not launch paid Lor GPU runs without the user's explicit go-ahead** — focus on free local checks and exact cost/feasibility probes first.

---

## Summary Table

| ID | arXiv | Paper | Code | Cheap check to run first (local / $0) | Est. full claim on 1×H100 |
|---|---|---|---|---|---|
| **A1** | `2511.08579` | Training LMs to Explain Their Own Computations | [TransluceAI/introspective-interp](https://github.com/TransluceAI/introspective-interp) | Clone & inspect exact MMLU input-ablation SFT/LoRA config, VRAM, and step count (defaults target 2×H100; check 1×H100 / 1×B300 settings). | ~2–6h |
| **A3** | `2610.17117` | Gluing Local Contexts (Sheaf Decomposition) | [cwru-aism/gluing-lc](https://github.com/cwru-aism/gluing-lc) | Clone & run GPT-2 / Phi-2 locally on the 3080 (zero training!) to verify the pipeline and list all 8 models' exact HF IDs & gating. | <1h (all 8 models) |
| **B1** | `2605.22869` | FuRA: Full-Rank PEFT with Spectral Preconditioning | [yequanzhao/FuRA](https://github.com/yequanzhao/FuRA) | Clone & inspect LLaMA-3-8B Commonsense-170K scripts, dataset download, Llama-3 HF license access, and exact baseline configs (7 vs 5 projections). | ~10–20h |
| **B2** | `2605.11936` | Random Embedding Injection in LLM Reasoning | None (~30 lines PyTorch) | Implement suffix RSP (`L=20`) and run **Qwen2.5-Math-1.5B** on MATH-500 + GSM8K locally on 3080 across 3–5 random draws (~1h, $0). | ~1–2h (7B multi-draw) |
| **C1** | `2605.06642` | StraTA: Agentic RL with Strategic Trajectory Abstraction | [xxyQwQ/StraTA](https://github.com/xxyQwQ/StraTA) *(cloned at `repos/StraTA`)* | *In progress:* dry-run Python 3.8 WebShop + Lucene server install locally via micromamba. | ~8–25h (1 train + 3 evals per arm) |
| **C3** | `2605.04542` | Power Self-Distillation | [tom4649/power-self-distillation](https://github.com/tom4649/power-self-distillation) | Clone & inspect `offline_power_collect.py`, `train_distill_sft.py`, YAML configs, MATH500 data format, and verify deps. Shares `Qwen2.5-Math-7B` + MATH500 with B2. | ~3–6h |

---

## Per-Paper Details

### A1. `2511.08579` — Training Language Models to Explain Their Own Computations
- **Claim (Table 2):** MMLU hint-ablation with Qwen3-8B target (12,642 train / 1,395 test). Qwen3-8B self-explainer reaches **83.4 ± 1.0% EM** (87.0 Has-Changed F1, 90.6 Content Match) vs **58.1 ± 1.3% EM** (70.5 F1, 71.6 CM) for Llama-3.1-8B trained on the same data.
- **Falsifier:** Qwen3-8B EM not clearly higher than Llama-3.1-8B (gap < ~10 pts or within a few SEs).
- **Notes:** User already has Llama-3.1-8B HF license approved. Check whether the repo releases the 12,642/1,395 MMLU hint-ablation dataset or generates it from scratch, and whether training is LoRA or full SFT.

### A3. `2610.17117` — Gluing Local Contexts into Global Meaning
- **Claim (Table 2):** ROME CounterFact hard same-relation retrieval (350 train / 150 test facts). 20-dim sheaf $H^0$ subspace beats full hidden state (`LEACE-full` = raw) on all 8 models (mean **+17.1 pp**: GPT-2 85.3% vs 43.1%, Gemma-2-9B 77.9% vs 54.4%, Phi-2 87.1% vs 69.1%) and beats PCA-20 / LEACE-20D / Rand-20 by ≥20 pp on every model.
- **Falsifier:** GPT-2 gap < ~15 pp, 8-model mean gap near 0, or fails to beat PCA-20 / Rand-20 by a wide margin.
- **Notes:** Zero training (forward pass at layer `floor(0.67 L)` + PCA-128 + bottom-20 eigenvectors of within-pair difference covariance). Gemma-2-9B is already approved. Check which 8 models are in Table 2 and whether any require extra HF gating.

### B1. `2605.22869` — FuRA: Full-Rank PEFT with Spectral Preconditioning
- **Claim (Table 3):** LLaMA-3-8B on Commonsense-170K (3 epochs, 8 tasks). FuRA (1.46% params, all 7 linear projections) averages **88.01 ± 0.09%** (3 seeds) vs Full FT **86.64%**, PiSSA r=128 **85.90%**, DoRA r=64 **85.04%**, LoRA r=64 **83.46%** (single runs).
- **Falsifier:** FuRA does not beat a properly LR-tuned PiSSA or DoRA run by ≥ ~1 pt, or does not beat Full FT.
- **Falsification angle:** FuRA adapts all **7** projections (`q,k,v,o,gate,up,down`), whereas Full FT / LoRA / DoRA rows were copied from LIFT with adapters on only **5** projections (`q,k,v,up,down`). README says 1×80GB GPU works (`bs=8, gas=2`). Check exact training time per epoch and whether `meta-llama/Meta-Llama-3-8B` (not 3.1) is approved on the user's HF account.

### B2. `2605.11936` — From Noise to Diversity: Random Embedding Injection in LLM Reasoning
- **Claim (Table 2):** Base `Qwen2.5-Math-7B` and `1.5B` prompted with ChatML (`"Please reason step by step, and put your final answer within \boxed{}."`), greedy decoding (`max_new_tokens=3072`). Appending $L=20$ i.i.d. Gaussian vectors $\mathcal{N}(\mu_E \mathbf{1}, \sigma_E^2 I)$ (matched to entrywise mean/std of the pretrained embedding matrix) right before `<|im_end|>` raises:
  - 7B: MATH-500 **52.20% → 70.40%**, GSM8K **58.30% → 75.97%**
  - 1.5B: MATH-500 **34.40% → 51.00%**, GSM8K **37.45% → 50.64%**
- **Falsifier:** Suffix RSP (`L=20`) gains < ~5 pp on MATH-500 or GSM8K for 7B or 1.5B, **or the gain disappears when averaged over several independent RSP draws**.
- **Notes:** No official repo — verify the exact ChatML prompt formatting and embedding insertion point from the arXiv paper (`2605.11936`) before running the local 1.5B probe on the 3080!

### C1. `2605.06642` — StraTA (audited in `repos/StraTA/`)
- **Claim (Table 1):** WebShop with `Qwen2.5-1.5B-Instruct` (150 steps, batch 16, 32 rollouts/task): StraTA **82.5 ± 0.6%** (score 91.1) vs compute-matched GRPO **62.2 ± 1.2%** (score 80.0) vs PPO **52.8 ± 0.2%**.
- **Key audit findings:** WebShop 1k data is bundled (`agentgym/agentenv-webshop/webshop/data/`); requires 2 envs (`webshop` Py3.8 + Java 11 + `faiss-cpu=1.7` + `pyserini==0.17.0`, and `strata` Py3.10 + `verl==0.6.1` + `vllm<=0.11.0` + `flash_attn==2.8.3`). Use **1×H100** (not B300) with `n_gpus_per_node=1`.
- **Discrepancies found:** GRPO script uses `rollout.n=8` (must override `n=32`), different env reward/prompt (`WebshopTextBaselineEnv`), and `evaluate-*.sh` runs 3 stochastic eval passes on **1** trained checkpoint rather than 3 training seeds. Also lower `n_parallel_tasks` from 16 (512 Lucene handles) to 4–8.

### C3. `2605.04542` — Power Self-Distillation
- **Claim (Table 1):** `Qwen2.5-Math-7B` on MATH500 (4 seeds). Teacher data: MH power sampling ($\alpha=4$, 10 MCMC steps, proposal temp 0.25) on 500 unlabeled MATH train problems; student: 3-epoch completion-only LoRA SFT (`r=16, alpha=32, lr=1e-5, bs=8, max_len=1024`). Standard sampling accuracy jumps **50.8 ± 1.6% → 64.3 ± 2.5%** (self-reward `-0.316 → -0.089`); temperature `0.25` reaches **72.2 ± 0.9%** (matching base MH power sampling **71.4 ± 0.6%**).
- **Falsifier:** Distilled standard-sampling accuracy gain < ~5 pp or within seed std of `0.508`.
- **Notes:** Turnkey 3-command README pipeline (`offline_power_collect.py` → `train_distill_sft.py` → `eval_model_math_to_csv.py`). Shares `Qwen/Qwen2.5-Math-7B` + `MATH500` with B2.
