# Lor candidates: cheap-check triage (2026-12-08)

Companion to `LOR_CANDIDATES.md`. C1 is skipped (another session is installing its env).
$0 spent; nothing launched on Lor. Repos are at the commits listed; logs are in `prep/logs/`.

## Ranking (cheapest / most decisive first)

| Rank | ID | Verdict of the cheap check | Needs Lor? |
|---|---|---|---|
| 1 | **B2** | Local 1.5B probe matches the paper's RSP numbers on MATH-500 and GSM8K (below). 7B is the only paid part. | Only for 7B (~1–2 h H100) |
| 2 | **A3** | Runs fully on the 3080 (4-bit for ≥7B, per the paper). 3 of 8 models done, all match. | **No**: $0 locally |
| 3 | C3 | Turnkey, but the teacher is HF `generate` with batch 1 + MCMC; teacher data not released. Cost estimate was too optimistic. | Yes, probably >$100 |
| 4 | A1 | Full 8B SFT, 20–30 epochs, no dependency file; only the Qwen self-explainer checkpoint is released. | Yes, probably >$100 |
| 5 | B1 | ~32K steps per run × (3 FuRA seeds + baselines); `Meta-Llama-3-8B` access not granted. | Yes, >$100 |

## B2 `2605.11936` Random Soft Prompts (no official code)

- Reimplemented in `prep/b2_rsp/rsp_probe.py` (uv script, vLLM 0.34.0 `prompt_embeds`) from the
  appendix: ChatML system prompt, RSP inserted right before the user turn's `<|im_end|>`,
  h ~ N(μ_E, σ_E²) from the input-embedding matrix, fresh draw per problem, greedy, 3,072 tokens,
  the paper's 5-step answer-extraction chain + string / isclose / symbolic (math_verify) check.
- Local fixes: `VLLM_USE_FLASHINFER_SAMPLER=0` (FlashInfer JIT doesn't compile against WSL's nvcc).
  Grader bug found in the smoke test (`\text{}` contents dropped) and fixed before the real run.
- **Claim numbers correction:** the paper's main Table 2 reports 5-seed means; `LOR_CANDIDATES.md`
  quotes the single-seed appendix values. Main table, base + ChatML, suffix (L=20 per Table
  `token_count`): 7B MATH-500 52.20 → 69.40 ± 1.03, GSM8K 58.30 → 75.88 ± 0.36;
  1.5B MATH-500 34.40 → 48.80 ± 2.09, GSM8K 37.45 → 50.24 ± 2.09.
- **1.5B MATH-500 probe (3080, $0):** baseline 33.80% (paper 34.40); RSP draws 48.20 / 46.60 / 47.80,
  mean 47.5 (paper 48.80 ± 2.09). About 8 min per condition.
- **1.5B GSM8K probe:** baseline 40.56% (paper 37.45); RSP draws 50.72 / 49.43, mean 50.1 (paper
  50.24 ± 2.09). Baseline 42 min (2.1M tokens), RSP ~10 min each.
- Falsifier ("gain disappears when averaged over draws") not met: +13.7 pp (MATH-500), +9.5 pp (GSM8K;
  paper +12.8). The smaller GSM8K gain comes from our higher baseline: RSP matches the paper.
- Baseline gap: 67/1319 baseline answers are correct only via the last-number fallback (without it:
  35.5%), so the paper's 37.45 sits between the two; the exact cause is unknown (grader details or vLLM numerics).
- Observation: the baseline hits the 3,072-token cap on 620/1319 GSM8K and 209/500 MATH-500 problems;
  RSP cuts that to ~100–120 and ~70. Much of the gain shows up as the base model no longer rambling
  under the mismatched ChatML template.
- Logs: `prep/logs/b2_probe_{math500,gsm8k}.log`; per-problem outputs in `runs/b2_probe/`.
- Lor part: the 7B rows. 7B bf16 does not fit next to the KV cache on the 3080; 1×H100 with vLLM
  ≈ 1–2 h for 2 benchmarks × (baseline + 5 draws).

## A3 `2610.17117` Gluing Local Contexts (repo `cwru-aism/gluing-lc` @ 3b5f5b6)

- `experiments/retrieval.py leace --model M`; the paper says ≥7B models are 4-bit (repo default).
- Hard held-out top-1, Full vs H⁰-20D (paper in brackets):
  GPT-2 `--quantize none` 41.3 vs 86.0 (43.1 vs 85.3); GPT-2 4-bit 40.4 vs 89.8;
  Phi-2 4-bit 70.4 vs 85.6 (69.1 vs 87.1), fp16 71.8 vs 83.7; Mistral-7B 4-bit 79.0 vs 88.9 (77.7 vs 87.1).
  GPT-2 fp16 matches the paper best, so the paper's GPT-2 row was probably run unquantised.
- Cost: GPT-2 1.5 min, Phi-2 2–10 min, Mistral 22 min incl. 14 GB download. Remaining: Qwen2.5-7B,
  OLMo-2-7B, Gemma-2-9B (approved), Llama-2-7B + Meta-Llama-3-8B (**403: licence needed**).
- So A3 is a $0 local paper, not a Lor one.

## C3 `2605.04542` Power Self-Distillation (repo `tom4649/power-self-distillation` @ ea107e3)

- Data in repo: `data/math_train.json` (500 problems) and `MATH500.json`. Teacher outputs
  (`distill_data/...`) and student adapters are **not released**, so the teacher must be regenerated.
- Teacher = `offline_power_collect.py --teacher_sampler mcmc`: 16 blocks of 192 tokens, each followed
  by 10 MH steps that regenerate from a random position to the end, all with HF `model.generate`
  at batch 1. Rough count: a ~600-token answer → ~10K generated tokens per problem; at ~30–40 tok/s
  (7B HF, batch 1) ≈ 4–5 min/problem ≈ 35–40 h for 500 problems. The "3–6 h" figure in
  `LOR_CANDIDATES.md` is too low unless the teacher is reimplemented on vLLM (a disclosed change).
- Student: LoRA r=16, 3 epochs, bs 1 × grad-accum 8, max_len 1024: cheap (~190 steps).
- Eval: `eval_model_math_to_csv.py`, HF generate batch 1, 100-problem shards, 4 seeds × 2 temperatures.
- `requirements.txt` is unpinned (`>=` only), Python 3.12.
- Cheapest next check: time the teacher on a few problems with Qwen2.5-Math-1.5B locally (after B2 finishes).

## A1 `2511.08579` Explain Their Own Computations (repo `TransluceAI/introspective-interp` @ 594d533)

- Data released: `Transluce/input_ablation_qwen3_8b_mmlu_hint` 12,642 train / 1,400 test (claim says 1,395).
- Configs `config/input_ablation/{qwen_qwen,instruct_qwen}_hint.yaml`: **full** SFT (`peft_lora: false`),
  bs 8, lr 1e-5, 20 epochs (Qwen) / 30 (Llama) ≈ 31.6K / 47K steps, eval every 2,000 steps,
  `device_map="auto"`, bf16 HF Trainer with AdamW → ~64 GB of weights + grads + optimizer before activations.
- README says "packages in pyproject.toml", but the repo has **no pyproject / requirements / lock**
  (imports include nnsight, peft, wandb, pydantic). README config paths (`config/hint/`) are wrong.
- Released checkpoint: only `Transluce/input_ablation_qwen3_8b_qwen3_8b_hint` (Qwen explains Qwen).
  The Llama-3.1-8B-explains-Qwen arm must be trained. Cheapest partial: eval the released Qwen checkpoint only.

## B1 `2605.22869` FuRA (repo `yequanzhao/FuRA` @ 9c68151)

- `commonsense/reproduce.sh fura|full|lora|svd`; README: fits 1×H100 at bs 8 × grad-accum 2,
  seq 2048, gradient checkpointing. 170K × 3 epochs / 16 ≈ 32K optimizer steps per run.
- LoRA script defaults to the 5 LIFT projections; `target_modules` is overridable (useful for the
  7-vs-5 falsification angle). No PiSSA/DoRA scripts in `commonsense/`.
- Data URL (LLM-Adapters `commonsense_170k.json`, 96.5 MB) is live.
- `meta-llama/Meta-Llama-3-8B` returns 403 for the user's token: request access first.
