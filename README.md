# NeurIPS 2026 ML Intern Reproduction Hackathon

Workspace, reproduction scripts, logs, and staged Hugging Face Spaces for five paper reproductions submitted to the [NeurIPS 2026 ML Intern Reproduction Hackathon](https://huggingface.co/Neurips-2026-MLIntern-Repro) (Nov 30 to Dec 13, 2026).

## Submitted reproductions

All five Spaces are public on Hugging Face, run on static HTML, and include pinned environments (`requirements.lock`), end-to-end reproduction scripts (`run.sh`), machine-readable results (`results.json`), and scrubbed logs.

| Paper | arXiv | Verdict | Headline result (ours vs. paper) | Award categories | Live Space |
|---|---|---|---|---|---|
| RaPO: Retention-Aware Policy Optimization | [2605.09640](https://arxiv.org/abs/2605.09640) | `falsified` (nuanced) | RaPO 85.14 ± 1.35% vs. sequential GRPO 82.32 ± 4.85% (paired +2.82 ± 3.52 pp, p=0.30; paper Table 1 claimed 85.92% vs. 74.67%, +11.25 pp); GRPO without KL still reached 84.42% (paper Table 8: 73.63%) | Best Falsification, Open Artifact | [neurips26-repro-rapo](https://huggingface.co/spaces/Ruo-ning/neurips26-repro-rapo) |
| Random Soft Prompts (RSP) | [2605.11936](https://arxiv.org/abs/2605.11936) | `verified` | Clean-room vLLM reimplementation across 4 cells (5 independent draws each): +10.78 to +17.92 pp gains on Qwen2.5-Math-1.5B/7B (MATH-500 and GSM8K), cutting 3,072-token truncations by 67% to 83% | Best Explainer, Open Artifact | [neurips26-repro-b2-rsp](https://huggingface.co/spaces/Ruo-ning/neurips26-repro-b2-rsp) |
| ADAS: Attention-Discounted Adaptive Sampler | [2606.10829](https://arxiv.org/abs/2606.10829) | `verified` | LLaDA-8B-Base at exact `k=8`, `bs=1`, matched NFE (64/64 and 32/32): HumanEval +10.37 pp, MBPP +19.00 pp, MATH-500 +15.40 pp, GSM8K +16.22 pp flex (+17.67 pp strict), plus 1-line upstream kwarg fix and left-padding batch audit | Open Artifact | [neurips26-repro-adas](https://huggingface.co/spaces/Ruo-ning/neurips26-repro-adas) |
| Truth as a Compression Artifact | [2603.11749](https://arxiv.org/abs/2603.11749) | `verified` | 20/20 scratch runs on RTX 3080: 86M random-error share 59.19 ± 0.84% (paper 59.0 ± 0.8%) vs. coherent false rule 49.16 ± 0.44% (paper 48.8 ± 0.4%; +10.03 pp, p=2.06e-5); 3.5M/12M/26M scale monotonically below 50% | Best Explainer | [neurips26-repro-truth-compression](https://huggingface.co/spaces/Ruo-ning/neurips26-repro-truth-compression) |
| CFGRL: Classifier-Free Guidance for Offline RL | [2505.23458](https://arxiv.org/abs/2505.23458) | `verified` | 40/40 runs (8 seeds x 5 cells, 750 eval episodes per seed) on RTX 3080: `pointmaze-giant` 32.2 ± 7.9% vs. 5.6 ± 1.7% / 1.6 ± 1.5% (paper 30 / 4 / 2%); `humanoidmaze-medium` 17.8 ± 1.3% vs. 7.0 ± 0.8% (paper 19 / 8%) | Open Artifact | [neurips26-repro-cfgrl](https://huggingface.co/spaces/Ruo-ning/neurips26-repro-cfgrl) |

## Public Hugging Face datasets

- **Agent traces (all 5 papers):** [`Ruo-ning/neurips26-repro-traces`](https://huggingface.co/datasets/Ruo-ning/neurips26-repro-traces) (21 scrubbed raw JSONL sessions across desktop and laptop, tagged `format:agent-traces`)
- **RaPO raw logs and bundles (all 7 runs):** [`Ruo-ning/rapo-repro-runs`](https://huggingface.co/datasets/Ruo-ning/rapo-repro-runs)
- **Random Soft Prompts rollouts (24 runs, 21,828 rollouts):** [`Ruo-ning/b2-rsp-repro-runs`](https://huggingface.co/datasets/Ruo-ning/b2-rsp-repro-runs)
- **ADAS per-sample JSONLs and NFE traces (8 arms):** [`Ruo-ning/adas-repro-runs`](https://huggingface.co/datasets/Ruo-ning/adas-repro-runs)

## Additional completed runs (not in final 5)

Before locking the five-paper submission lineup, three other claims were also reproduced and logged in this repository:

- **KGO (`2611.04760`):** 20/20 runs (`runs/kgo/`), horizon-average CRPS 0.1599 vs. paper 0.160, plus an HF A10G cross-machine check (`spaces/kgo/`).
- **LLM Gambling (`2509.22818`):** 3,200 games each for Llama-3.1-8B and Gemma-2-9B on HF Jobs L40S (`runs/gambling/`, `spaces/gambling/run_vllm.py`).
- **DP-LoRA (`2510.01137`):** 10/10 runs on RTX 3080 (`runs/dplora/`, `spaces/dplora/run.sh`).

## Repository layout

- `spaces/` contains the five submitted static Spaces (`rapo/`, `b2_rsp/`, `adas/`, `truth/`, `cfgrl/`) plus earlier scripts for `kgo/`, `gambling/`, and `dplora/`.
- `runs/` stores aggregated summaries, result tables, and per-run outputs from local and cloud runs.
- `prep/` holds candidate triage notes (`LOR_TRIAGE.md`), cloud launch scripts, timing probes, and run logs for `adas/`, `b2_rsp/`, and `rapo/`.
- `queue/` holds the resumable local RTX 3080 job runner used for the Truth Compression, CFGRL, KGO, and DP-LoRA suites.
- `tools/` contains `verify_space.py` (offline checklist verifier matching the submission form) and `scrub.py` (secret and PII scrubber for logs and traces).
- `preprocess.py`, `triage.py`, `cands.csv`, `triage.csv`, `SHORTLIST.md`, `PREP_PLAN.md`, `CLAIM_REVIEW.md`, and `LOR_CANDIDATES.md` record claim filtering, smoke testing (`smoke/`), and compute budgeting.
- `AGENTS.md` is the cross-machine session handoff and run log.

## Quick checks

```bash
# Verify all five staged Spaces offline (code, lockfile, results, logs, secrets, PII)
uv run python tools/verify_space.py spaces/rapo --verdict falsified --falsification-script falsify_rapo.py
uv run python tools/verify_space.py spaces/b2_rsp --verdict verified
uv run python tools/verify_space.py spaces/adas --verdict verified
uv run python tools/verify_space.py spaces/truth --verdict verified
uv run python tools/verify_space.py spaces/cfgrl --verdict verified

# Run the offline RaPO falsification checks (<1s, CPU)
uv run python spaces/rapo/falsify_rapo.py
```
