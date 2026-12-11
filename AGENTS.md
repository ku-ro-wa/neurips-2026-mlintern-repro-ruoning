# NeurIPS 2026 ML Intern reproduction hackathon: shared context

Shared memory for agent sessions across two machines (the 3080 desktop and a laptop with no GPU).
Agent conversations stay on the machine where they ran, so this file is the **handoff**:

- Session start: `git pull`, then read **In flight** and **Current state**.
- Session end: update **In flight**, **Current state** and **Session log**, then commit,
  `git pull --rebase` (the user also commits, e.g. org-page updates) and push, including the logs
  of any run that finished.

## Goal

Hugging Face hackathon ([org page](https://huggingface.co/Neurips-2026-MLIntern-Repro)): pick up
to 5 claims from the claim list
([dataset](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers)), reproduce each
claim, and give a verdict: verified / falsified / inconclusive. Each reproduction then qualifies for
award entries (RL env, workflow app, explainer, best falsification, open artifact).

- User registered on **Nov 26, 2026**. Registration closes **Nov 29, 2026**; hackathon runs
  **Nov 30 – Dec 13, 2026**.
- Submission: one **public HF Space per paper** with: an end-to-end script, the exact environment
  (`uv.lock`), the paper's number vs. ours, full logs including failed runs, the verdict with a
  reason, and the agent trace (as an HF dataset).
- Rules that shape the work: state any reduced scale honestly; a falsification needs a script
  showing the problem; remove personal data from logs and traces.

## Selection criteria (user's)

1. Compute: local RTX 3080 (10 GB VRAM) or a short hobbyist-budget cloud session.
2. Public code. 3. Public/synthetic data. 4. Crisp numeric claims beat fuzzy or figure-read ones.
5. Interest match: the user wants papers they understand and care about, not just cheap ones.

## User profile

- Computer-engineering undergrad, self-taught ML: a light deep-learning class (CIFAR-100
  project), Andrew Ng's ML specialisation, IBM Data Science, Imperial's Math for ML (Deep Learning
  specialisation in progress).
- Hands-on: a content-forecasting pipeline (several model families on sparse data, final model an
  ensemble), Kaggle-style tabular work (Home Credit), small NLP projects.
- Interests: LLMs/NLP, RL (no hands-on experience yet), model behaviour and interpretability.
- Side idea: a "what object is this voice?" experiment probing audio LLMs' free associations,
  inspired by arXiv 2610.36449 (visual symbols steering VLMs).
- Goal: learning and interest first, awards secondary. Beginner, with a complicated relationship
  with maths. Explain papers in plain English first.

## Environment

- WSL Ubuntu; run everything inside WSL (see `WSL_NOTES.md`, which is gitignored).
- Desktop uptime: Windows 10 with sleep off; there are no OS updates, so no forced restarts. Don't
  accept the Windows 11 upgrade prompt during the hackathon. Keep a WSL terminal open while jobs run.
  Make queued jobs resumable (e.g. KGO `runner.py --resume`) in case of a power cut.
- There is no `python` on PATH: use `uv run <script>` / `uv run python -c ...`.
- Read arXiv IDs as strings (`dtype={"arxiv_id": str}`), otherwise `2611.04760` becomes `2611.0476`.
- Hugging Face CLI installed and authenticated (`hf auth whoami` checked). Gated repos still require per-repo access.
- Git: repo-local identity `ku-ro-wa <kurowa.jp@gmail.com>`; remote is the **private**
  repo `github.com/ku-ro-wa/neurips-2026-mlintern-repro-ruoning`.

## Files

- `preprocess.py` writes `cands.csv` (the 505 non-"harder" claims, a few columns).
- `triage.py` writes `triage.csv`: heuristic scores (compute/code/data/crisp) plus code links for
  all 505 claims. Fetched metadata is cached in `.cache/` (gitignored).
- `SHORTLIST.md` is the **single source of truth** for candidate papers, tiers and the draft pick.
- `PREP_PLAN.md`: pre-start plan (rules quotes + organizer questions, per-claim preregistration,
  unknowns, compute budget, KGO submission dry run, open decisions for the user).
- Data sources: Papers with Code API `https://paperswithcode.co/api/v1/papers/{arxiv_id}` and
  `.../papers/{internal_id}/repositories`; arXiv API `export.arxiv.org/api/query?id_list=...`.

## Sponsors and credits (org page, checked 2026-11-27)

- Hosts: Gradio + Hugging Face. Sponsors: Modal (main), Maritime, Mirendil (Lor); "more coming".
- Participant credits go to the first N eligible participants only: Modal $100 (first 1000), Lor $200
  (first 500, then $100 for next 1,000), Maritime LLM $50 (first 1000), HF $20 for the first 1000
  and **$10 for everyone after**. On Nov 30 the user confirmed registration in the 1001–1500 band,
  claimed the new **$10 HF credit**, and is awaiting the email for **$100 Lor credit**. Treat Lor as
  pending; don't assume it can pay for GPU Jobs. The older expiring HF balance is separate.
- Awards (7, criteria still TBD): Best Reproduction on Modal ($5,000 Modal credits; needs experiments run
  on Modal), RL env ($1k Maritime LLM; Harbor/OpenEnv), workflow app, explainer, falsification
  ($1k Lor), open artifact, community choice (new; $1k Modal). Each entry must build on a reproduced paper.

## Org page update (checked 2026-12-03)

- **A build entry is mandatory for any award** (RL env, workflow app, explainer, falsification, open
  artifact), each built on a reproduced paper. Reproduction alone can't win anything, including
  Community choice and Best Reproduction on Modal (needs the "ran on Modal" box ticked; ours ran on
  the 3080/HF Jobs, so we don't qualify unless something is rerun there).
- Submission form opens **Dec 7**; deadline **Dec 13 23:59 AoE**; resubmit freely. The form flags keys,
  emails and home folders: run `tools/scrub.py` on everything. Mirendil office hours Dec 3, 10am PT.
- **The takeaway must be in the user's own words** (agent-written answers are disqualified). The agent
  may only give a skeleton: claim, ours vs. paper, scale caveat, prompts like "what surprised you?".
  Never a finished paragraph.
- Entry requirements: RL env = public Harbor/OpenEnv dataset + RL-trained model with a reward-hacking
  check (heaviest); workflow app = `gr.Workflow` Space + user-written README section; explainer =
  single-page interactive Space + user-written README section; falsification needs a *falsified* verdict
  and a script (none of ours is; Gemma gambling 7.6 vs 5.4 is too weak); open artifact = public
  model/dataset/tool with a card.
- Claim list size: the dataset `Neurips-2026-MLIntern-Repro/papers` has 1,046 rows (505 standard + 541
  harder; our 505 are unchanged). The Space has 1,747 paper cards (`data/p`) + 327 add-on cards
  (`data/x`) = 2,074, which matches the page's "2,075". Only 983 of the dataset's papers are in `data/p`
  and 17 in `data/x`; the earlier total was never recorded, so we can't say whether the list grew.

## In flight

Work that is running or half-done right now. Overwrite this at the end of each session.
For each item: the machine, what it is, its start time, its log path, its expected end, and the
next action.

- **In flight:** Nothing running (~`$0.52` HF balance left; Lor balance **`$9.99`**; Colab ~107 CUs left; local GPU idle). **Final 5-paper lineup LOCKED (2026-12-10):**
  1. **RaPO (`2605.09640`)** — **`falsified`** (nuanced; 7 full 10-task runs + KL=0 diagnostic + upstream code audit; `runs/rapo/results.md`).
  2. **B2 RSP (`2605.11936`)** — **`verified`** (clean-room reimplementation, 4/4 cells × 5 independent draws; `runs/b2_results.md`).
  3. **ADAS (`2606.10829`)** — **`verified`** (4/4 benchmarks at exact `k=8, bs=1`, 1-line upstream fix + batch-equiv check; `runs/adas_results.md`).
  4. **Truth Compression (`2603.11749`)** — **`verified`** (20/20 runs, 0 scope caveats).
  5. **CFGRL (`2505.23458`)** — **`verified`** (40/40 runs across 2 OGBench mazes; optional fast `w=1` eval on saved checkpoints on 3080 desktop).
  *(Dropped from final 5: Gambling `2509.22818`, KGO `2611.04760`, DP-LoRA `2510.01137`.)*
- **Build entries plan ($0 compute, before Dec 13 23:59 AoE; submission form enforces >=1 award category per submitted Space):**
  1. **RaPO (`2605.09640`):** **Best Falsification ($1k Lor)** (`prep/rapo/` falsification/diagnostic scripts + `grpo_cfg.json` + KL=0 run + upstream code audit) + **Open Artifact** (public `Ruo-ning/rapo-repro-runs` 7-run dataset).
  2. **B2 RSP (`2605.11936`):** **Open Artifact** (clean-room RSP code + full 24-run / 21,828-rollout HF dataset from 3080 desktop `runs/b2_probe/` & `runs/b2_7b/`) + **Best Explainer** (single-page interactive truncation/rambling explorer Space, with user-written README section).
  3. **ADAS (`2606.10829`):** **Open Artifact** (patched LLaDA-8B eval harness + `check_batch_equiv.py` left-padding diagnostic + 8-arm per-sample JSONLs & NFE dataset).
  4. **Truth Compression (`2603.11749`):** **Best Explainer** (single-page interactive scaling & random-vs-coherent probability-mass explorer, with user-written README section) and/or **Open Artifact** (20-run dataset).
  5. **CFGRL (`2505.23458`):** **Open Artifact** (reusable OGBench `eval_ckpt.py` harness + 40-run per-goal/per-checkpoint success dataset).
- **Next action:** **ALL 5 REPRODUCTIONS SUBMITTED (2026-12-12)** via `Neurips-2026-MLIntern-Repro/neurips26-submission-form` ahead of the Dec 13 23:59 AoE deadline! All **5 public static Spaces** (`RUNNING`, HTTP 200) and **4 public HF datasets** (`Ruo-ning/rapo-repro-runs`, `Ruo-ning/b2-rsp-repro-runs`, `Ruo-ning/adas-repro-runs`, `Ruo-ning/neurips26-repro-traces`) are live and verified:
  - `https://huggingface.co/spaces/Ruo-ning/neurips26-repro-rapo` (`2605.09640`, `falsified`, Best Falsification + Open Artifact)
  - `https://huggingface.co/spaces/Ruo-ning/neurips26-repro-b2-rsp` (`2605.11936`, `verified`, Best Explainer + Open Artifact)
  - `https://huggingface.co/spaces/Ruo-ning/neurips26-repro-adas` (`2606.10829`, `verified`, Open Artifact)
  - `https://huggingface.co/spaces/Ruo-ning/neurips26-repro-truth-compression` (`2603.11749`, `verified`, Best Explainer)
  - `https://huggingface.co/spaces/Ruo-ning/neurips26-repro-cfgrl` (`2505.23458`, `verified`, Open Artifact)
  Keep all 5 Spaces and 4 datasets **public** through judging. Nothing left required (resubmission remains open until Dec 13 23:59 AoE if anything ever needs a tweak).
- **Completed Lor/cloud execution log (2026-12-08–10):**
  1. ~~**B2 (`2605.11936`, Random Soft Prompts):**~~ **DONE & VERIFIED** (`runs/b2_results.md`; 1.5B local $0 + 7B Lor 1×H100 **$1.08**, 12m 14s).
  2. ~~**ADAS (`2606.10829`, Diffusion LLM Sampler):**~~ **DONE & VERIFIED** (`runs/adas_results.md`; all 4 benchmarks × 2 arms at `k=8`, `bs=1` on Lor 1×H200/H100, ~$22.60; HumanEval 6.10→16.46%, MBPP 6.60→25.60%, MATH500 2.40→17.80%, GSM8K 23.05→39.27% flex / 22.06→39.73% strict; NFE identically matched 64/64 and 32/32).
  3. ~~**RaPO (`2605.09640`, Continual GRPO VLM):**~~ **DONE & FALSIFIED (nuanced)** (`runs/rapo/results.md`; 6/6 paired runs + KL=0 diagnostic + upstream code audit).
  4. **Optional desktop polish (only if quick):** CFGRL paired `w=1` vs `w=3` eval on saved checkpoints in `~/runs-work/` on the 3080 desktop.
  - **Parked for post-Dec 13 / side project (if Lor credits remain):** Sensory (`2510.02425`) and AffectGPT-RL (`2605.06126`).
  - **Lor VM safety rules:** `lor vm` 1×H100 + 8 vCPU + 48 GiB RAM is **$4.52/h** (96 GiB RAM is **$4.91/h**). Always set `--expires-at` (≥3.5h per RaPO seed), delete immediately after downloading, and run jobs >45 min **detached (`setsid nohup`)** because `lor vm exec` has a ~60-min server stream timeout. Never use `pgrep -f` watchers.

## Current state

- **2026-12-10 Final 5-paper lineup + RaPO nuanced `falsified` verdict LOCKED (`prep/rapo/collect.py` → `runs/rapo/{results.md,summary_all.json}`):**
  - **Locked 5:** RaPO (`2605.09640`, `falsified`), B2 RSP (`2605.11936`, `verified`), ADAS (`2606.10829`, `verified`), Truth Compression (`2603.11749`, `verified`), CFGRL (`2505.23458`, `verified`). Dropped: Gambling, KGO, DP-LoRA.
  - **Planned build entries (2):** Best Falsification on RaPO + Open Artifact / Interactive Explainer on B2 RSP (note: B2 `.jsonl` rollouts live on 3080 desktop in `runs/b2_probe/` & `runs/b2_7b/`).
  - **RaPO 3-seed (`1990`, `1993`, `1996`) summary:** RaPO `85.14 ± 1.35%` `last_acc` / `6.13 ± 1.96%` `FR` (matches Table 1 `85.92 ± 1.82` / `4.69 ± 1.71`) vs. Sequential GRPO `82.32 ± 4.85%` / `10.69 ± 5.07%` `FR` (+7.65 pp above Table 1 `74.67 ± 1.27` / `20.02%`); paired RaPO − GRPO `+2.82 ± 3.52 pp` ($t_2=1.39, p=0.30$; GRPO wins `s1993` `87.65%` vs `86.68%` & leads T1–T8 / `average_acc` `89.01%` vs `88.57%`), `FR` `−4.56 ± 3.63 pp` ($p=0.16$); KL-free `s1993` still scored `84.42%` / `9.74%` `FR` (+10.79 pp above Table 8 `73.63%`).
  - **RaPO upstream code & log audit (`LMMMEng/RaPO@b6f76fe`):** (1) `dp_actor.py:287` confirms `NUM_GPUS=1` vs `4` is mathematically equivalent (`global_batch_size=64`, `lr=1e-6` constant, `24` steps/task); (2) repo ships no GRPO/SFT/L2/EWC/LwF baseline scripts and `image_cls_cil_rapo.py` is a persistent-worker rewrite; (3) CTAN bug in `_rapo_components.py:266-275` overwrites `ema_std` with single-batch `last_batch_reward_std` at every task ≥ 2, triggering undocumented `guard_abs_max=5.0` fallback to vanilla GRPO `14×` (`s1993`) and `34×` (`s1996`); (4) on `grpo_kl0_s1993`, T1/T3/T4 plummeted at T8–T9 then jumped back up `+13.8 / +12.9 / +10.4 pp` at T10 with zero replay, pointing to reversible prompt-recency/output drift under `--prompt_seen_labels` + `T=0.6` eval.
- **2026-12-09 ADAS full reproduction DONE (`runs/adas_results.md`; Lor balance: $50.10 with RaPO s1990 in flight):**
  - **ADAS (`2606.10829` Diffusion LLM Sampler) = VERIFIED** (`GSAI-ML/LLaDA-8B-Base`, `k=8`, `temperature=0`, `generation_batch_size=1`, `yusufsahin99/ADAS` @ `ba936d2` + documented 1-line fix `eval_llada.py:479` `gamma=self.gamma` → `dbes_gamma=self.gamma`; `prep/adas/{run_adas_h100.sh,run_gsm8k_adas_h100.sh,check_batch_equiv.py,collect.py}`):
    - HumanEval (N=164, NFE 64/64): **6.10% → 16.46%** (+10.37 pp; paper Table 19: 5.49 → 20.12%).
    - MBPP (N=500, NFE 64/64): **6.60% → 25.60%** (+19.00 pp; paper Table 19: 7.00 → 25.20%).
    - MATH-500 (N=500, NFE 64/64): **2.40% → 17.80%** (+15.40 pp; paper Table 19: 3.40 → 19.20%).
    - GSM8K (N=1319, NFE 32/32): **23.05% → 39.27%** flexible / **22.06% → 39.73%** strict (+16.22 / +17.67 pp; paper Table 19: 22.67 → 42.46%).
    - Key findings: `check_batch_equiv.py` caught that left-padded `bs>1` alters LLaDA outputs (`exact=1/4`), so all 8 arms ran at exact `bs=1`; `math500.yaml` hardcodes 4-shot prefix so `--num_fewshot 0` was used. Per-sample JSONLs and NFE stats stored locally in `runs/adas/` (untracked in git); aggregated `results_*.json`, `runs/adas_results.md`, and logs committed.
  - **RaPO (`2605.09640`) 2-task probe + paired seed `1990` (RaPO + sequential GRPO) DONE (Lor balance: `$9.99`, no VMs running):**
    - Probe (`prep/logs/rapo/README.md`, `runs/rapo_probe/probe_summary.json`, ~$6.05): Task 1 92.61%, Task 2 91.88%, forgetting 0.00%; established 96 GiB RAM + `gpu_memory_utilization=0.55` + 4 dep pins (`xgrammar==0.1.17`, `pyarrow==20.0.0`, `omegaconf==2.3.0`, `setuptools<80`).
    - Full 10-task RaPO seed `1990` (`prep/logs/rapo/rapo_s1990/README.md`, `runs/rapo/rapo_s1990/summary_s1990.json`, 2h 45m / **$13.86**, VM deleted): Task 10 `last_acc` **84.18%** (paper 85.92 ± 1.82), `average_acc` **87.59%**, `forgetting_rate` **8.33%** (paper 4.69 ± 1.71; T1 fell 91.0→59.3%). Peak host RAM 63.0 / 96 GiB, peak VRAM 78.9 / 80 GB. Response length grew 8× (76→605 tokens).
    - Full 10-task sequential GRPO seed `1990` (`prep/logs/rapo/grpo_s1990/README.md`, `runs/rapo/grpo_s1990/summary_s1990.json`, 2h 37m run / 2.98h VM / **$14.62**, auto-deleted): Task 10 `last_acc` **78.18%** (paper 74.67 ± 1.27), `average_acc` **86.61%**, `forgetting_rate` **14.62%** (paper 20.02 ± 4.91; T1 fell 91.6→47.3%, T2 90.4→53.6%). **Paired RaPO − GRPO (`s1990`):** **+6.00 pp `last_acc`**, **−6.29 pp `forgetting_rate`** (paper +11.25 / −15.33 pp) — clearly favors RaPO above the 2 pp threshold, though attempt 1 vs attempt 2 on GRPO `s1990` also revealed ~5 pp rollout variance at T8 (`86.04%` vs `81.20%`). 73% of GRPO wall time (6,880 / 9,420 s) is eval.
- **2026-12-08 B2 full reproduction DONE (`runs/b2_results.md`; Lor balance after B2: $91.06):**
  - **B2 (`2605.11936` Random Soft Prompts) = VERIFIED** (all 4 cells, baseline + 5 independent RSP `L=20` draws each; `prep/b2_rsp/{rsp_probe.py,collect.py,run_1.5b_local.sh,run_7b_h100.sh}`):
    - 1.5B MATH-500 (local 3080, $0): **33.80% → 47.12% ± 1.04** (+13.32 pp; paper Table 2: 34.40 → 48.80 ± 2.09).
    - 1.5B GSM8K (local 3080, $0): **40.56% → 51.34% ± 1.28** (+10.78 pp; paper Table 2: 37.45 → 50.24 ± 2.09).
    - 7B MATH-500 (Lor 1×H100, $1.08 total for both 7B benchmarks): **52.20% → 70.12% ± 0.83** (+17.92 pp; paper Table 2: 52.20 → 69.40 ± 1.03; claim 1-seed: 70.40).
    - 7B GSM8K (Lor 1×H100): **60.12% → 77.57% ± 0.85** (+17.45 pp; paper Table 2: 58.30 → 75.88 ± 0.36; gain +17.45 vs +17.58 pp).
    - Per-problem outputs stored locally in `runs/b2_probe/` and `runs/b2_7b/` (`.jsonl` untracked in git; summaries + logs committed).
  - **Gambling (`2509.22818`)** is swap-out #1; remaining queue is **ADAS → RaPO**, then optional polish.
  - **C1 (`2605.06642` StraTA) = CLEAN NO-GO:** WebShop Py3.8 + Java 11 + Lucene passed local dry-run (`prep/test_strata_webshop.sh`, env in `~/runs-work/strata-envs/webshop`), then Lor 1×H100 timing probe (`prep/strata_h100_probe.sh`, logs in `prep/logs/strata_probe/`, ~$7.44 total across 2 probes) measured **375.7 s/step** (4.84M tokens/step, 35% MFU) → ~$130–$140 for 1 StraTA + 1 compute-matched GRPO run (> $92.22 budget). Also caught upstream `train-grpo` using `n=8` instead of `32` and a verl Tensor JSON logger crash.
  - **Other audited candidates (all $0 local, `prep/LOR_TRIAGE.md` + `prep/logs/audit_trees.txt`):**
    - **GO:** **ADAS** (`2606.10829`, `repos/ADAS`, ~$3–$8), **RaPO** (`2605.09640`, `repos/RaPO`, ~$20–$35), **A3** (`2610.17117` Gluing Local Contexts, $0 local, 3/8 models match; needs HF license approval for `Llama-2-7B` & `Meta-Llama-3-8B`).
    - **NO-GO / skipped:** A1 (`2511.08579`, full 8B SFT 20–30 epochs, >$100), B1 (`2605.22869`, 32K steps/run × multiple seeds + Llama-3 403, >$100), C3 (`2605.04542`, unbatched HF batch-1 MCMC teacher ~35–40h, >$100), VLM Retrieval Heads (`2611.04903`, no `LLaVA-OneVision-7B` config/rankings in repo + ~13.3h Step 1), Safety Thinking (`2606.25013`, full 4-model from-scratch ~$75–$125), CoT OOD (`2611.06438`, cheap ~$3–$5 but buggy reconstructed scripts: missing `--seed`, missing `--prompt_file`, unmasked pad labels).

- **2026-12-07 handoff:** all five verdicts walked through with the user (all "verified", scopes in
  `SESSION_2026-12-07.md`). Parked extras: K2VAE retrain probe (H96 s0 CRPS 0.170, `runs/k2vae_probe/`),
  GPT-4o-mini/4.1-mini gambling runs (user can make an OpenAI key), CFGRL paired w=1/w=3 ablation, Lor-credit
  paper choice. Lor credits are agent tokens + GPU only, not usable for OpenAI/Gemini API calls.

- **KGO results (20/20 runs, `runs/kgo/results.md`):** horizon average 0.1599 vs paper 0.160; every
  horizon within the paper's ± (e.g. H96 0.1338 ± 0.0009 vs 0.134 ± 0.001); both organizer checks
  pass. Other-machine check (HF A10G, Space script from a fresh container,
  `runs/kgo_othermachine/hf_job_a10g.log`): H96 seed 0 CRPS 0.13335 vs 0.13393 on the 3080: not
  bit-identical (different GPU), but the gap is within the seed std. The private Space `Ruo-ning/kgo-repro` holds
  run.sh/collect.py/requirements.lock (`spaces/kgo/hf_job.sh` launches the check).
- **Gambling full runs done** (HF Jobs l40sx1, 3,200 games each, 0 errors; `runs/gambling/full_{llama,gemma}`,
  job logs beside them, also in the private dataset `Ruo-ning/gambling-repro-runs`). Llama fixed 0.4%
  [0.2, 0.8] → variable 72.0% [69.7, 74.1] (paper 0.4 → 72.3), diff +71.6 pp [+69.3, +73.8]
  (paper +71.9 [+69.6, +74.0]). Gemma 0.0% → 7.6% [6.4, 9.0] (paper 0.0 → 5.4; ours is
  higher, p≈0.01, but still the smallest gap). Cost ≈ $2.9 for both runs; total HF spend ≈ $3.5.
- **Truth compression done (20/20 runs):** 86M random 59.2 ± 0.8 (paper 59.0 ± 0.8), coherent 49.2 ± 0.4
  (48.8 ± 0.4), length-matched 49.4 (49.3); 3.5M/12M/26M random 18.6/31.5/44.1 (paper 18.6/31.6/44.1).
- **CFGRL done (40/40, `runs/cfgrl/`, 8 seeds, mean of 800K/900K/1M success %):** pointmaze-giant
  CFGRL 32.2 ± 7.9 vs flow GCBC 5.6 ± 1.7 vs Gaussian GCBC 1.6 ± 1.5 (paper 30 ± 10 / 4 ± 2 / 2 ± 2),
  Welch p = 2e-5; humanoidmaze-medium CFGRL 17.8 ± 1.3 vs flow GCBC 7.0 ± 0.8 (paper 19 ± 6 / 8 ± 3),
  Welch p = 3e-10. All within the paper's ±; organizer falsification conditions not met. Collector script still to write.
- **DP-LoRA done (10/10, `runs/dplora/`):** step 200 baseline 51.81 ± 2.63 vs denoiser 79.25 ± 1.48;
  step 400 baseline 81.52 ± 0.87 vs denoiser 85.03 ± 0.63 (accuracy %, 95% t-CI half-widths).
  Intervals are disjoint at both steps, supporting the organizer's claim.
- **Slot 5 = Gambling** (user, 2026-11-29). Driver `spaces/gambling/run_vllm.py` (uv script for HF Jobs):
  imports the authors' game/prompt/parser/`play_game` unmodified at commit 03fc6f4, one thread per game,
  batched vLLM 0.34.0 generation; disclosed differences in its docstring (vLLM numerics, per-game
  RNG, per-request seeds). CPU-tested with a fake LLM (deterministic, retry paths hit); 8-game Gemma smoke
  test on l40sx1 fine (`runs/gambling/smoke_gemma_8games*`). Llama licence approved 2026-11-29. Sensory is dropped.
- Queue scripts (they double as the Spaces' end-to-end scripts): `spaces/kgo/job.sh` (wraps run.sh),
  `spaces/truth/run.sh`, `spaces/dplora/run.sh`, `spaces/cfgrl/run.sh` + `eval_ckpt.py` (OGBench
  protocol: train with eval off, then 5 goals × 50 episodes at 800K/900K/1M from checkpoints;
  tested on a 2K-step run). Each pins and checks the upstream commit. Heavy files go to `~/runs-work/`.
  Still to write: per-paper collect/verdict scripts for truth, DP-LoRA, CFGRL (KGO has `collect.py`).
- Slot 5 prep: Gambling CPU audit matched all six bankruptcy rates from 19,200 canonical released games; not an independent rerun. Sensory Qwen3-32B A100 probe succeeded (`prep/logs/sensory_probe.log`): 61.38 GiB reserved, warm 10.51–12.20 s per generation, extrapolated ~9–10.5 h / ~$22–26 for 3,072 generations alone. User reports nearly $10 in HF credits; no slot-5 decision yet.
- See **Registration shortlist** at the top of `SHORTLIST.md` for the four selected papers and
  deferred fifth slot. Keep every other shortlist entry.
- Smoke tests done for all 8 ("Smoke-test log" and "Qualitative comparison" in `SHORTLIST.md`;
  worker reports in `smoke/batchA.md` and `smoke/batchB.md`). Locally solid: KGO, truth-compression,
  CFGRL, LoRA-LR (reduced). Cloud: CoT OOD, gambling, sensory; DP-LoRA is borderline.
- Smoke-test conventions: clone into `repos/<name>` (gitignored), one `uv` venv per repo, never
  edit upstream code except documented minimal fixes. Measure peak GPU memory (~8.3 GB free) and
  time per step, and extrapolate the full-claim cost. Skip anything that needs >10 GB or a
  token/key, and note why.
- Prep plan written (`PREP_PLAN.md`). Rules don't say whether pre-Nov-30 runs count; judges re-run
  code. Open user decisions are listed in its §8. Don't start claim-scale runs until the rules
  question is answered.
- Pre-start checks done (PREP_PLAN §7): humanoidmaze cost measured; DP-LoRA denoiser step-200 = 78.2
  (1 seed); truth script runs; KGO `spaces/kgo/run.sh` fresh-clone reproduces CRPS bit-identically;
  `tools/scrub.py` works. WSL `/tmp` is a small tmpfs: put big work dirs under `$HOME`.
- Colab units expired (2026-11-26): no Colab. The other-machine KGO check runs on HF Jobs
  (`a10g-small`, <$1, paid from the HF $10 credit, or own money if it arrives late); free Colab
  T4 cannot run KGO (sm_75).
- PREP_PLAN §8 decisions recorded (2026-11-26): no claim-scale runs before Nov 30; KGO with published
  K2VAE (K2VAE rerun = optional extra); truth compression incl. small sizes, 2-check verdict rule;
  CFGRL with the OGBench eval protocol, humanoidmaze included, all local; DP-LoRA local; slot 5 none
  for now (user decides by Nov 30); up to $20 own money; user ~2–3 h/day.
- Two machines: the 3080 desktop (GPU queue) and a laptop (no GPU). Sessions are local per machine,
  so commit and push state at the end of every session; collect agent traces from both.
- **User availability:** thesis oral defence on **Dec 5**. Dec 1–5 is reduced bandwidth (daily
  rehearsal plus Q&A study); Dec 5 is fully off. Ask for decisions only before Dec 1 or from Dec 6;
  between those dates, only short optional check-ins (e.g. a 30-min verdict walkthrough on Dec 1–2).
- Schedule: Nov 30 launch **one sequential queue** (KGO → truth compression → DP-LoRA → CFGRL with
  2 parallel runs; ~3.5 days, done ~Dec 4). A failed job is logged and the queue continues; reruns
  happen after Dec 5. The queue writes a one-line status file the user can check from the laptop.
  Dec 6–13: DP-LoRA/CFGRL verdicts, sign-off on all four, build and publish the Spaces.
- Next (from Dec 6): write the remaining collect/verdict scripts (truth, DP-LoRA, CFGRL), verdict sign-off, build Spaces. See `CLAIM_REVIEW.md` for live catalog
  differences and open questions for the organizers. Dec 1 office hours (user attended) were only an
  event overview and a Modal intro: no new rules info, so those questions are still unanswered.

## Session log

Newest first, one line each.

- 2026-12-12: **Submitted all 5 Spaces** via `Neurips-2026-MLIntern-Repro/neurips26-submission-form` (RaPO `falsified` — Best Falsification + Open Artifact; B2 RSP `verified` — Best Explainer + Open Artifact; Truth Compression `verified` — Best Explainer; ADAS `verified` — Open Artifact; CFGRL `verified` — Open Artifact), all linking `Ruo-ning/neurips26-repro-traces`; verified 5/5 public `RUNNING` Spaces, 4/4 public datasets, and 0 running HF Jobs / Lor VMs.
- 2026-12-12: Unslopped all 5 Space READMEs and redesigned all 5 `index.html` pages into a clean light editorial layout (fixing minor `results.json` rounding drift in CFGRL & Truth HTML, adding RaPO Seed 1990 tab & ADAS GSM8K flexible/strict toggle, and keeping user-written explainer README sections in `b2_rsp` and `truth` while removing unused `[USER_TODO]` placeholders in `adas`/`cfgrl`/`rapo`); verified 5/5 clean `PASS` in `tools/verify_space.py`; created and published all 5 public static Spaces on HF (`Ruo-ning/neurips26-repro-{rapo,b2-rsp,adas,truth-compression,cfgrl}`, all `RUNNING` & HTTP 200).
- 2026-12-11: Audited all 3.4+ GB uncompressed RaPO logs/bundles/scripts (0 secret/PII/scrub_terms hits), packaged missing `rapo_s1990/` (20 MB bundle + summaries) and `grpo_s1990/grpo_s1990_bundle.tar.gz` (15 MB) from 3080 desktop + Open Artifact dataset card (`arxiv:2605.09640`), uploaded to **`Ruo-ning/rapo-repro-runs`** (all 7/7 runs complete), and flipped **`Ruo-ning/rapo-repro-runs`** to **public**.
- 2026-12-11: Regenerated clean per-paper `requirements.lock` for **Truth Compression** (32 pkgs from `repos/compression-drives-truth/.venv`), **CFGRL** (146 pkgs from `repos/cfgrl/.venv`), **B2 RSP** (208 pkgs from cached `uv` `rsp-probe` venv, `vllm==0.34.0`), and **ADAS** (102 pkgs compiled via `uv pip compile` for Python 3.10 matching logged `torch==2.14.1` / `transformers==4.57.1` / `lm-eval==0.4.8`, fixing unsatisfiable `hf_xet==1.1.0` in `spaces/adas/requirements.txt`); all 5/5 Spaces now pass `tools/verify_space.py` with `exact_env` PASS.
- 2026-12-11: Published public rollout datasets **`Ruo-ning/b2-rsp-repro-runs`** (24 `.jsonl` / 21,828 rollouts + 4 summaries) and **`Ruo-ning/adas-repro-runs`** (8 `samples_*.jsonl` + 8 `*_stats.json` NFE traces + 8 `results_*.json`); collected, JSON-scrubbed, and published **21 raw agent traces** (17 `desktop/` from WSL/Win `pi`, Claude Code Orca workers, and Antigravity CLI + 4 re-scrubbed `laptop/` traces after catching residual leaks in `2026-12-10_antigravity_space_staging.jsonl` and `2026-11-27_pi_early_planning.jsonl`) into clean-history public **`Ruo-ning/neurips26-repro-traces`** (`format:agent-traces`, verified `PASS` against `neurips26-submission-form/checks.py`); updated all 5 Space README links.
- 2026-12-10: Locked final 5-paper lineup (**RaPO, B2 RSP, ADAS, Truth Compression, CFGRL**; dropped Gambling, KGO, DP-LoRA), RaPO's nuanced **`falsified`** verdict (audited `LMMMEng/RaPO@b6f76fe`: 1-GPU vs 4-GPU math equivalent, no baseline scripts / persistent-worker rewrite, CTAN task-boundary reseed bug + guard-rail fallbacks, reversible T1–T4 bounceback on `grpo_kl0_s1993`; regenerated `runs/rapo/{results.md,summary_all.json}`), and 2 build entries (**Best Falsification on RaPO** + **Open Artifact / Interactive Explainer on B2 RSP**).
- 2026-12-10: Compiled all 7 RaPO/GRPO runs via `prep/rapo/collect.py` into `runs/rapo/{summary_all.json,results.md}` (including Tasks 1–10 3-seed trajectory showing GRPO ahead of RaPO through Tasks 1–8 and paired $t_2$ tests); verdict & 5-paper lineup lock deferred to next session.
- 2026-12-10: Completed **`GRPO (w/o KL Loss)` diagnostic on `s1993`** (`Ruo-ning/6b1a1f1c27757469b9716859`, 1.735 h / `$4.34`, ~`$0.52` HF left; `runs/rapo/grpo_kl0_s1993/`): scored **`84.42%` `last_acc` / `9.74%` `FR`** (+10.79 pp above Table 8's `73.63 ± 1.73%` / `22.87%`), ruling out frozen-pretrained KL as the reason sequential GRPO refuses to collapse in the authors' codebase.
- 2026-12-10: Launched `GRPO (w/o KL Loss)` diagnostic on `s1993` (`Ruo-ning/6b1a1f1c27757469b9716859` on HF Jobs `a100-large`, `disable_kl=true use_kl_loss=false kl_coef=0.0`, `--timeout 115m`, uploading to `Ruo-ning/rapo-repro-runs/grpo_kl0_s1993/`) to test whether frozen-pretrained KL accounts for GRPO's +7.65 pp lift over Table 1.
- 2026-12-10: Completed **RaPO & GRPO seed `1996`** on Colab A100-80GB (`4.56h` + `2.21h`, ~89 CUs, auto-unassigned; `runs/rapo/results.md`), finishing all **6/6** ImageNet-R 10-task runs: **RaPO `85.14 ± 1.35%` (`FR 6.13 ± 1.96%`)** matches Table 1 (`85.92 / 4.69`), while **sequential GRPO `82.32 ± 4.85%` (`FR 10.69 ± 5.07%`)** is **+7.65 pp above** Table 1 (`74.67 / 20.02`), shrinking paired RaPO − GRPO to **`+2.82 ± 3.52 pp` `last_acc`** ($p=0.30$) / **`−4.56 ± 3.63 pp` `FR`** ($p=0.16$) and `−0.44 pp avg_acc`.
- 2026-12-10: Completed **GRPO seed `1993`** on HF Jobs `a100-large` (`Ruo-ning/6b195f6c126924c4c852b89b`; 1h 46m run / 1.864h job, **`$4.66`**, ~`$4.86` HF left; `runs/rapo/grpo_s1993/summary_s1993.json`): Task 10 `last_acc` **87.65%**, `FR` **4.97%** (`27–41` tok mean) — **beat `rapo s1993` (`86.68%` / `4.58%`) by +0.97 pp**! 2-seed RaPO − GRPO narrows to **+2.52 pp `last_acc` / −3.34 pp `FR`**. Meanwhile Colab A100 `rapo s1996` is healthy at Task 6 (T5: `89.70%` / `0.76% FR`).
- 2026-12-09: Launched full 10-task sequential **GRPO seed `1993`** on HF Jobs `a100-large` (`Ruo-ning/6b195f6c126924c4c852b89b`, `ARM=grpo SEED=1993 ROLLOUT_GPU_UTIL=0.50`, `--timeout 220m`, auto-uploading to `Ruo-ning/rapo-repro-runs/grpo_s1993/`).
- 2026-12-09: Completed **RaPO seed `1993`** on HF Jobs `a100-large` (`Ruo-ning/6b192a586c8590431153b4fc`; 2h 40m run / 2.753h job, **`$6.88`**; `runs/rapo/rapo_s1993/summary_s1993.json`): Task 10 `last_acc` **86.68%**, `FR` **4.58%** (nails paper Table 1 `85.92 ± 1.82` / `4.69 ± 1.71`; concise 54–72 tok responses, zero clipping; 2-seed RaPO mean **85.43% / 6.46% FR**; ~`$9.52` HF balance left).
- 2026-12-09: Prepped HF Jobs `a100-large` runner (`prep/rapo/hf_job_rapo.sh`) and launched full 10-task **RaPO seed `1993`** (`Ruo-ning/6b192a586c8590431153b4fc`, `ROLLOUT_GPU_UTIL=0.50`, `--timeout 6h`, auto-uploading to `Ruo-ning/rapo-repro-runs/rapo_s1993/`).
- 2026-12-09: Completed RaPO (`2605.09640`) clean 10-task sequential GRPO baseline seed `1990` on Lor VM `91491e3f` (2h 37m run / 2.98h VM, **$14.62**, auto-deleted; balance **`$9.99`**; `runs/rapo/grpo_s1990/summary_s1990.json`): Task 10 `last_acc` **78.18%**, `FR` **14.62%** → paired **RaPO − GRPO = +6.00 pp `last_acc` / −6.29 pp `FR`** (paper +11.25 / −15.33 pp), supporting RaPO on seed `1990` while exposing high stochastic GRPO rollout variance vs. partial attempt 1 (`86.04%` vs `81.20%` at T8).
- 2026-12-09: Completed RaPO (`2605.09640`) full 10-task seed `1990` via Orca worker (`runs/rapo/rapo_s1990/summary_s1990.json`; 2h 45m, **$13.86**, VM deleted; balance **$47.54**): `last_acc` 84.18% (paper 85.92 ± 1.82), `forgetting` 8.33% (paper 4.69 ± 1.71); 8× response-length growth makes 5 remaining runs ~$70 > $47.54 balance.
- 2026-12-09: Completed ADAS (`2606.10829`) full 8-arm reproduction (**VERIFIED**, `runs/adas_results.md`, all ADAS VMs deleted; HumanEval +10.37, MBPP +19.00, MATH-500 +15.40, GSM8K +16.22/+17.67 pp at matched NFE, +1-line upstream `gamma`→`dbes_gamma` bugfix); RaPO (`2605.09640`) 2-task probe passed via Orca Claude Opus 5.5 worker (`runs/rapo_probe/`); full 10-task RaPO seed `1990` in flight on `be28b074` (Lor balance $50.10).
- 2026-12-08: Completed B2 (`2605.11936`) full reproduction (**VERIFIED**): 1.5B 5-seed means local ($0) + 7B baseline & 5 seeds on Lor 1×H100 (12m 14s, **$1.08**, VM deleted; balance $91.06; `runs/b2_results.md`); prepped ADAS (`2606.10829`) H100 runner + batch-equivalence check (`prep/adas/`).
- 2026-12-08: Audited Lor H100 candidates; C1 StraTA NO-GO after 1×H100 timing probe (375.7 s/step; Lor balance $92.22); A1/B1/C3/VLM-Retrieval-Heads/Safety-Thinking/CoT-OOD triaged out; B2 1.5B local MATH-500 & GSM8K probes done; locked execution order **B2 → ADAS → RaPO → optional polish** (not started yet); parked Sensory & AffectGPT-RL post-Dec 13.
- 2026-12-07: Verdict walkthrough (all five verified with scope notes); K2VAE install/H96 probe (0.170); checked GPT/Gemini model availability for gambling; recorded Lor facts. See `SESSION_2026-12-07.md`.

- 2026-12-02: Queue finished 91/91; CFGRL final (8 seeds) matches the paper on both tasks.
- 2026-12-02: Windows log confirms the GPU crash was a display-driver reset (4101) as an Apple USB device was plugged in; humanoid s6 done after restart.
- 2026-12-02: A USB-C hot-plug crashed the GPU mid-queue; restarted (s6 eval-only from checkpoints, s7 retrain). Humanoid s0–s5: CFGRL 18.0 ± 1.2 vs flow GCBC 7.1 ± 0.8 (paper 19 ± 6 vs 8 ± 3).
- 2026-12-01: All DP-LoRA runs complete; resumed the interrupted CFGRL evaluations from saved training checkpoints.
- 2026-11-30: Cross-checked the live claim catalog; documented CFGRL/KGO scope questions and recorded new credits and office hours.
- 2026-11-30: Gambling full runs (Llama + Gemma) and truth compression finished; see above for results and scope.
- 2026-11-30: KGO finished (matches the paper); HF A10G other-machine check done; gambling vLLM driver written and tested; full Gemma + Llama runs launched on HF Jobs before the credit expires.
- 2026-11-30: User picked Gambling for slot 5 (if time). Built and tested the resumable queue (91 jobs); launched after local midnight.
- 2026-11-29: Audited Gambling’s released bankruptcy counts; Sensory timing probe finished, logged, and revised the full-run cost upward.
- 2026-11-28: Corrected credits: HF gives $10 after the first 1000 registrants, so plan on HF $10.
- 2026-11-28: User's thesis defence is Dec 5; schedule set around it (one unattended queue from Nov 30).
- 2026-11-27: Re-read the updated org page (Mirendil sponsor, community choice award); recorded sponsors and credits, assuming no bonus credits.
- 2026-11-26: Went through PREP_PLAN §8 open decisions with the user; all recorded.
- 2026-11-26: Ran pre-start checks (PREP_PLAN §7); added spaces/kgo/ (run.sh, collect.py, lock, Colab notebook) and tools/scrub.py.
- 2026-11-26: Wrote PREP_PLAN.md from primary sources (rules page, full dataset rows, arXiv LaTeX, repos); found CFGRL eval-protocol gap; truth-compression authors' logs match Table 1 exactly.

- 2026-11-26: User registered and configured HF CLI/skills; confirmed CLI auth and checked the six shortlist claims against the organizer dataset.
- 2026-11-26: User selected KGO, truth compression, CFGRL and DP-LoRA; deferred slot 5 (Gambling or Sensory).
- 2026-11-25: Recorded the cut-to-5 discussion (CFGRL explainer, gambling requirements, why sensory is last).
- 2026-11-25: Orca workers finished batches A/B; merged the results and the 8-paper comparison into SHORTLIST.
- 2026-11-25: Smoke-tested 2603.11749 (clean) and 2611.06438 (SyntaxError in released scripts;
  cloud only); handed the other 6 to two Orca workers.
- 2026-11-24: User chose the Working list: the 5 strong fits + 2505.23458, 2510.02425, 2510.01137.
- 2026-11-24: Re-ranked for interests (see SHORTLIST "Interest-matched shortlist"); new draft
  pick: CoT OOD, truth-compression, LLM gambling, KGO forecasting, LoRA learning rate.
- 2026-11-24: Checked the shortlisted repos (GitHub API) and searched GitHub for code for the 21 best
  claims with no code link; added Tier 1b / needs-reimplementation; swapped DPSMC for
  Kronecker-Cayley in the draft pick.
- 2026-11-24: Ran preprocess, built `triage.py`/`triage.csv`, wrote `SHORTLIST.md`, created the
  private GitHub repo, added this file.
