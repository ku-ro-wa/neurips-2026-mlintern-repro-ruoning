# Pre-competition prep plan (Nov 26 → Nov 30, 2026)

Written 2026-11-26. Sources: hackathon page
([org README](https://huggingface.co/Neurips-2026-MLIntern-Repro)), the organizer dataset rows
(`Neurips-2026-MLIntern-Repro/papers` parquet, all fields), the papers' **LaTeX sources** (arXiv
e-print), the pinned upstream repos in `repos/`, the authors' released per-run outputs where
present, `hf jobs hardware`, and the smoke reports in `smoke/`. Nothing here was run at claim scale.

Items marked **[you]** are decisions left to the user.

---

## 1. Rules: what they say, and what is still unclear

Quoted from the org README (fetched 2026-11-26):

- Dates: "Nov 30 – Dec 13, 2026"; "Changes after the deadline do not count. We judge your Space as
  it was at your last submission." Submissions can be edited and resubmitted until the deadline.
- Per paper, one public Space with: **Code** "One script that runs the experiment from start to
  finish"; **Environment** "(for example `requirements.txt`, `uv.lock` or a Dockerfile)";
  **Results** "The number the paper reports and the number you got"; **Logs** "The full output of
  each run, including runs that failed"; **Verdict** "with a short reason"; **Agent trace** "The
  log of your AI agent session, saved to a Hub dataset."
- "Be honest about scale. If you trained for fewer steps or used less data than the paper, say so."
- "Falsified claims need proof: a script that shows the problem, and what kind of problem it is
  (for example an error in the paper or a bug in the official code)."
- "Remove personal data from your logs and trace before you publish them." (A helper tool is "TBD".)
- Judging: "**Numbers: we re-run your code** and compare the result with the number in the paper."
- The submission form "also asks which agent and model you used, how much you helped the agent,
  and whether you looked at other people's reproductions."
- "The exact folder layout, a starter template and a participant guide will be shared before the
  start TBD." Terms and conditions: TBD. Credits: $20 HF + $50 Maritime; "How and when: TBD".

**Nothing in the rules says whether work done before Nov 30 counts.** The README discussions
(#1, #5, #6) have no organizer answers on this.

### Questions to ask organizers (Discord or README discussion)

1. Can experiments run before Nov 30 be submitted, or must claim-scale runs happen between
   Nov 30 and Dec 13? Must the agent trace cover pre-start sessions (shortlisting, smoke tests)?
2. "We re-run your code": on what hardware, and with what time limit? Our honest full runs range
   from ~2 h (KGO) to tens of GPU-hours (CFGRL, DP-LoRA). Is a documented single-seed or
   single-cell check mode acceptable for the re-run?
3. Must runs happen on HF infrastructure (Jobs), or is a local GPU fine if the Space documents it?
4. Agent trace format for non-ML-Intern agents: is a scrubbed pi-agent JSONL session file
   acceptable? What about traces from helper agents (Orca workers)?
5. Claim scope: must every sub-statement in the organizer row be reproduced? For example, truth
   compression's 3.5M–26M values, CFGRL's humanoidmaze half, and KGO against the published K2VAE
   numbers vs. a rerun.
6. Upstream repos with **no licence** (CFGRL, DP-LoRA, gambling, sensory): may the Space vendor
   their code, or must the script clone it at a pinned commit at run time?
7. When will the folder template and the $20 HF credits arrive (before or after Nov 30)?

**Independent check:** a written organizer reply (Discord message or discussion answer), saved
into the repo.

---

## 2. Per-claim preregistration

Write these down **before** any claim-scale run. Every number below comes from the organizer row and
the paper's LaTeX. The falsification criterion is the organizer's, quoted.

### 2.1 KGO (2611.04760): ETTh2, context 96

| Item | Value |
|---|---|
| Claim | KGO CRPS < K2VAE at H = 96/192/336/720: 0.134/0.155/0.173/0.177 vs 0.162/0.186/0.257/0.280 (avg 0.160 vs 0.221) |
| Source | Table 5 (p. 21); averages in Table 1 |
| Metric | CRPS from 100 samples, ProbTS evaluator; ± = std over 5 retrain+eval runs |
| Runs | 4 horizons × 5 seeds (seeds 0–4) |
| Organizer falsification | "horizon-averaged CRPS … not clearly below K2VAE's 0.221 (e.g. above about 0.20), or KGO's CRPS at H=96 or H=192 lands within one K2VAE std of K2VAE's mean" |
| Pre-registered comparison | Mean ± std over the 5 seeds per horizon; horizon average; check against both organizer conditions |
| Config diff | Repo `configs/ltsf/etth2/KGO.yaml`: `max_epochs 10`, `limit_train_batches 100`, `batch_size 256`, `num_samples 100`. The paper's appendix gives no conflicting training settings, and seed 0 already matched all 4 horizons within ~1 paper std. |
| Known caveat | The K2VAE column equals the K2VAE paper's own Table 6 to the digit, so it was **copied, not rerun** (`smoke/batchA.md`). |

**[you]**
- Rerun K2VAE under the same ProbTS setup (`decisionintelligence/K2VAE` exists, last push
  2025-07)? That is a separate experiment and the only route to a fairness finding.
- H=720 fills the card (9.98 GB) and slows ~7×. Lowering `test_batch_size` is a config change and
  should not change the metric, but it must be disclosed. Change it, or keep the defaults and
  accept the slowdown?

### 2.2 Truth compression (2603.11749): denoising corpus, 86M

| Item | Value |
|---|---|
| Claim | 86M: random-error share 59.0 ± 0.8 % vs coherent 48.8 ± 0.4 % (49.3 ± 0.4 length-matched); random share at 3.5M/12M/26M = 18.6/31.6/44.1 % |
| Source | Table 1 (p. 4) |
| Metric | Aggregate share of probability mass on the correct completion over the enumerated false support; null = 50; ± = **population** SD over 4 seeds |
| Paper settings (LaTeX §3) | AdamW wd 0.01, cosine + warmup, lr 3e-4, seq 256, batch 32, 5000 steps, seeds 4, PyTorch for the denoising experiments |
| Repo | `scripts/reproduce_minimal.sh` uses the same settings (`--steps 5000`, batch 32 in config) but **one seed** (SEED=42), and its header says it has "Not run end to end since this script was rewritten (2026-10-23)". The paper's seeds are 42–45. |
| Organizer falsification | "At 86M the random-error aggregate share is not above 50% by more than the seed SD …, or it is not clearly above the coherent-condition share; or the coherent share is clearly above 50" |
| Pre-registered comparison | 4 seeds × {j1 random, j2 coherent}; report the mean, the population SD (to match the paper), the per-seed bootstrap CIs, and `equal_length_share_mean` for j2 (the eval script already outputs it) |

**Raw-material check already done:** the authors' released per-run outputs
(`results_cluster/results/denoise2_*_large_seed4{2..5}/mass_*.json`) recompute to exactly
**59.0 ± 0.8** (seeds: 59.6, 58.4, 58.1, 59.9) and **48.8 ± 0.4**, with length-matched **49.3**. So
the table matches the authors' logs, and only the training can still disagree. The weights were
deleted, so their checkpoints can't be re-scored.

**[you]**
- Include the 3.5M/12M/26M sizes (cheap: 12 more small runs)? They are in the organizer claim
  text, not just the main contrast.
- What tolerance per number counts as "verified"? Within 1 paper SD? Within the per-seed CI?

### 2.3 CFGRL (2505.23458): OGBench GCBC, Table 3 of arXiv v1

| Item | Value |
|---|---|
| Claim | pointmaze-giant: CFGRL (w=3) 30 ± 10 vs flow GCBC 4 ± 2 vs Gaussian GCBC 2 ± 2; humanoidmaze-medium: CFGRL 19 ± 6 vs flow GCBC 8 ± 3 |
| Metric | success rate (%), ± = std over **8 seeds** |
| Paper hyperparameters (v1 Table 8) | lr 3e-4, Adam, **1M steps**, batch 1024, MLP 4×512, GELU, 16 flow steps, w=3 |
| Repo defaults (`agents/cfgrl.py`, `gcfbc.py`, `gcbc.py`) | Identical to Table 8. Flow GCBC = `gcfbc.py`; Gaussian GCBC = `gcbc.py` |
| **Eval-protocol gap** | The paper doesn't state its evaluation protocol. The OGBench paper (which CFGRL follows) uses **5 goals × 50 rollouts at each of 800K/900K/1M, averaged (750 episodes)**. The repo default is `eval_episodes=15`, evaluated at 500K and 1M only. |
| Organizer falsification | "On pointmaze-giant-navigate with 8 seeds, CFGRL at w = 3 does not exceed flow GCBC by more than the seed std (e.g. CFGRL mean below ~15% while flow GCBC stays near 4%), or on humanoidmaze-medium-navigate CFGRL is not above flow GCBC." |
| Pre-registered comparison | Per-seed final success; mean ± std over 8 seeds; Welch t-test CFGRL vs flow GCBC per task |

**[you]**
- Eval protocol: the OGBench protocol (750 episodes; ~10× the eval cost) or the repo default
  (75 episodes, final checkpoint)? Under the repo default, eval noise adds to the seed std.
- Whether to run humanoidmaze at all; it depends on the cost measurement in §3.

### 2.4 DP-LoRA (2510.01137): QNLI, RoBERTa-base

| Item | Value |
|---|---|
| Claim | val acc baseline → denoiser: 50.3 ± 2.3 → 78.2 ± 1.3 (step 200); 80.7 ± 0.9 → 84.4 ± 0.3 (step 400) |
| Metric | Accuracy; ± = **95 % t-CI half-width** over 5 runs (`x̄ ± t₀.₉₇₅,₄·s/√5`) |
| Paper settings (App. "Experimental details") | logical batch 2000, lr 5e-4, C=10, wd 0.01, 400 steps, ε=6.7, δ=1e-5, κ=1.02, LoRA r=16 α=16 on query/key/value/intermediate.dense/output.dense, one L40S |
| Repo (`glue/train.py` + `scripts/table1_glue.sh`) | Identical: lr 5e-4, C 10, AdamW wd 0.01, r16/α16, same targets, κ 1.02, 400 steps, eval every 50 steps, seeds 42–46. QNLI-base runs as physical batch 250 × gas 8. |
| Known deviations needed locally | physical 50 × gas 40 (same logical batch, same DP maths); eval loader uses batch 2000 and spikes to ~10 GB. |
| Organizer falsification | "denoised run's mean accuracy at step 400 is not above the DP-LoRA mean, or the 95% CIs overlap. At step 200, the denoised run fails to beat DP-LoRA by a margin outside the CIs." |
| Pre-registered comparison | 5 seeds × 2 methods; t-CI per arm at steps 200 and 400; Welch t-test as a secondary check |

A reading worth stating in the verdict: the step-200 baseline of 50.3 is the QNLI majority class.
The step-200 contrast mostly tests "has the baseline started learning yet", which is a speed-up
claim. The paper says it targets convergence speed (§5).

**[you]**
- Local (~20 h) or HF Jobs `l40sx1` ($1.80/h, the paper's GPU, physical batch 250 as written)?

---

## 3. Unknowns to settle, each with the smallest experiment that would settle it

| Unknown | Smallest settling experiment | Cost | What independently confirms it |
|---|---|---|---|
| **Humanoidmaze cost** | Download `humanoidmaze-medium-navigate-v0`; run CFGRL for 20K steps (measures steps/s), then 1 goal × 3 episodes (measures s/episode, at 2000-step episodes). Extrapolate to 1M steps plus the chosen eval protocol | ~20 min of GPU time | Measured wall clock and `nvidia-smi` peak, logged |
| **Pointmaze eval cost under the OGBench protocol** | Already measured: 4.9 s per episode ⇒ 750 episodes ≈ 61 min per run (vs ~6 min with the repo default) | 0 | — |
| **DP-LoRA actually learns** | One baseline run to step 100 with the real σ = 0.6665. Accuracy should leave the 49.5 % majority class (the paper's step-200 baseline is 50.3, so step 100 may still sit there; run the denoiser arm too, since it should be ~70 % by step 200). The cheapest discriminating version: the **denoiser arm, 200 steps, 1 seed** (~50 min locally) | ~1 h of local GPU time | Accuracy near the paper's 78.2 ± 1.3 at step 200 |
| **DP-LoRA cloud speed** | `hf jobs run --flavor l40sx1` with 20 steps, physical batch 250; read s/step | < $1 | Job logs |
| **Which CFGRL command matches the paper** | Already resolved by reading the code: `main.py --agent=agents/cfgrl.py` (w=3 default) / `gcfbc.py` / `gcbc.py`, `--env_name=<task>-oraclerep-v0`, defaults = Table 8. The remaining question is the eval protocol (§2.3), which is your call | 0 | — |
| **Truth-compression minimal script runs end to end** | Run it once at `--steps 300` | ~15 min | Exit 0 plus checksum lines |
| **KGO on a clean machine** | See §5 (the dry run) | < $1 | — |
| **Slot 5** | Gambling: accept the Llama/Gemma licences, then compute fixed/variable bankruptcy from the **authors' released game logs** (`llm-addiction-research/llm-addiction`); no GPU. Sensory: no cheap pilot is informative (0.6B showed no effect, and the claim is 32B only). | Gambling: 0 GPU | Our recomputed table matches (or doesn't match) Table 17 from the authors' raw logs |

---

## 4. Compute plan

### GPU-hour budget (3080, from measured smoke-test rates)

| Paper | Runs | Per run | Total | Notes |
|---|---|---|---|---|
| KGO | 4 H × 5 seeds | ~23 min per seed (all 4 H) | **~2 h** | Less with a smaller H=720 test batch |
| Truth compression | 2 × 4 seeds (86M) | ~30 min train + eval | **~4–5 h** | +~1 h if the smaller sizes are included |
| CFGRL pointmaze | 3 methods × 8 seeds | 40 min (repo eval) / ~1.5 h (OGBench eval) | **16 h / 36 h** | 3.4 GB each, so 2 can run concurrently; eval is CPU-bound |
| CFGRL humanoidmaze | 2 methods × 8 seeds | measured: ~1.3 h (repo eval) / ~3.2 h (OGBench eval) | **~21 h / ~51 h** | See §7 |
| DP-LoRA | 2 methods × 5 seeds | measured: ~2.9 h | **~29 h** | Or cloud |
| **Total local** | | | **~72–125 h** (repo eval vs OGBench eval) | The available window is ~330 h (14 days × 24 h) |

The GPU alone is not the binding constraint if runs are queued back to back. What can blow the
budget is CFGRL's eval protocol × humanoidmaze, plus human attention for checking and writing five
Spaces.

### Queue mechanism (proposal)

- One `flock /tmp/gpu.lock` wrapper (as in the smoke tests), plus a plain job file of commands run by
  `task-spooler` (`tsp`, `apt install task-spooler`) with 2 slots, so 2 small CFGRL jobs run in
  parallel while big jobs take the whole GPU. Every job writes its own log file. Failed runs stay in
  the log directory, because the rules require them.
- Suggested order: KGO (shortest, and it is the dry run) → truth compression → DP-LoRA (or cloud)
  → CFGRL pointmaze → humanoidmaze (if chosen) → slot 5.

### Cloud (HF Jobs, prices from `hf jobs hardware`, 2026-11-26)

| Use | Flavor | $/h | Estimate |
|---|---|---|---|
| Fresh-clone checks (KGO H=96 smoke) | `a10g-small` | 1.00 | < $1 each |
| DP-LoRA, the paper's GPU | `l40sx1` | 1.80 | 10 runs × ~0.5–1 h (unmeasured) ≈ **$9–18** |
| Gambling rerun, if chosen (bf16 8–9B) | `a10g-large` / `l40sx1` | 1.50 / 1.80 | a few $ per model with batched vLLM; needs a rewritten driver |
| Sensory, if chosen (Qwen3-32B) | `a100-large` | 2.50 | ~6–7 h ≈ **$15–18** |

Update 2026-11-28: the expected HF credit is **$10** (the user registered after the first 1000), plus up to $20 of
the user's own money (decision 7). $10 covers the KGO other-machine check and a reduced gambling rerun; sensory
or cloud DP-LoRA would need the user's money as well.
**[you]**: the cloud budget ceiling, and whether to spend your own money beyond the credits.

---

## 5. Submission dry run on KGO

Goal: walk the full submission path once, on the cheapest paper, before it matters.

| Step | Do before Nov 30? | Content |
|---|---|---|
| a. Freeze the env | **Yes** | Pin `repos/KGO` at `010abf7`. Turn the `smoke/kenv.sh` CUDA/gcc setup into a script or Dockerfile (the nvcc 12.8 + gcc 13 requirement is the fragile part). Write `uv.lock` / `requirements.lock` |
| b. End-to-end script | **Yes** | `run.sh`: clone at the commit → install → download data → `runner.sh etth2 {96..720} {0..4}` → `collect.py` → `results.json` + a markdown table of ours vs the paper |
| c. Fresh-clone rerun elsewhere | **Yes** | `hf jobs run --flavor a10g-small` with a CUDA-devel image, H=96 seed 0 only; the CRPS must match the local 0.1339 |
| d. Logs | Yes | stdout/stderr per run under `logs/`, including failures |
| e. Personal-data scrub | **Yes** | A regex pass over logs and traces for: home paths (`/home/<user>`, `/mnt/c/Users/<name>`), the git email, HF/API tokens, hostnames. Test it on the current pi session files; they contain the username, the Windows user name and the email (checked with grep) |
| f. Trace export | **Yes** | Trace = pi session JSONL from `~/.pi/agent/sessions/<project>/`. Scrub it, then `hf upload` to a private dataset first; make it public at submission |
| g. Space | Build the skeleton now (private); fill and publish after the real run | README with: claim, paper's number, ours, verdict + reason, scale notes, the hardware used |
| h. Verdict | No (needs the real 5-seed run, per §1 Q1) | — |

**Independent check:** the HF Job (step c) reproducing the local number from the Space's script
alone. Later: the organizers' re-run.

---

## 6. Independent confirmation for each item

| Item | Confirmed by (not you, not me) |
|---|---|
| Rules | Written organizer answer |
| Claim scope | Organizer dataset row (quoted above) + the paper's LaTeX table |
| Config fidelity | The paper's appendix table vs the repo default, line by line (done above for all 4) |
| Table ↔ authors' logs | Truth compression: done, matches exactly. Gambling: the authors' dataset (needs a token) |
| Result | Organizer falsification criterion fixed before running; seed statistics (t-CI, Welch) |
| Reproducibility | Fresh-clone HF Job rerun; later, the judges' re-run |
| Personal-data removal | The scrubber's grep finds zero hits on the final artifacts |

## 7. Results of the pre-start checks (2026-11-26)

Scripts: `prep/queue.sh`, `prep/truth_min300.sh`, `prep/kgo_fresh.sh`. Logs: `prep/logs/`.

| Check | Result |
|---|---|
| **Humanoidmaze cost** | Training at ~345 steps/s, so 1M steps ≈ 48 min. Eval ≈ **11.5 s per episode** (2000-step episodes), so 750 episodes (OGBench protocol) ≈ 2.4 h and 150 episodes (repo default, 2 evals × 75) ≈ 29 min. Per run: ~3.2 h vs ~1.3 h. Eval is mostly CPU, and 2–3 runs fit on the GPU at once (~3.4 GB each). |
| **DP-LoRA learns; step-200 number** | Denoiser arm, seed 42, real σ = 0.6665 (constant lr, so this equals the first half of a 400-step run). Accuracy at steps 50/100/150/200: 56.8 / 60.0 / 61.6 / **78.2 %**; the paper reports 78.2 ± 1.3. One seed, one arm, so it is a sanity check, not a verdict. It ran at ~21 s per step (slower than the 14.7 s smoke estimate), so a 400-step run is ~2.9 h including evals, and 10 runs ≈ 29 h. |
| **Truth-compression minimal script** | Runs end to end (at 300 steps; the numbers are meaningless at that length). Both corpus checksums are OK. ~0.36 s per step, so 5000 steps ≈ 30 min, as estimated. My first attempt failed because a copied script `cd`'d to the wrong directory; that was our mistake, not an upstream bug. |
| **KGO fresh-clone dry run** | `spaces/kgo/run.sh` in a new directory, with a new venv, a new micromamba CUDA toolchain and an empty kernel cache. H=96 seed 0 gives test CRPS **0.1339330478**, bit-identical to the original smoke run. The first attempt failed only because WSL's `/tmp` (a 7.8 GB tmpfs) was full; the dry run now uses `$HOME`. |
| **Personal-data scrub** | `tools/scrub.py` made 1,950 replacements across the 4 pi session files; afterwards, grepping for the username, the Windows user, the email local part and the hostname finds nothing. Extra terms go in the gitignored `.scrub_terms`. |

Still to do from §5: the KGO check on a different machine (Colab units expired, so HF Jobs `a10g-small` once credits arrive; the Colab notebook stays as an option,
~2 units), and a trace-upload test to a private HF dataset.

## 8. Open decisions (all yours)

1. ~~Start claim-scale runs before Nov 30 or not.~~ **Decided 2026-11-26: no (option A).** No
   claim-scale runs before Nov 30; the HF and Discord threads are inactive, so we won't wait for an
   answer. Prep work that isn't a claim-scale run (the other-machine check, the Space skeleton) is fine.
2. ~~KGO: rerun K2VAE? Change the H=720 `test_batch_size`?~~ **Decided 2026-11-26:**
   (a) K2VAE rerun is an optional extra after the main KGO runs: first a time-boxed (1–2 h) test that
   `decisionintelligence/K2VAE` installs and runs on ETTh2 under the same setup; if so, run it fully,
   otherwise record that. The core verdict uses the published K2VAE numbers.
   (b) Keep the default H=720 `test_batch_size`. Lower it only if a run hits OOM, and disclose it.
3. ~~Truth compression: include the 3.5M–26M sizes? Verification tolerance?~~ **Decided 2026-11-26:**
   (a) Include 3.5M/12M/26M (j1, 4 seeds each).
   (b) Verdict = the organizer claim checks, made precise: random mean − 50 > seed SD; the 95% Welch
   t-CI of (random − coherent) is entirely above 0; the 95% t-CI of the coherent mean is not entirely
   above 50. All pass → verified; any fails → falsified. Separately, each number is reported against
   a band of ±2× the paper's SD (reasoning: a 4-vs-4 seed difference alone gives ~±1.4× SD at 95%;
   the extra allows for population SD, 4-seed SD uncertainty and hardware; the authors' script
   says ±1.5 points for one seed), plus the 95% Welch CI of (ours − theirs) from the authors'
   per-seed values. Per-seed logs exist for all sizes and both conditions
   (`results_cluster/results/denoise2_{j1,j2}_{tiny,small,medium,large}_seed4{2..5}`).
4. ~~CFGRL: OGBench eval protocol vs the repo default; humanoidmaze yes/no.~~ **Decided 2026-11-26:**
   (a) OGBench protocol (5 goals × 50 rollouts at 800K/900K/1M, averaged), disclosed as our choice
   since the paper is silent; via CLI flags if possible, else a separate eval script that loads the
   repo's checkpoints (no upstream edits).
   (b) Run humanoidmaze, locally (cloud ≈ $50 > HF credits). First thing to cut if time is short.
5. ~~DP-LoRA: local vs cloud.~~ **Decided 2026-11-26: local** (physical batch 50 × 40 accumulation,
   disclosed). Switch to cloud only if eval OOMs.
6. ~~Slot 5: gambling vs sensory vs none.~~ **Decided 2026-11-29: Gambling, if time allows** (lowest
   priority after the four queued papers). Stage 1, the CPU audit of the released logs, is done. A
   reduced rerun would be cloud work outside the local queue. Sensory is dropped (~$22–26 measured).
   Options discussed: gambling in stages (authors' logs recompute, then a reduced Llama-8B HF Jobs
   rerun if credits arrive); sensory (~$15–18 A100, likely inconclusive); none.
7. ~~Cloud budget ceiling. Hours per day you can give.~~ **Decided 2026-11-26:** up to **$20 of the
   user's own money** beyond the free credits, for fallbacks. User time: **~2–3 h/day** (conservative),
   with some days unavailable but no multi-day absences.
   Working setup: the 3080 desktop runs the GPU queue; the user also works from a laptop (Orca + repo
   access, no GPU). Agent sessions are local to each machine, so **the repo is the only shared memory**:
   commit and push state (AGENTS.md, PREP_PLAN.md, logs) at the end of every session. Agent traces for
   submission must be collected from both machines. The desktop must stay awake during queued runs
   (disable Windows sleep and auto-restart for updates).
