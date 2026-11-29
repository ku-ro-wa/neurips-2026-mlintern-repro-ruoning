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
  and **$10 for everyone after**. The user registered after the first 1000, so plan on **HF $10
  only**: the budget is HF $10 + own money (up to $20) + local GPU. Modal needs a card on file; claim links are sent after registration closes.
- Awards (7, criteria still TBD): Best Reproduction on Modal ($5,000 Modal credits; needs experiments run
  on Modal), RL env ($1k Maritime LLM; Harbor/OpenEnv), workflow app, explainer, falsification
  ($1k Lor), open artifact, community choice (new; $1k Modal). Each entry must build on a reproduced paper.

## In flight

Work that is running or half-done right now. Overwrite this at the end of each session.
For each item: the machine, what it is, its start time, its log path, its expected end, and the
next action.

- **Desktop: claim-scale queue** (`queue/run.sh`, tmux session `queue`), started just after local
  midnight on Nov 30 (UTC+8). 91 jobs: KGO 20 → truth 21 → DP-LoRA 10 → CFGRL 40 (2 at a time).
  Expected end ~Dec 3–4. Status: `queue/STATUS` on the desktop; from the laptop,
  `git fetch -q origin queue-status && git show origin/queue-status:STATUS` (plus `events_tail.log`).
  Logs: `runs/queue/<id>.<UTC>.log` + `runs/queue/events.log`; results under `runs/<paper>/`.
  After a crash or power cut: `tmux new -s queue 'bash queue/run.sh'` resumes it (finished jobs are skipped,
  the interrupted job restarts). Failed jobs are skipped; `RETRY_FAILED=1` reruns them (after Dec 5).
  Don't edit `queue/jobs.txt` while the queue runs (it is read line by line); appending is OK.
  KGO block finished 18:02Z (all 20 ok). Next action: commit `runs/` periodically.
- **HF Jobs (cloud, both l40sx1, started ~18:52Z Nov 29):** full gambling runs, 3,200 games each:
  `gambling-full-gemma` (id 6b0c71f054072e8b7170d485, timeout 2h) and `gambling-full-llama`
  (6b0c720454072e8b7170d49c, timeout 2.5h). Results upload every 10 min to the private dataset
  `Ruo-ning/gambling-repro-runs` (`<model>/<run_id>/games_*.jsonl`, `summary_*.json`). Next: when done,
  save `hf jobs logs <id>` to `runs/gambling/` and download the results there. The HF credit (~$9) is
  believed to expire Dec 1 (probably 00:00 UTC); spent so far ≈ $0.55 before these two runs.

## Current state

- **KGO results (20/20 runs, `runs/kgo/results.md`):** horizon average 0.1599 vs paper 0.160; every
  horizon within the paper's ± (e.g. H96 0.1338 ± 0.0009 vs 0.134 ± 0.001); both organizer checks
  pass. Other-machine check (HF A10G, Space script from a fresh container,
  `runs/kgo_othermachine/hf_job_a10g.log`): H96 seed 0 CRPS 0.13335 vs 0.13393 on the 3080: not
  bit-identical (different GPU), but the gap is within the seed std. The private Space `Ruo-ning/kgo-repro` holds
  run.sh/collect.py/requirements.lock (`spaces/kgo/hf_job.sh` launches the check).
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
- Next: monitor the queue; write the collect/verdict scripts for truth, DP-LoRA and CFGRL while it runs;
  user may still ask organizers §1 (less urgent now that runs start on Nov 30).

## Session log

Newest first, one line each.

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
