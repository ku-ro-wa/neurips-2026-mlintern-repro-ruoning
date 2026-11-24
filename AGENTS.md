# NeurIPS 2026 ML Intern reproduction hackathon: shared context

Shared memory for agent sessions. Read it at the start; update **Current state** and **Session log**
before ending a session that changed decisions, files or plans.

## Goal

Hugging Face hackathon ([org page](https://huggingface.co/Neurips-2026-MLIntern-Repro)): pick up
to 5 claims from the claim list
([dataset](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers)), reproduce each
claim, and give a verdict: verified / falsified / inconclusive. Each reproduction then qualifies for
award entries (RL env, workflow app, explainer, best falsification, open artifact).

- Registration closes **Nov 29, 2026** (user has *not* registered yet); hackathon runs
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
- There is no `python` on PATH: use `uv run <script>` / `uv run python -c ...`.
- Read arXiv IDs as strings (`dtype={"arxiv_id": str}`), otherwise `2611.04760` becomes `2611.0476`.
- No `HF_TOKEN` set (fine for now; the user will create one if Hub usage grows).
- Git: repo-local identity `ku-ro-wa <kurowa.jp@gmail.com>`; remote is the **private**
  repo `github.com/ku-ro-wa/neurips-2026-mlintern-repro-ruoning`.

## Files

- `preprocess.py` writes `cands.csv` (the 505 non-"harder" claims, a few columns).
- `triage.py` writes `triage.csv`: heuristic scores (compute/code/data/crisp) plus code links for
  all 505 claims. Fetched metadata is cached in `.cache/` (gitignored).
- `SHORTLIST.md` is the **single source of truth** for candidate papers, tiers and the draft pick.
- Data sources: Papers with Code API `https://paperswithcode.co/api/v1/papers/{arxiv_id}` and
  `.../papers/{internal_id}/repositories`; arXiv API `export.arxiv.org/api/query?id_list=...`.

## Current state

- Shortlist done, including the repo checks and the scan of claims with no code link (see
  `SHORTLIST.md`). The user is reviewing the draft pick; nothing is final and nothing has been run.
- Next: once the picks are confirmed, read each claimed table, then smoke-run each repo on the 3080.

## Session log

Newest first, one line each.

- 2026-11-24: Re-ranked for interests (see SHORTLIST "Interest-matched shortlist"); new draft
  pick: CoT OOD, truth-compression, LLM gambling, KGO forecasting, LoRA learning rate.
- 2026-11-24: Checked the shortlisted repos (GitHub API) and searched GitHub for code for the 21 best
  claims with no code link; added Tier 1b / needs-reimplementation; swapped DPSMC for
  Kronecker-Cayley in the draft pick.
- 2026-11-24: Ran preprocess, built `triage.py`/`triage.csv`, wrote `SHORTLIST.md`, created the
  private GitHub repo, added this file.
