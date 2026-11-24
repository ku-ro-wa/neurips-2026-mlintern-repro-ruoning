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

- Shortlist drafted (see `SHORTLIST.md`); the user is reviewing it. No final picks yet.
- Next: (1) check the repos of shortlisted papers; (2) scan the 345 claims with no detected code link
  for more Tier 1 options.

## Session log

Newest first, one line each.

- 2026-11-24: Ran preprocess, built `triage.py`/`triage.csv`, wrote `SHORTLIST.md`, created the
  private GitHub repo, added this file.
