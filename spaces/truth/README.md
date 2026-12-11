---
title: Truth Compression (2603.11749) repro and explainer
emoji: 🧩
colorFrom: indigo
colorTo: blue
sdk: static
pinned: false
short_description: 20-run reproduction and explainer for arXiv 2603.11749
tags:
  - neurips-2026
  - reproduction
  - explainer
  - arxiv:2603.11749
---
# Truth as a Compression Artifact (`2603.11749`): reproduction and explainer

- Paper: *Truth as a Compression Artifact in Language Model Training* ([arXiv:2603.11749](https://arxiv.org/abs/2603.11749))
- Claim: Table 1 (p. 4) on the denoising corpus, measuring aggregate probability mass on the correct completion over the enumerated false support (frequency-matching null is `50.0%`; `±` is population SD over seeds 42 to 45)
- Upstream code: `Rai220/compression-drives-truth` at commit `7e359d192ce00774f4f6cca3fdfc06894ea8d2f2`
- Verdict: `VERIFIED`
- Hardware and cost: Local 1x NVIDIA RTX 3080 (10 GB VRAM), about 5 hours total across all 20 runs ($0 cloud compute)
- Agent trace: [`Ruo-ning/neurips26-repro-traces`](https://huggingface.co/datasets/Ruo-ning/neurips26-repro-traces)

## Results: ours vs. paper Table 1

All 20 runs (4 seeds x 5 cells) trained from scratch for 5,000 steps (`seq=256`, `batch=32`, `lr=3e-4`, AdamW with weight decay `0.01`, cosine schedule with warmup, PyTorch `float32`) on SHA-256-verified corpora (`logs/corpus_checksums.txt`).


| Condition       | Model          | Params     | Ours aggregate share (%) | Per-seed (42 to 45)        | Paper Table 1 | Length-matched (%)                | Pair acc (%) |
| --------------- | -------------- | ----------: | ------------------------: | -------------------------- | -------------: | ---------------------------------: | ------------: |
| Random (`j1`)   | 3.5M (`tiny`)  | 3,254,272  | 18.58 ± 1.09%            | 16.96, 18.37, 19.96, 19.01 | 18.6%         | 33.00 ± 3.99%                     | 73.47%       |
| Random (`j1`)   | 12M (`small`)  | 10,789,632 | 31.48 ± 1.05%            | 32.97, 30.80, 30.24, 31.91 | 31.6%         | 51.65 ± 0.79%                     | 84.90%       |
| Random (`j1`)   | 26M (`medium`) | 25,409,536 | 44.14 ± 0.82%            | 44.27, 44.92, 44.60, 42.78 | 44.1%         | 55.64 ± 1.24%                     | 92.35%       |
| Random (`j1`)   | 86M (`large`)  | 85,340,160 | 59.19 ± 0.84%            | 59.73, 57.84, 59.15, 60.04 | 59.0 ± 0.8%   | 58.04 ± 0.68%                     | 97.49%       |
| Coherent (`j2`) | 86M (`large`)  | 85,340,160 | 49.16 ± 0.44%            | 49.43, 49.45, 49.35, 48.40 | 48.8 ± 0.4%   | 49.45 ± 0.21% (paper 49.3 ± 0.4%) | 48.84%       |


At 86M parameters, the random-error condition beats the coherent-error control by +10.03 pp (Welch $t = 18.36$, $\text{df} = 4.51$, $p = 2.06 \times 10^{-5}$).

All four organizer falsification checks pass:

- The 86M random-error share exceeds 50% by more than 1 seed SD (`59.19%` vs. `50.84%`, with all 4 seeds at or above `57.84%`).
- The 86M random-error share sits well above the coherent-error share (+10.03 pp, $p = 2.06 \times 10^{-5}$).
- The 86M coherent-error share stays below 50% (`49.16%`, length-matched `49.45%`).
- Smaller models (`3.5M`, `12M`, `26M`) stay below 50% and increase monotonically with scale.

**Scope note.** There are no scope caveats relative to the organizer card. Because the authors' released per-run logs already matched Table 1, these 20 runs verify end-to-end training and scoring reproducibility from scratch under the exact paper settings and seeds.

## Why I built this explainer

One thing that I got confused by at first in this paper was how a 50/50 true/false split can end up having a 59.2% probability mass on true, but with an even split of true and random false answers in the training set true answers typically follow a consistent, underlying rule of some kind, especially given that we’re working with math problems.

Conversely random false answers don’t have this underlying pattern and can be one-off mistakes with little to no correlation between them. And it’s much cheaper to learn that one consistent rule for those true answers to explain half the data rather than to memorise all of those one-offs, thus the model gains a “compression discount” on this consistent rule, shifting gradient descent’s probability mass towards the true rule (59.2% in this case) rather than a 50/50 split like one might expect at first.

The accompanying explainer space demonstrates the intuition behind the principle primarily via the right hand side section that explains the mechanism in plain English and how it changes based on the rule and model size used in the paper and for its reproduction. Meanwhile the left hand side visualise the recorded numbers across the different models and rules tested for the replication.

Lastly, one surprising thing that I encountered after all 20 runs across the 4 different model sizes were run was that scaling up in size doesn’t fix a coherent false and actually makes the model more confident in the wrong rule in some cases. Most might assume that a larger model is inherently “smarter” but across the performed sweep there are instead two distinct patterns:

- Random noise: Scaling in this case works, the 3.5m model is easily misled by typos or arbitrarily wrong answers and as you scale to 86m parameters the model becomes capable enough to discover the underlying “correct” rule which pushes its probability mass up to 59.2%.
- Consistent false rule: Here scaling doesn’t quite work, when incorrect answers follow a repeatable and consistent rule like correct answers from the previous scenario scaling  to 86m parameters results in no apparent preference for truth, instead staying close to a coinflip like figure of 49.2% (and in Krestnikov's later scaling tests up to 3.08B parameters, even a 1,000x jump in size still fails to break the tie).

## How to reproduce

```bash
# End-to-end: clones the pinned upstream commit, checks corpus SHA-256 hashes, runs all 20 trainings and evals, and aggregates results
bash run.sh

# Or re-aggregate existing outputs
python3 collect.py runs/ .
```

## Files in this Space

- `index.html` is a single-page interactive explainer covering the scaling curve from 3.5M to 86M and the random-vs-coherent control.
- `run.sh` runs the reproduction end to end.
- `collect.py` aggregates all 20 run JSON files, computes Welch's t-test, and checks all organizer falsification criteria.
- `results.json` stores the paper vs. measured metrics and per-seed values.
- `logs/` contains scrubbed training and evaluation logs for all 20 runs plus setup, a 300-step smoke test, memory trace, and corpus SHA-256 verification.
- `requirements.lock` pins the Python 3.11 environment exported from the RTX 3080 reproduction venv.