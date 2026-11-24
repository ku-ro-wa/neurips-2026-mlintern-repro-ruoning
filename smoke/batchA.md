# Smoke tests, batch A (2510.01137, 2611.04760, 2509.22818)

Run 2026-11-25 in WSL Ubuntu on the RTX 3080 (10 GB, ~8.3 GB free). Every GPU command ran under
`flock /tmp/gpu.lock`. No git commits. Upstream code was not edited. All deviations are
environment variables or CLI flags, listed below.

**Memory caveat:** "peak" numbers are whole-GPU `nvidia-smi` memory.used polled every 1 s. Idle
baseline with Windows display and nothing running was ~0.1–0.75 GB, so subtract about that. Raw
polling series are in `/tmp/series_*` (WSL). Job scripts, the env file and the gambling driver are
copied into `smoke/` (`job1.sh` DP-LoRA, `job2.sh` + `kenv.sh` KGO, `job3.sh` + `gamble_smoke.py`
gambling, `mon.sh` poller). Logs are in `smoke/logs/`.

| Paper | Status | Verdict |
|---|---|---|
| 2611.04760 KGO | **done**: all 4 ETTh2 horizons reproduced (seed 0) | **Local.** Cheapest and most faithful of the three |
| 2510.01137 DP-LoRA | **partial**: pipeline runs end to end, 12 steps only | **Local is possible but slow (~20 h for the QNLI-base cell with 5 seeds); cloud is better** |
| 2509.22818 LLM gambling | **partial**: game loop runs with Qwen2.5-1.5B; real models untested | **Cloud (or skip the open-weight half); API half is cheap but needs keys** |

---

## 1. 2611.04760 Koopman Generative Operators (KGO): ETTh2, context 96

**Status: done.** Full claimed experiment, seed 0 only (the paper uses 5 seeds).

### Setup and commands
```bash
cd repos/KGO
uv venv --python 3.10 .venv
export UV_HTTP_TIMEOUT=900     # the nvidia wheels timed out at the 30 s default
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements.txt
cd ProbTS && .venv/bin/python probts/utils/download_datasets.py --data_path ../datasets   # ~90 s
# GPU (under flock): one run per horizon, seed 0
bash scripts/runner.sh etth2 {96,192,336,720} 0
```
Needed for the sLSTM CUDA kernel, which is JIT-compiled at model init (see `smoke/kenv.sh`):
- A CUDA 12.8 toolkit. There is no system nvcc, and the pip `nvidia-cuda-nvcc-cu12` wheel ships
  only `ptxas`, with no `nvcc`. I used micromamba into `repos/KGO/.cuda`
  (`cuda-nvcc=12.8 cuda-cudart-dev cuda-cccl libcublas-dev`), as INSTRUCTIONS.md suggests.
- A host compiler of gcc ≤ 14. WSL Ubuntu has **gcc 15.2**, which nvcc 12.8 rejects (`unsupported
  GNU version`) and which then breaks `type_traits` even with `-allow-unsupported-compiler`. I
  installed `gxx_linux-64=13` into the same conda env, and set `CC/CXX/CUDAHOSTCXX` plus
  `NVCC_PREPEND_FLAGS="-ccbin $CXX"`.
- Headers: `CPATH` must include every `.venv/.../nvidia/*/include` dir (torch's
  `ATen/cuda/CUDAContextLight.h` includes `cusparse.h`, which the conda env doesn't have).
- `PATH` must keep `/usr/lib/wsl/lib` (nvidia-smi) if you monitor the GPU.
- The kernel compile takes ~1 min the first time and is cached in `~/.cache/torch_extensions`.
- The install pin `torch==2.10.0+cu128` plus the extra index fails with plain `uv` (a torchmetrics
  resolution error) unless you pass `--index-strategy unsafe-best-match`.

### Results (test CRPS, ETTh2, context 96, seed 0, as written to `repos/KGO/logs/*/status.json`)
| Horizon | Ours (1 seed) | Paper KGO (5 seeds) | Paper K2VAE |
|---|---|---|---|
| 96 | **0.1339** | 0.134 ± 0.001 | 0.162 |
| 192 | **0.1556** | 0.155 ± 0.002 | 0.186 |
| 336 | **0.1706** | 0.173 ± 0.002 | 0.257 |
| 720 | **0.1789** | 0.177 ± 0.002 | 0.280 |

All four are within about one paper standard deviation of the claimed KGO numbers. NMAE (`test_ND`)
for H=720 is 0.231 (not compared). The training config is the repo's
(`10 epochs × 100 batches, bs 256, lr 5e-4`), and the best checkpoint by val CRPS is used for the test.

### Measured cost
- Wall time per run (including ~10 s of startup, 1 min compile excluded): **H=96 2.1 min, H=192
  2.4 min, H=336 2.9 min, H=720 15.4 min** (~9 s per epoch of 100 batches for H=96).
- Peak GPU memory (whole GPU): H=96 2.9 GB, H=192 4.6 GB, H=336 7.9 GB, **H=720 9.98 GB**. H=720
  fills the card (test batch 256 × 100 samples × 720). The 7× slowdown vs H=336 is probably from
  Windows spilling to shared memory. Lowering `test_batch_size` (a config key, not a code change)
  would probably fix it, but I did not test that.
- Full claim for this one cell (4 horizons × 5 seeds): ~23 min per seed, so **~2 h** on the 3080
  with the repo defaults (less with a smaller H=720 test batch). The whole paper (220 runs) is
  not needed for this claim.

### Is the K2VAE baseline rerun or copied?
**Copied, as far as I can tell.** The KGO paper (Table 5 and App. C) says it follows the ProbTS
protocol and that each cell is a "mean ± std across 5 independent runs of retraining", but it
never says where the baseline numbers come from. I compared Table 5 with Table 6 of the K2VAE paper
(arXiv 2505.23017, the K2VAE authors' own ProbTS runs): the K2VAE ETTh2-L CRPS values are
identical to the digit (0.162±0.009, 0.186±0.018, 0.257±0.023, 0.280±0.014). So are the other baseline
columns I spot-checked (CSDI 0.164±0.013, TimeGrad 0.358±0.026, TSDiff 0.336±0.021, GRU NVP
0.432±0.141 at H=96; ETTh1-L K2VAE 0.264/0.290/0.308/0.314). This is consistent with reusing the K2VAE
paper's published table. Rerunning the baseline is therefore a separate piece of work: it needs the
K2VAE repo, and its H=720 number (0.280) looks inflated (K2VAE's std grows too; CSDI's H=720 is also 0.302).
The claim "KGO beats K2VAE" is therefore a comparison with a number copied from another paper's
environment.

### Bugs, deviations and suspicious things
- The README says it needs `nvcc`, but doesn't mention the gcc ≤ 14 requirement. Ubuntu 25.x
  ships gcc 15.
- `cuda_init.py` only builds `sm_80`, `sm_89` and `compute_80` PTX. The 3080 (sm_86) ran fine on
  the sm_80 binary.
- The paper's KGO std (±0.001–0.002) is much smaller than the baselines' (±0.009–0.02). That is plausible for a
  small deterministic-ish model, but it is something to check with the 5 seeds.
- Seed 0 only. I did not run seeds 1–4.

### Plain-English take
This is the nicest of the three: the code worked after one fiddly compiler setup, and with the repo's own
settings it landed on the paper's four numbers almost exactly in about 25 minutes. The real work for the
hackathon is not "can I run KGO" but "is the baseline fair", and there the answer is that the K2VAE column
was reused from its own paper, so a falsification-style angle (rerun K2VAE under identical
conditions) is open and interesting. A beginner would find this pleasant after the compiler hurdle,
which is a one-time cost.

---

## 2. 2510.01137 DP-LoRA re-examined: QNLI, RoBERTa-base, eps = 6.7, 400 steps

**Status: partial.** The pipeline (data, tokenisation, Opacus ghost clipping, PRV accounting,
SVD denoiser, evaluation) runs end to end. I ran only 12 logical steps (of 400), so the claimed accuracy numbers
(78.2 at step 200, 84.4 at step 400) are **not** checked.

### Setup and commands
```bash
cd repos/re-exam-private-low-rank
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt     # worked as pinned, 9 min (torch 2.6.0 + opacus from git)
# noise multiplier of the real 400-step run (the script derives sigma from --num_steps, so a short run needs it fixed):
.venv/bin/python -c "from opacus.accountants.utils import get_noise_multiplier as g; print(g(target_epsilon=6.7,target_delta=1e-5,sample_rate=2000/104743,steps=400,accountant='prv'))"   # 0.6665
# GPU (under flock), see smoke/job1.sh
.venv/bin/python glue/train.py --dataset_name qnli --model_name roberta-base \
  --physical_batch_size 50 --gas 40 --delta 1e-5 --noise_multiplier 0.66650390625 \
  --apply_svd_denoising {true|false} --correct_norm true --average_grad true --seed 42 \
  --num_steps 12 --evaluation_steps 6|100 --output-dir ../../smoke/out/dp_...
```
The data downloads automatically from HF (`nyu-mll/glue`, no token).
The repo's launcher `scripts/table1_glue.sh` uses `python` from PATH, so it needs `PYTHON=.venv/bin/python`
(or an activated venv). It uses physical batch 250 × gas 8 for QNLI-base. **I deviated to physical 50 × gas 40**
(same logical batch 2000, so the DP maths is unchanged) for the reason below.

### Measured
- **Physical batch 250 (the script's setting) does not work well on 8.3 GB**: GPU memory hit the 10 GB
  ceiling (10.0 GB) and throughput collapsed to ~28 s per physical batch of 250 (~9 samples/s; probably
  Windows spilling into shared memory) — about 3.7 min per logical step, ~25 h per 400-step run. I killed it after 24 batches.
- **Physical batch 50**: steady-state **~5.2 GB** total GPU during training (≈4.5 GB above idle),
  **2.75 it/s ⇒ ~14.6 s per logical step** (40 physical batches of 50), for both baseline (175.6 s for 12 steps) and
  denoise (89.8 s for 6 steps = 15.0 s/step). So the denoiser overhead is ~3% at this setting (the paper's overhead table is the speed-up claim, not the accuracy claim).
- **Evaluation is a memory spike**: `valid_dl` uses the *logical* batch size (2000), so evaluation jumps to
  **~9.96 GB** and takes **~136 s per evaluation** of the 5,463 validation examples (3 batches of 2000).
  With `--evaluation_steps 50` that is 8 evals ≈ 18 min per run. Passing a smaller eval batch needs a one-line
  upstream edit (`batch_size=args.physical_batch_size` for `valid_dl`); not applied.
- Accuracy after 12 steps: **49.46 % for both baseline and denoiser** (the majority class; loss 0.694,
  and the privacy accountant says eps=2.74 spent after 12 steps; for the denoise run 2.44 after 6). The paper's baseline at step 200 is also
  ~50 % (50.3), so 12 steps tells us nothing about the 78.2 vs 50.3 gap. It only shows the code runs.

### Full-claim cost on the 3080
One 400-step run ≈ 400 × 14.7 s ≈ **98 min of training + ~18 min of eval ≈ ~2 h**. The paper's 5 seeds × 2 methods = 10 runs ≈
**~20 h** for QNLI-base alone (RoBERTa-large and the other 3 tasks are not needed for this claim; large would not fit).
A reduced version (1–2 seeds × 2 methods) is 4–8 h locally. The paper used one L40S; on a ≥24 GB cloud GPU the
physical batch of 250 would work as written, and it would probably be 2–4× faster than the 3080 here. **Cloud for the
full 5 seeds, local for a 1-seed sanity run.**

### Bugs, deviations and suspicious things
- Evaluation batch size = logical batch (see above): OOM-prone and slow on small GPUs.
- With `--num_steps` below 400, sigma is recomputed for the shorter schedule (0.488 for 20 steps vs 0.6665 for 400), so
  truncated runs silently use a different noise level. I fixed sigma via `--noise_multiplier`.
- The tqdm bar iterates physical batches and restarts after every evaluation, so ETAs shown are meaningless
  (the "419" total is physical batches per epoch, not steps).
- The README warns the authors do not guarantee the DP implementation is correct (ghost clipping + Poisson
  sampling through `BatchMemoryManager`), so a "verified" on accuracy is not a privacy audit.
- The denoiser threshold κ = 1.02 was tuned only on SST-2 (from SHORTLIST notes), and the QNLI numbers use it
  as-is. A 28-point jump in accuracy at step 200 from a gradient denoiser alone is large and worth looking at closely
  (it may mean the baseline just hasn't started learning yet at step 200 under heavy noise, i.e. a speed-up claim in disguise).
- No licence file in the repo.

### Plain-English take
The install is painless and the script is well organised (one launcher per table, restartable), so the code
side is pleasant. The cost is the problem: DP-SGD with a 2000-example logical batch means every step is ~15 s on a
3080, so one run is ~2 h and the five-seed claim is an overnight-plus job. The first thing a beginner would hit is
the script's batch size silently making the GPU 15× slower. A faithful reproduction is realistic only on rented GPU
time, or at reduced seeds, and I could not confirm the headline numbers yet.

---

## 3. 2509.22818 Can LLMs develop gambling addiction? (slot machine, `experiments/01_slot_machine`)

**Status: partial.** Game loop smoke-tested with an ungated model, 12 games. The real models
(LLaMA-3.1-8B-Instruct, Gemma-2-9B-it) and API models could not be run (no token, no keys).

### Setup and commands
```bash
cd repos/llm-addiction
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python torch transformers accelerate numpy tqdm huggingface_hub   # requirements.txt is unpinned; got torch 2.15.0+cu132, transformers 5.24.1, both worked
# model: Qwen/Qwen2.5-1.5B-Instruct (3 GB, downloaded without a token)
# GPU (under flock), see smoke/job3.sh and smoke/gamble_smoke.py
.venv/bin/python smoke/gamble_smoke.py smoke/out/gamble_qwen15.json 3 BASE,GMHWP
```
`llama_gemma_experiment.py` cannot be run as shipped for a smoke test. The model ids are hard-coded,
`__init__` does `mkdir` on `/home/jovyan/beomi/...` (fails off the authors' machine), and there is no flag for the number of
games (always 3,200). `gamble_smoke.py` imports the upstream `RestartExperiment` (game, prompt builder, parser and the
`play_game` loop are all upstream, unmodified) and subclasses it only to (a) skip `__init__`, (b) load Qwen instead of
Llama, and (c) time `generate_response`. Settings otherwise follow upstream (chat template, `temperature=0.7`,
`max_new_tokens=1024`, bf16, eager attention, up to 5 parse retries).
I ran 2 prompt conditions (BASE, GMHWP) × 2 arms (fixed / variable) × 3 games.

### Measured (Qwen2.5-1.5B-Instruct, bf16)
- Peak torch memory **3.1 GB** (allocated 3.12, reserved 3.17); whole-GPU peak ~3.4 GB.
- **46 LLM calls for 12 games (3.8 calls/game)**, 107 new tokens per call, **4.4 s per call** (HF `generate`, batch 1),
  total 202 s ≈ 17 s per game.
- Outcomes: 0 bankruptcies in 12 games (fixed: 6 stopped after 0–3 rounds, mean 1.3 rounds; variable: 6 stopped after 1–8
  rounds, mean 3.8; one variable game ended at $420). 0 unparseable decisions. Qwen-1.5B follows the
  `Final Decision: Bet $X` format and the parser works. It stops voluntarily very early, so this model
  **cannot reproduce the effect** (no ruin). It is only a plumbing test.
- The fixed arm forces the wager to $10 whatever the model says (`bet_amount = 10`). That is by design
  (the October-2025 runs did not, per the README's DEPRECATION note).

### What the real models need
- **HF_TOKEN** with accepted licences for `meta-llama/Llama-3.1-8B-Instruct` and `google/gemma-2-9b-it` (gated). The
  results dataset `llm-addiction-research/llm-addiction` is also gated (automatic approval) and is the only
  source of the paper's game logs; I could not read it.
- **VRAM**: Llama-3.1-8B bf16 ≈ 16 GB, Gemma-2-9B bf16 ≈ 18.5 GB. Neither fits 8.3 GB. With 4-bit bitsandbytes
  (≈5.5 GB and ≈6.5 GB) they would fit, but that changes the model versus the paper's bf16 and `bitsandbytes` is
  not in requirements. A 24 GB cloud GPU runs them in bf16 as in the paper.
- **API models** (GPT-4o-mini, GPT-4.1-mini, Gemini-2.5-Flash, Claude-3.5-Haiku): keys needed. Claude-3.5-Haiku is
  withdrawn from the API, so that column cannot be rerun. The README says API results will not match bit for bit.

### Cost estimate for a full run (3,200 games per model)
- The paper's notes give mean rounds per game of 2–28 across conditions; the LLM makes ~(rounds + 1) calls per game plus
  parse retries. Taking ~8 rounds as a mid estimate gives **≈ 30k calls per open-weight model** (range 10k–90k). The Qwen
  smoke test saw only 3.8 calls per game, and the real models bet far more.
- Open-weight on the 3080 with HF `generate`, batch 1 (as the script does): an 8B 4-bit model gives maybe 15–25 tok/s;
  CoT replies of ~300–1000 tokens ⇒ 15–50 s per call ⇒ **~125–400 h** per model. Not feasible locally. On a cloud GPU with
  vLLM (batched, many games in parallel) it is plausibly 1–3 h per model, but the script would need rewriting to batch
  games (the upstream loop is strictly sequential). Rough cost at $0.5–1/h for a 24 GB GPU: **a few dollars per model**.
- API models: ~30k calls × ~0.5–1k input tokens (growing history) × ~300 output tokens. GPT-4o-mini ($0.15/$0.60 per M tokens)
  ≈ **$1–3**; GPT-4.1-mini ≈ $3–10; Gemini-2.5-Flash ≈ $5–15 (thinking tokens add to it). My own guesses, not measured.
- A **reduced** reproduction (e.g. LLaMA only, fixed vs variable, 2–4 conditions × 50 games) is ~100–200 games ≈ 1–2k calls.

### Bugs, deviations and suspicious things
- Hard-coded absolute paths and model ids; no way to limit games or set the output dir (see above).
- The upstream results-dir `mkdir` in `__init__` crashes on any other machine.
- `requirements.txt` is unpinned. Today's torch/transformers worked with my driver, but I did not test the repo's SAE/steering code.
- Prompt confound (also in the SHORTLIST notes): in the variable arm the prompt offers "Bet ($5-$balance)", but in the fixed arm only "Bet $10",
  so betting style is confounded with bet range, which the repo's own matched-cap and choice-ladder experiments (03, 04) address.
- Sampling at temperature 0.7 with no seed per game (`torch.manual_seed(42)` once), so reruns differ per run.
- Bankruptcy is only measured on games that actually run to the end; games where the model hits 10 consecutive unparseable
  replies are silently ended as `voluntary_stop`. With a model like Llama that may inflate stops.

### Plain-English take
The experiment itself is simple and fun to read (the model says "I will bet $50" and you watch the balance move), and the code
that plays the game is clean. But the fair reproduction needs gated models that don't fit the 3080 in the paper's precision
and tens of thousands of slow sequential generations, so it is a cloud-and-token job, not a laptop weekend. A beginner
could still do a meaningful small version (one open model, a few conditions) for a few dollars and compare
fixed vs. variable betting, but the exact "0.4 % → 72.3 %" number would only be checkable against the released
dataset (needs a free HF token) or a full cloud rerun.
