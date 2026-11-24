# Smoke test, batch B (2602.04998, 2505.23458, 2510.02425)

Machine: WSL Ubuntu, RTX 3080 10 GB (~0.77 GB used at idle). The GPU was shared with another worker, so every GPU
command went through `flock /tmp/gpu.lock` (one slip, noted in section 3). Logs and helper scripts are in `smoke/b1`,
`smoke/b2`, `smoke/b3`. Upstream code was **not edited** in any of the three repos.
Memory numbers are total `nvidia-smi` memory.used polled every 1-2 s, including the ~0.77 GB baseline.

| Paper | Status | Local 3080? | Verdict |
|---|---|---|---|
| 2602.04998 LoRA LR | done (train + vLLM eval ran end to end) | works, ~4 h per full run | reduced local (few runs) or cloud for 3 seeds |
| 2505.23458 CFGRL | done for pointmaze (train + eval ran); humanoidmaze not tried | yes, ~40 min per run | **local, best of the three** |
| 2510.02425 Sensory | partial (WiT, 0.6B, N=160, align ran; AudioCaps blocked) | 0.6B yes; 32B no | small scale inconclusive; the real claim needs an 80 GB cloud GPU |

---

## 1. 2602.04998 LoRA learning rate (`repos/lr-matters-lora/run-lora`): DONE

### Install (`.venv`, python 3.12, torch 2.7.1 cu126, flash-attn wheel already there)
`requirements.txt` has two broken pins, plus two environment problems:
1. `absl==0.0` does not exist -> `absl-py` (unpinned).
2. `numpy==2.4.4` conflicts with `vllm==0.10.1.1` (numba 0.61.2 needs numpy<2.3) -> `numpy<2.3` (got 2.2.6).
   (I also loosened `Fraction==2.2.0` to `Fraction`; probably unnecessary.)
```
grep -v '^absl==' requirements.txt | sed 's/^Fraction==.*/Fraction/; s/^numpy==.*/numpy<2.3/' > /tmp/req_b1.txt; echo absl-py >> /tmp/req_b1.txt
uv pip install -r /tmp/req_b1.txt    # 4 min; vllm 0.10.1.1, deepspeed 0.17.5, transformers 4.56.0, peft 0.17.1 as pinned
```
3. **`import deepspeed` crashes without nvcc** (`MissingCUDAException: CUDA_HOME does not exist`, from an op-builder compat
   check), so the `deepspeed` launcher / `train.py` die. The `nvidia-cuda-nvcc-cu12` wheel has no `nvcc` binary. Workaround:
   a fake `~/fake_cuda/bin/nvcc` shell script that prints `release 12.6, V12.6.85`, plus `export CUDA_HOME=~/fake_cuda`.
   ZeRO-2 needs no custom ops, so training works. vLLM needs none of this.
4. `train.sh` hardcodes `--report_to wandb`: `uv pip install wandb` + `WANDB_MODE=disabled` worked.
5. Data: `hf download --repo-type dataset fxmeng/pissa-dataset --include "metamath/*" --local-dir ./lora-dataset/pissa-dataset`
   (test.json = 1319 GSM8K + 5000 MATH). `Qwen/Qwen3-0.6B-Base` downloads without a token.

### Commands
```
export CUDA_HOME=~/fake_cuda WANDB_MODE=disabled
flock /tmp/gpu.lock bash scripts/train.sh --data ./lora-dataset/pissa-dataset --model Qwen/Qwen3-0.6B-Base --model_abbr qwen-3-0.6b \
  --output_path $PWD/output_smoke/lora2k --task metamath:2000 --peft LoRA --rank 128 --gpus 0 --trial_id 1 --lr 2e-4 --bs 64 --per_bs 4 --output_home ./output_smoke
flock /tmp/gpu.lock bash scripts/test.sh --model Qwen/Qwen3-0.6B-Base --data_path ./lora-dataset/pissa-dataset --model_abbr qwen-3-0.6b \
  --task metamath:2000 --peft LoRA --rank 128 --bs 800 --gpus 0 --output_home ./output_smoke --output_path $PWD/output_smoke/lora2k \
  --temp_path $PWD/output_smoke/tmp_merged --timestamp x
```
(`scripts/qwen/math.sh` loops over 7 methods x 12 LRs x 3 seeds on 4 GPUs, so I called train.sh/test.sh directly with 1 GPU, per_bs 4, grad-accum 16.)

### Results (LoRA r=128, lr 2e-4, 2000 examples = 32 optimizer steps, bs 64, 1 epoch)
- Loss 0.46 -> ~0.19; trains normally.
- vLLM greedy eval on the full test sets: **GSM8K 59.51%, MATH 30.18%, mean 44.85%** (claim for 100k examples: 49.60; a 2k-example number isn't comparable, it just shows the scoring chain works).
- Memory: training peak **~9.98 GB total**, i.e. the whole card, at per_bs 4 x 512 tokens (the PyTorch cache grows to fill it; per_bs 2 would very likely fit in 8.3 GB but I did not test it). vLLM eval (gpu_memory_utilization hard-coded to 0.7): peak ~10.0 GB total; fine when nothing else is on the GPU.
- Speed: first ~5 steps very slow (19-66 s/step; model load/compile, contention, or WDDM paging at ~10 GB, not determined), then **steady ~8.5 s/step (64 samples) = ~7.5 samples/s**. Trainer total 493 s for 32 steps; train wall 11 min incl. ~2 min startup.
- Eval: **21 min wall** (merge, vLLM load, 6319 problems, max 1024 tokens).

### Full-claim cost on the 3080
- One 100k-example run = 1563 steps x ~8.5 s = **~3.7 h train + ~0.35 h eval = ~4.1 h**.
- Reduced claim (LoRA and PiSSA x lr {2e-5, 2e-4}, 1 seed) = 4 runs = **~16.5 h**; 3 seeds = **~50 h**. Too slow locally.
- Options: (a) cloud 4090/A100 (probably 3-4x faster, ~12-17 GPU-hours for 3 seeds, roughly $10-30); (b) local at 20k examples (~45 min train + 20 min eval per run; 4 configs x 3 seeds is about 13 h), reported honestly as reduced scale; (c) evaluate on a subset of MATH.
- **Not tested:** the PiSSA path (`utils/init_pissa.py` SVD init + residual model used by test.sh), higher learning rates. PiSSA's collapse at 2e-4 is the interesting claim and is untested.

### Bugs / suspicious
- Two broken pins, nvcc needed just to import deepspeed, hard-wired wandb.
- Hard-coded `gpu_memory_utilization=0.7` in `utils/gen_vllm_lora/math_code.py`; `test.sh` requires `32 % num_gpus == 0`.
- Harmless SyntaxWarnings from `fraction` and `test_acc.py`.
- The README's example tables (GSM8K ~66, MATH ~33 for LoRA at 2e-4, mean ~49.6) match the claim, so there is a ready reference.

**Verdict: local only for a small reduced version (about 20k examples, 1 seed); cloud for the 3-seed or full-100k claim.** The pipeline is sound.

**Beginner take:** this is a faithful, boring-in-a-good-way reproduction: the scripts are exactly the paper's experiment and you compare against one clean number. The pain is time: each run is about 4 h on your 3080, and setup needed a few hacks (bad version pins, a fake `nvcc`), so budget an evening to set up and then let it run overnight. The "tune the learning rate" lesson is very visible in the results.

---

## 2. 2505.23458 CFGRL (`repos/cfgrl/ogbench`, JAX): DONE for pointmaze; humanoidmaze not tested

### Install (python 3.11 uv venv at `repos/cfgrl/.venv`)
`uv pip install -r requirements.txt` just worked (jax/jaxlib 0.10.2 with CUDA plugin, flax 0.12.8, ogbench 1.2.2, mujoco 4.0.1); 6.5 min. `jax.devices()` gives `[CudaDevice(id=0)]`.
Dataset: `ogbench.download_datasets(['pointmaze-giant-navigate-v0'])`, 20 MB (+2 MB val) into `~/.ogbench/data`. The `-oraclerep-v0` env name works.

**wandb problem (worked around outside the repo):** `utils/log_utils.setup_wandb` passes `wandb.Settings(start_method='thread')`, which current wandb (0.31) rejects (pydantic error). With wandb 0.19.11 it then fails because `setup_wandb(mode='online')` always needs an API key (WANDB_MODE=offline/disabled are overridden). Fix without touching upstream: `smoke/b2/run_nowandb.py`, a wrapper that injects a stub `wandb` module and then runs `main.py`. CSV logs (`train.csv`, `eval.csv`) are still written (in `<save_dir>/cfgrl/<group>/<run>/`).

### Commands
```
export MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
flock /tmp/gpu.lock python ../../../smoke/b2/run_nowandb.py --env_name=pointmaze-giant-navigate-oraclerep-v0 --agent=agents/cfgrl.py \
   --train_steps=3000 --log_interval=500 --eval_interval=3000 --eval_tasks=2 --eval_episodes=5 --video_episodes=0 --save_dir=/tmp/b2exp --run_group=smoke
# flow GCBC baseline (agents/gcfbc.py): same, --train_steps=20000 --eval_tasks=1 --eval_episodes=2
```
CFGRL default config: cfg w=3.0, batch 1024, 4x512 MLP, 16 flow steps; unconditional dropout p=0.1 is hard-coded.

### Results
- Training: **~1.8 ms/step, about 540-570 steps/s** for both CFGRL and flow GCBC (state-based, batch 1024). 3000 steps took ~10 s after ~25 s startup/compile. Loss 1.30 -> 0.99.
- Memory with PREALLOCATE=false: peak **~3.4 GB total** (~2.7 GB above baseline). Without that env var JAX grabs ~75% of the card.
- Eval: **~4.9 s per episode** (1000-step episodes, 16 flow steps per action, MuJoCo on CPU). 2 tasks x 5 episodes took 50 s. After 3000 steps success was 0/2 tasks (expected, far too short to say anything).
- Default flags: 1M train steps, eval only at 500k and 1M, 5 tasks x 15 episodes.

### Full-claim cost on the 3080
- 1M steps is about **30 min** training plus a final eval of 5 x 15 episodes x 4.9 s = **~6 min** (another 6 min per intermediate eval), so **~40 min per run**, far under the paper's "<=4 h on an A5000".
- Pointmaze-giant, CFGRL (w=3) + flow GCBC, 8 seeds = 16 runs, **~11 h**; 3-4 seeds is about 5 h. Two jobs could share the GPU (3.4 GB each), and eval is CPU-bound.
- **Not tested:** humanoidmaze-medium-navigate (bigger dataset, bigger obs/action, longer episodes, slower physics). I expect similar training speed but eval 3-5x slower, plus a larger download. Skipped for time.

### Bugs / suspicious
- wandb incompatibility above; requirements.txt is unpinned (`jax[cuda12] >= 0.4.26`) so I ran jax 0.10.2 / flax 0.12.8, much newer than the authors'. No API breakage seen.
- README quick-start: the comment says pointmaze-giant but the command uses `antmaze-teleport-navigate-oraclerep-v0`; it names agents (`flowgcbc`, `flowiql`, ...) that don't exist. The real files are `agents/{cfgrl,gcfbc,gcbc,hcfgrl,hgcbc,hgcfbc}.py`; "flow GCBC" is `gcfbc.py`.
- No command or hyperparameters given for the Table 2 setting (w=3, 8 seeds, step count); I assumed the defaults (1M steps, cfg=3.0). Check against the paper's appendix.
- Big error bars (30 +/- 10 vs 4 +/- 2): with 3-4 seeds the comparison may still be statistically loose, though a real gap should show.

**Verdict: LOCAL. The cheapest and cleanest of the three.**

**Beginner take:** this one is smooth. The code is short, trains at ~550 steps/s on your card, and uses ~3 GB, so a full 1M-step run is about 40 minutes and 8 seeds fit in under a day. It looks like a very faithful reproduction of the pointmaze claim; the only annoyances are the wandb crash (solved with a wrapper) and a sloppy README about which command gives the paper's numbers. It's also a gentle first taste of RL: there is no environment interaction during training, only supervised learning on a logged dataset.

---

## 3. 2510.02425 Sensory prompts (`repos/sensory`): PARTIAL

### Install (python 3.10 uv venv, pins from `environment.yml`'s pip section minus nvidia-*/triton lines)
```
awk '/- pip:/{f=1;next} f{print $2}' environment.yml | grep -v -E '^nvidia-|^triton' > /tmp/req_b3.txt
uv pip install -r /tmp/req_b3.txt     # 7 min, installs fine
```
- The repo has only a conda `environment.yml`, no requirements.txt (works as pip pins).
- `src/models/loaders.py` does `from BEATs import ...` at import time, so **text-only runs crash without the unilm/BEATs source on PYTHONPATH**. I stubbed it (`smoke/b3/stubs/BEATs.py`, `PYTHONPATH=smoke/b3/stubs`) instead of cloning microsoft/unilm.
- WiT loads from HF `minhuh/prh` revision `wit_1024`, no token. `run_embed.py` has no sample-limit flag, so I wrote `smoke/b3/run_embed_n.py`, which monkeypatches the loader to the first N samples (env `SENS_N`) and seeds torch once.
- **AudioCaps: blocked.** Access must be requested from the AudioCaps website, and it also needs BEATs_iter3.pt and the unilm clone. Not attempted.

### Commands
```
export PYTHONPATH=$PWD/../../smoke/b3/stubs SENS_N=160
python ../../smoke/b3/run_embed_n.py --model facebook/dinov2-base --dataset wit     # SENS_N=1024; 3.6 min incl. download
flock /tmp/gpu.lock python ../../smoke/b3/run_embed_n.py --model Qwen/Qwen3-0.6B --dataset wit --tokensize 128 --prompt imagine
flock /tmp/gpu.lock python run_align.py --run_id wit_imagine --datasets wit
```
**Rule slip:** the DINOv2 embedding run (small, ~3.6 min, under 2 GB) was started *without* flock by mistake. Everything after used the lock.

### Results (Qwen3-0.6B, 128 new tokens, WiT, DINOv2-base, mutual-kNN k=10, "mean over layers" score)
| N (WiT pairs) | plain (no cue) | SEE | HEAR |
|---|---|---|---|
| 24 (pipeline check, meaningless) | 0.508 | 0.542 | 0.517 |
| 160 | 0.211 | 0.218 | 0.221 |

At N=160 chance is about 0.06, so all three are well above chance, but the prompts are within ~0.01 of each other and the order is **SEE ~ HEAR ~ plain; no SEE > plain > HEAR pattern**. That spread is smaller than the likely noise (single seed, sampled generation, k=10 on 160 items). The paper's effect is ~0.02 at 32B on 1024 items (0.137 -> 0.155), so 0.6B at N=160 can't resolve it: **inconclusive**. Files: `smoke/b3/align_n24.csv`, `align_n160.csv`.
- Speed: **~5.4-6 s per generation** (HF `generate`, batch 1, 128 tokens, output_hidden_states); 408 generations took 41 min. Full WiT at 1024 x 3 prompts = 3072 generations is **~4.6-5 h even for the 0.6B model** (Python/launch-bound, not GPU-bound).
- Memory (0.6B, bf16): **~2.2 GB total** (~1.4 GB above baseline). A 9.9 GB reading during my first timing run came from another job, not this one.
- `run_align.py` takes seconds.

### Estimate for 32B (not run)
- bf16 weights are 64 GB, so **one 80 GB GPU (A100/H100 80GB)**, or 2 x 48 GB with `device_map="auto"`. At ~6-8 s per generation, 3072 generations take **~6-7 h** on one A100/H100, about **$10-20** at typical hobby cloud rates. Stored hidden states are small.
- **4-bit 14B as the scaled-down claim:** 14.8B params at 4-bit is ~7.5-8 GB of weights, which does **not** reliably fit in the ~8.3 GB free on the 3080 once activations and KV are added. The repo also has no quantization option (`base.py` uses `torch_dtype="auto", device_map="auto"`, and bitsandbytes isn't in the env), so you'd edit the loader, and 4-bit changes the hidden states being compared. 14B in 4-bit on a 24 GB cloud GPU is reasonable. Locally, a better scaled-down test is a size sweep 0.6B/1.7B/(4B in 4-bit) at the full N=1024, about 5 h per small model. The paper says 4B-14B show the SEE/HEAR split, so 14B on cloud would be the first size where it is expected to be visible.

### Bugs / suspicious
- Hard BEATs import; no sample-limit flag; **generation is sampled** (Qwen3 default do_sample=True, temp 0.6) and unseeded in the repo, so results are not deterministic.
- `enable_thinking=True` is hard-coded, so much of the 128 tokens is the `<think>` preamble ("Okay, so I need to imagine..."); the cue only affects the framing. Check against the paper's method text.
- `run_align.py` aligns on the keys present on both sides: a partial run silently scores a subset. `pymp` isn't installed (warning only).
- Figure-only claim (Fig. 3a), so "verified" has to be judged from relative ordering and approximate values.

**Verdict: CLOUD for the actual claim (32B, 80 GB GPU, ~6-7 h). Locally you can only run a small-model sweep, and 0.6B at N=160 showed no effect. Skip unless you want the cloud run or the scaling-sweep angle.**

**Beginner take:** the code is small and readable, and the pipeline ran end to end with a tiny model, but this is the least faithful and least pleasant of the three on your hardware. The claimed effect is tiny (0.137 vs 0.155) and needs a 32B model that doesn't fit, while at 0.6B I saw no sign of it. Even the small model is slow (5 s per sample, ~5 h for the full set) because the code generates one text at a time. AudioCaps needs an access request, so the audio half is blocked for now.
