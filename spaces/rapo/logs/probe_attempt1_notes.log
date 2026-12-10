# RaPO (2605.09640) 2-task H100 probe: attempt 1 (2026-12-08), FAILED (VM lost mid-Task-1)

VM `59202d16-9fcc-4cf3-89e3-6c1f87c1fbb1` (rapo-probe, 1xH100, 8 vCPU, 48 GiB, pytorch:2.15.0-cuda13.2 image).
Running 15:20:46Z to deleted ~15:57Z (~36 min, ~$2.75). Lor balance after deletion: $81.99 (also reflects the
concurrently running ADAS VM).

## What worked (script `prep/rapo/run_probe_h100.sh`)
- Clone LMMMEng/RaPO @ b6f76fe, uv Python 3.11.18 venv: torch 2.6.0+cu124, prebuilt flash-attn wheel
  `flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl` (no compile), vllm 0.8.1,
  transformers 4.56.2, ray 2.46.0.
- Env install: ~3 min cold (first attempt, mostly downloads); 32 s warm.
- ImageNet-R from the Berkeley mirror + `create_image_cls_cil_dataset.py --dataset inr --copy-mode symlink`:
  41 s (download + untar + build). Verified train_5shots=1000, test=6000.
- Qwen2-VL-2B-Instruct snapshot download: ~10 s.

## Dependency fixes needed (upstream requirements.txt resolved on 2026-12-08)
1. `vllm==0.8.1` pins `xgrammar==0.1.16`, which was removed from PyPI (0.1.14-0.1.16 gone). Override to 0.1.17
   (only used by guided decoding, which RaPO doesn't use).
2. Latest pyarrow 26.0.1 needs numpy>=2 at import time, but vllm 0.8.1 pins numpy 1.26.4. Pin `pyarrow==20.0.0`.
3. omegaconf 2.4.0 rejects verl's `logger: Tuple[str] = ("console","wandb")` (TupleConfig length mismatch). Pin
   `omegaconf==2.3.0`.
4. uv venvs ship without setuptools; vLLM's model-registry subprocess (triton) imports it. Install `setuptools<80`.
All four are applied via `uv pip install --override` in the script (no upstream code edits).

## Upstream code note
- `examples/baselines/img_cls_cil/image_cls_cil.py` is library-only (its `main()` raises). There is no separate
  "sequential GRPO" launcher, so the GRPO arm must reuse `image_cls_cil_rapo` with a cfg JSON that disables
  `ctan.enable` and `retention_reward.enable` (the anchor model is still loaded). The task count is capped via
  `prep/rapo/limit_tasks.py` (monkeypatches `_chunk_classes`).

## What happened
- Task 1 training started (~15:30Z). GPU at ~50 GB used, 67% util. Observed per-micro-phase timings:
  compute-log-probs and update ~7-24 s per mini-batch (with early steps slower).
- ~15:42Z: `lor vm exec` returned "sandbox disconnected", then the VM went to VM_STATE_WAITING
  ("Waiting for the Lor runtime on the VM to connect") and stayed there for more than 12 min. Lor's docs say to
  "ask for more memory when the VM restarts or stops answering after heavy work", so the most likely cause is
  host-RAM exhaustion at 48 GiB: the ref model is FSDP CPU-offloaded, and the Ray object store, vLLM and dataloader
  workers all use host memory. It was not confirmed (no logs could be retrieved).
- The VM was deleted per the blocker rule. On-VM logs were lost; no `[Task 1 Finished]` was reached.

## Recommendation for attempt 2
- `--memory-gib 96` (+$0.38/h, ~$4.90/h total) and/or cap Ray's object store (`RAY_OBJECT_STORE_MEMORY` / ray.init
  arg isn't exposed; the env var `RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION=0.1` should work, untested).
- Copy logs back every ~5 min during the run (`lor vm cp`) so a VM loss doesn't lose them.
