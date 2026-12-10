#!/usr/bin/env bash
# Finish remaining local 1.5B RSP draws (MATH-500 s3-s4, GSM8K s2-s4) on RTX 3080.
set -euo pipefail

export VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/b2_triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/b2_inductor}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/tmp/b2_vllm}"

echo "=== [1/2] 1.5B MATH-500 seeds 3 4 ==="
uv run --offline prep/b2_rsp/rsp_probe.py \
  --model Qwen/Qwen2.5-Math-1.5B \
  --bench math500 \
  --seeds 3 4 \
  --L 20 \
  --gpu_util 0.5 \
  --skip_existing \
  --out runs/b2_probe \
  2>&1 | tee prep/logs/b2_1.5b_math500_s3_s4.log

echo "=== [2/2] 1.5B GSM8K seeds 2 3 4 ==="
uv run --offline prep/b2_rsp/rsp_probe.py \
  --model Qwen/Qwen2.5-Math-1.5B \
  --bench gsm8k \
  --seeds 2 3 4 \
  --L 20 \
  --gpu_util 0.5 \
  --skip_existing \
  --out runs/b2_probe \
  2>&1 | tee prep/logs/b2_1.5b_gsm8k_s2_s4.log

echo "=== Local 1.5B remaining draws complete ==="
