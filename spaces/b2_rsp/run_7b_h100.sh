#!/usr/bin/env bash
# Run B2 (arXiv 2605.11936, Random Soft Prompts) 7B baseline + 5 seeds on 1x H100.
# Copies rsp_probe.py into WORK_DIR beforehand and runs MATH-500 then GSM8K.
set -euo pipefail

WORK_DIR="${WORK_DIR:-$HOME/b2-work}"
OUT_DIR="${OUT_DIR:-$WORK_DIR/out}"
LOG_DIR="${LOG_DIR:-$WORK_DIR/logs}"
mkdir -p "$OUT_DIR" "$LOG_DIR"

echo "=== [0/3] Host & GPU info ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -h

echo "=== [1/3] Ensure uv is installed ==="
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  if ! command -v curl >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq curl ca-certificates
  fi
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv --version

export VLLM_USE_FLASHINFER_SAMPLER=0
export TOKENIZERS_PARALLELISM=false

echo "=== [2/3] Qwen2.5-Math-7B MATH-500 (baseline + 5 RSP seeds) ==="
T0=$(date +%s)
uv run "$WORK_DIR/rsp_probe.py" \
  --model Qwen/Qwen2.5-Math-7B \
  --bench math500 \
  --seeds -1 0 1 2 3 4 \
  --L 20 \
  --gpu_util 0.85 \
  --skip_existing \
  --out "$OUT_DIR" \
  2>&1 | tee "$LOG_DIR/b2_7b_math500.log"
T1=$(date +%s)
echo "=== MATH-500 done in $((T1 - T0))s ==="

echo "=== [3/3] Qwen2.5-Math-7B GSM8K (baseline + 5 RSP seeds) ==="
uv run "$WORK_DIR/rsp_probe.py" \
  --model Qwen/Qwen2.5-Math-7B \
  --bench gsm8k \
  --seeds -1 0 1 2 3 4 \
  --L 20 \
  --gpu_util 0.85 \
  --skip_existing \
  --out "$OUT_DIR" \
  2>&1 | tee "$LOG_DIR/b2_7b_gsm8k.log"
T2=$(date +%s)
echo "=== ALL DONE: MATH-500 $((T1 - T0))s, GSM8K $((T2 - T1))s, total $((T2 - T0))s ==="
ls -lh "$OUT_DIR"
