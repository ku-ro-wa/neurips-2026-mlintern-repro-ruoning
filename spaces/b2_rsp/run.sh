#!/usr/bin/env bash
# B2 RSP (arXiv 2605.11936, Table 2): clean-room end-to-end reproduction of Random Soft Prompts
# on base Qwen2.5-Math-{1.5B, 7B} with mismatched ChatML template (greedy, max 3072 tokens, L=20, 5 seeds).
#
# Usage:
#   bash run.sh             # run all 4 cells (1.5B + 7B x {math500, gsm8k}) + collect.py
#   bash run.sh 1.5b        # run 1.5B cells only (fits 10 GB VRAM, e.g. RTX 3080)
#   bash run.sh 7b          # run 7B cells only (needs >=24 GB VRAM, e.g. H100/A100/L40S)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${OUT:-$HERE/runs_out}"
mkdir -p "$OUT"
MODE="${1:-all}"

run_15b() {
  for BENCH in math500 gsm8k; do
    uv run "$HERE/rsp_probe.py" \
      --model Qwen/Qwen2.5-Math-1.5B --bench "$BENCH" \
      --seeds -1 0 1 2 3 4 --L 20 --gpu-mem 0.85 \
      --out "$OUT/b2_1.5b"
  done
}

run_7b() {
  for BENCH in math500 gsm8k; do
    uv run "$HERE/rsp_probe.py" \
      --model Qwen/Qwen2.5-Math-7B --bench "$BENCH" \
      --seeds -1 0 1 2 3 4 --L 20 --gpu-mem 0.85 \
      --out "$OUT/b2_7b"
  done
}

case "$MODE" in
  1.5b) run_15b ;;
  7b)   run_7b ;;
  all)  run_15b; run_7b ;;
  *)    echo "usage: run.sh [all | 1.5b | 7b]"; exit 2 ;;
esac
