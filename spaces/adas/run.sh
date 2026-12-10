#!/usr/bin/env bash
# ADAS (arXiv 2606.10829, Table 19): end-to-end LLaDA-8B-Base (k=8, bs=1) reproduction runner.
# Clones yusufsahin99/ADAS @ ba936d2, applies documented 1-line kwarg fix in eval_llada.py:479,
# verifies left-padding batching behavior, and runs all 8 arms (4 benchmarks x {Top-k, Top-k+AD}).
#
# Usage:
#   bash run.sh                 # run all 4 benchmarks (8 arms) at exact paper bs=1
#   bash run.sh batch-check     # run left-padding batch-equivalence diagnostic only
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WORK_DIR="${WORK_DIR:-$HERE/work}"

if [[ "${1:-all}" == "batch-check" ]]; then
  python3 "$HERE/check_batch_equiv.py"
else
  bash "$HERE/run_adas_h100.sh"
fi
