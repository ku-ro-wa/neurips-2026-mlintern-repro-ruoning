#!/usr/bin/env bash
# RaPO (arXiv 2605.09640, Table 1 & Table 8): end-to-end 10-task ImageNet-R reproduction & falsification runner.
#
# Usage:
#   bash run.sh                           # run all 6 paired runs (seeds 1990, 1993, 1996 x {rapo, grpo}) + grpo_kl0_s1993
#   bash run.sh <rapo|grpo|grpo_kl0> <seed>
#
# Runs unmodified LMMMEng/RaPO@b6f76fe on 1x 80GB GPU (H100/H200/A100, >=96 GiB host RAM).
# For sequential GRPO, disables RaPO's 3 components via grpo_cfg.json (matching Appendix A.1).
# For grpo_kl0, also disables KL loss (disable_kl=true, use_kl_loss=false, kl_coef=0.0).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WORK_DIR="${WORK_DIR:-$HERE/work}"
export RAPO_MAX_TASKS="${RAPO_MAX_TASKS:-0}"
export ROLLOUT_GPU_UTIL="${ROLLOUT_GPU_UTIL:-0.55}"

run_arm() {
  local ARM_MODE="$1"
  local SEED="$2"
  export SEEDS="$SEED"
  case "$ARM_MODE" in
    rapo)
      export ARM="rapo"
      unset RAPO_CFG EXTRA_TRAIN_ARGS || true
      ;;
    grpo)
      export ARM="grpo"
      export RAPO_CFG="$HERE/grpo_cfg.json"
      unset EXTRA_TRAIN_ARGS || true
      ;;
    grpo_kl0)
      export ARM="grpo"
      export RAPO_CFG="$HERE/grpo_cfg.json"
      export EXTRA_TRAIN_ARGS="algorithm.disable_kl=true algorithm.use_kl_loss=false algorithm.kl_coef=0.0"
      ;;
    *)
      echo "Unknown arm '$ARM_MODE' (expected rapo | grpo | grpo_kl0)" >&2
      exit 2
      ;;
  esac
  cp -f "$HERE/limit_tasks.py" "$WORK_DIR/limit_tasks.py" 2>/dev/null || { mkdir -p "$WORK_DIR"; cp -f "$HERE/limit_tasks.py" "$WORK_DIR/limit_tasks.py"; }
  bash "$HERE/run_probe_h100.sh"
}

if [[ $# -eq 0 || "${1:-}" == "all" ]]; then
  for SEED in 1990 1993 1996; do
    run_arm rapo "$SEED"
    run_arm grpo "$SEED"
  done
  run_arm grpo_kl0 1993
  python3 "$HERE/falsify_rapo.py"
else
  run_arm "$1" "$2"
fi
