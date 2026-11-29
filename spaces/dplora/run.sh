#!/usr/bin/env bash
# DP-LoRA with/without SVD denoising (arXiv 2510.01137, Table 1): QNLI, RoBERTa-base.
# Usage: bash run.sh <baseline|denoise> <seed>        # seeds 42-46, as in scripts/table1_glue.sh
#
# Same flags as the authors' scripts/table1_glue.sh (qnli roberta-base: lr 5e-4, C 10, eps 6.7,
# delta 1e-5, 400 steps, eval every 50 steps, sigma from the opacus accountant) except
# **physical batch 50 x 40 accumulation** instead of 250 x 8 (same logical batch 2000) to fit
# 10 GB of VRAM. Outputs (run_summary.json, step_stats.json, validation_stats.json) go to
# runs/dplora/qnli-roberta-base-<method>-seed<seed>/.
set -euo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
UP="${UP:-$R/repos/re-exam-private-low-rank}"
COMMIT="e04e570e17f1f7670b100fc5ae85e9e0d3d5a0d8"
METHOD="$1" SEED="$2"
case "$METHOD" in baseline) DEN=false ;; denoise) DEN=true ;; *) echo "method: baseline|denoise"; exit 2 ;; esac
OUT="$R/runs/dplora/qnli-roberta-base-$METHOD-seed$SEED"
cd "$UP"
[[ "$(git rev-parse HEAD)" == "$COMMIT" ]] || { echo "upstream not at $COMMIT"; exit 1; }
echo "upstream $(git rev-parse HEAD)"
rm -rf "$OUT"   # a rerun after an interruption starts clean
.venv/bin/python glue/train.py --output-dir "$OUT" --device cuda \
    --dataset_name qnli --model_name roberta-base \
    --physical_batch_size 50 --gas 40 --delta 1e-5 \
    --apply_svd_denoising "$DEN" --correct_norm true --average_grad true --seed "$SEED"
