#!/usr/bin/env bash
# Queue job: one KGO (horizon, seed) run through run.sh.
# Usage: bash spaces/kgo/job.sh <horizon> <seed>
# Heavy files (clone, venv, CUDA toolchain, checkpoints) go to $HOME/runs-work/kgo;
# logs, status.json files and results.{json,md} go to runs/kgo in this repo.
set -euo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export WORK="$HOME/runs-work/kgo/work" OUT="$R/runs/kgo"
export TORCH_EXTENSIONS_DIR="$HOME/runs-work/kgo/torch_ext"
HORIZONS="$1" SEEDS="$2" bash "$R/spaces/kgo/run.sh"
