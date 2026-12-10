#!/usr/bin/env bash
# CFGRL (arXiv 2505.23458 v1, Table 3 / v2 Table 2): end-to-end or single-run driver.
#
# Usage:
#   bash run.sh                                                           # all 40 runs + collect.py
#   bash run.sh <pointmaze-giant|humanoidmaze-medium> <cfgrl|gcfbc|gcbc> <seed>   # single run (seeds 0-7)
#
# 1. Train 1M steps with kvfrans/cfgrl main.py defaults (= paper Table 8), eval off, checkpoints every 100K.
# 2. Evaluate 800K/900K/1M checkpoints with OGBench protocol (eval_ckpt.py: 5 goals x 50 episodes x 3 ckpts = 750 eps).
# wandb is stubbed via run_nowandb.py so no API key is required.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "$HERE/../../repos" ]]; then
  ROOT="$(cd "$HERE/../.." && pwd)"
  UP="${UP:-$ROOT/repos/cfgrl}"
  OUT_BASE="${OUT_BASE:-$ROOT/runs/cfgrl}"
  SAVE_BASE="${SAVE_BASE:-$HOME/runs-work/cfgrl}"
else
  UP="${UP:-$HERE/work/cfgrl}"
  OUT_BASE="${OUT_BASE:-$HERE/runs}"
  SAVE_BASE="${SAVE_BASE:-$HERE/work/checkpoints}"
fi
COMMIT="14bd57b53bea27a3951687387520f11fbbe44abb"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

ensure_upstream() {
  if [[ ! -d "$UP/.git" ]]; then
    mkdir -p "$(dirname "$UP")"
    git clone https://github.com/kvfrans/cfgrl.git "$UP"
    git -C "$UP" checkout "$COMMIT"
  fi
  cd "$UP/ogbench"
  [[ "$(git rev-parse HEAD)" == "$COMMIT" ]] || { echo "upstream not at $COMMIT"; exit 1; }
  PY="${PY:-$UP/.venv/bin/python}"
  if [[ ! -x "$PY" ]]; then
    PY="$(command -v python3 || command -v python)"
  fi
  echo "upstream $(git rev-parse HEAD)"
}

run_one() {
  ensure_upstream
  local TASK="$1" METHOD="$2" SEED="$3"
  local ENV="$TASK-navigate-oraclerep-v0"
  local OUT="$OUT_BASE/$TASK/$METHOD/seed$SEED"
  local SAVE="$SAVE_BASE/$TASK/$METHOD/seed$SEED"
  shopt -s nullglob
  local checkpoints=("$SAVE"/cfgrl/claim/sd*/)
  local RUN_DIR
  if [[ "${CFGRL_REUSE_CHECKPOINTS:-0}" == 1 && ${#checkpoints[@]} == 1 ]] &&
      "$PY" - "${checkpoints[0]}" "$ENV" "$METHOD" "$SEED" <<'PY'
import json, pickle, sys
from pathlib import Path
run = Path(sys.argv[1])
try:
    flags = json.loads((run / 'flags.json').read_text())
    if (flags['env_name'], flags['agent']['agent_name'], flags['seed'], flags['train_steps']) != (
        sys.argv[2], sys.argv[3], int(sys.argv[4]), 1_000_000
    ) or not (run / 'train.csv').is_file():
        sys.exit(1)
    for step in (800_000, 900_000, 1_000_000):
        with (run / f'params_{step}.pkl').open('rb') as f:
            pickle.load(f)['agent']
except Exception as exc:
    print(f'Cannot reuse local checkpoints: {exc}', file=sys.stderr)
    sys.exit(1)
PY
  then
    RUN_DIR="${checkpoints[0]}"
    echo "Reusing complete training checkpoints in $RUN_DIR; restarting evaluation"
    mkdir -p "$OUT"
  else
    rm -rf "$SAVE" "$OUT"
    mkdir -p "$SAVE" "$OUT"
    "$PY" "$HERE/run_nowandb.py" --env_name="$ENV" --agent="agents/$METHOD.py" --seed="$SEED" \
        --train_steps=1000000 --log_interval=10000 --eval_interval=100000000 --save_interval=100000 \
        --video_episodes=0 --save_dir="$SAVE" --run_group=claim
    checkpoints=("$SAVE"/cfgrl/claim/sd*/)
    [[ ${#checkpoints[@]} == 1 ]]
    RUN_DIR="${checkpoints[0]}"
  fi
  cp "$RUN_DIR"/flags.json "$RUN_DIR"/train.csv "$OUT/"
  "$PY" "$HERE/eval_ckpt.py" --run_dir "$RUN_DIR" --env_name "$ENV" \
      --agent "agents/$METHOD.py" --seed "$SEED" --out "$OUT/eval_ogbench.json"
}

if [[ $# -eq 0 || "${1:-}" == "all" ]]; then
  for METHOD in cfgrl gcfbc gcbc; do
    for SEED in 0 1 2 3 4 5 6 7; do
      run_one pointmaze-giant "$METHOD" "$SEED"
    done
  done
  for METHOD in cfgrl gcfbc; do
    for SEED in 0 1 2 3 4 5 6 7; do
      run_one humanoidmaze-medium "$METHOD" "$SEED"
    done
  done
  python3 "$HERE/collect.py" "$OUT_BASE" "$OUT_BASE"
else
  run_one "$1" "$2" "$3"
fi
