#!/usr/bin/env bash
# CFGRL (arXiv 2505.23458 v1, Table 3): one (task, method, seed) run.
# Usage: bash run.sh <pointmaze-giant|humanoidmaze-medium> <cfgrl|gcfbc|gcbc> <seed>   # seeds 0-7
#   cfgrl = CFGRL (w=3, repo default), gcfbc = flow GCBC, gcbc = Gaussian GCBC.
#
# 1. Train 1M steps with the repo's main.py and its default hyperparameters (= paper Table 8), with
#    evaluation off and checkpoints every 100K steps.
# 2. Evaluate the 800K/900K/1M checkpoints with the OGBench protocol (eval_ckpt.py: 5 goals x 50
#    episodes each, mean over the 3 checkpoints = 750 episodes). Our choice; the paper is silent.
# wandb is stubbed (run_nowandb.py) because the repo's setup_wandb needs an API key.
# Outputs (flags.json, train.csv, eval_ogbench.json) go to runs/cfgrl/<task>/<method>/seed<seed>/;
# checkpoints go to $HOME/runs-work/cfgrl.
set -euo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
UP="${UP:-$R/repos/cfgrl}"
COMMIT="14bd57b53bea27a3951687387520f11fbbe44abb"
TASK="$1" METHOD="$2" SEED="$3"
ENV="$TASK-navigate-oraclerep-v0"
OUT="$R/runs/cfgrl/$TASK/$METHOD/seed$SEED"
SAVE="$HOME/runs-work/cfgrl/$TASK/$METHOD/seed$SEED"
export MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
cd "$UP/ogbench"
[[ "$(git rev-parse HEAD)" == "$COMMIT" ]] || { echo "upstream not at $COMMIT"; exit 1; }
echo "upstream $(git rev-parse HEAD)"
PY="$UP/.venv/bin/python"
shopt -s nullglob
checkpoints=("$SAVE"/cfgrl/claim/sd*/)
if [[ "${CFGRL_REUSE_CHECKPOINTS:-0}" == 1 && ${#checkpoints[@]} == 1 ]] &&
    "$PY" - "${checkpoints[0]}" "$ENV" "$METHOD" "$SEED" <<'PY'
import json
import pickle
import sys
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
    RUN_DIR=${checkpoints[0]}
    echo "Reusing complete training checkpoints in $RUN_DIR; restarting evaluation"
    mkdir -p "$OUT"
else
    rm -rf "$SAVE" "$OUT"; mkdir -p "$SAVE" "$OUT"
    "$PY" "$R/spaces/cfgrl/run_nowandb.py" --env_name="$ENV" --agent="agents/$METHOD.py" --seed="$SEED" \
        --train_steps=1000000 --log_interval=10000 --eval_interval=100000000 --save_interval=100000 \
        --video_episodes=0 --save_dir="$SAVE" --run_group=claim
    checkpoints=("$SAVE"/cfgrl/claim/sd*/)
    [[ ${#checkpoints[@]} == 1 ]]
    RUN_DIR=${checkpoints[0]}
fi
cp "$RUN_DIR"/flags.json "$RUN_DIR"/train.csv "$OUT/"

$PY "$R/spaces/cfgrl/eval_ckpt.py" --run_dir "$RUN_DIR" --env_name "$ENV" \
    --agent "agents/$METHOD.py" --seed "$SEED" --out "$OUT/eval_ogbench.json"
