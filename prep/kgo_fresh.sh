#!/bin/bash
# Local fresh-clone test of spaces/kgo/run.sh: new work dir, new venv, new toolchain, new kernel cache.
R=~/projects/neurips-2026-mlintern-repro-ruoning
export WORK=$HOME/kgo_fresh/work OUT=$HOME/kgo_fresh/results TORCH_EXTENSIONS_DIR=$HOME/kgo_fresh/torch_ext
export PATH=/usr/lib/wsl/lib:$HOME/.local/bin:/usr/bin:/bin   # no leftover venvs/toolchains on PATH
echo "[$(date -Is)] setup"
HORIZONS=" " bash $R/spaces/kgo/run.sh; rc=$?
echo "[$(date -Is)] setup exit $rc; waiting for GPU"
flock /tmp/gpu.lock env HORIZONS=96 SEEDS=0 bash $R/spaces/kgo/run.sh; rc=$?
echo "[$(date -Is)] run exit $rc"
