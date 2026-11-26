#!/usr/bin/env bash
# End-to-end reproduction of the KGO claim (arXiv 2611.04760, Table 5, ETTh2, context 96):
# clone the authors' code at a pinned commit, build the environment, download ETTh2,
# train + evaluate KGO for each (horizon, seed), and compare CRPS with the paper.
#
# Usage:
#   bash run.sh                                   # full claim: 4 horizons x 5 seeds (~2 h on an RTX 3080)
#   HORIZONS="96" SEEDS="0" bash run.sh            # quick check (~5 min after setup)
#
# Needs: Linux, an NVIDIA GPU (sm_80+ binaries; sm_86 ran fine), git, curl, uv.
# If no usable nvcc 12.x + gcc<=14 is found, a CUDA 12.8 toolchain + gcc 13 is installed
# into $WORK/cuda with micromamba (the sLSTM kernel is JIT-compiled at model init).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="${WORK:-$HERE/work}"
OUT="${OUT:-$HERE/results}"
HORIZONS="${HORIZONS:-96 192 336 720}"
SEEDS="${SEEDS:-0 1 2 3 4}"
KGO_REPO="https://github.com/azencot-group/KGO"
KGO_COMMIT="010abf780ff0d0d7df769a48ac0bb041ea74c69a"
mkdir -p "$WORK" "$OUT/logs"
log() { echo "[$(date -u +%FT%TZ)] $*"; }

# 1. Code at the pinned commit
if [[ ! -d "$WORK/KGO/.git" ]]; then
  git clone -q "$KGO_REPO" "$WORK/KGO"
fi
git -C "$WORK/KGO" checkout -q "$KGO_COMMIT"
log "KGO at $(git -C "$WORK/KGO" rev-parse HEAD)"

# 2. Python environment (exact versions from requirements.lock)
if [[ ! -x "$WORK/venv/bin/python" ]]; then
  uv venv -q --python 3.10 "$WORK/venv"
  UV_HTTP_TIMEOUT=900 uv pip install -q --python "$WORK/venv/bin/python" \
    --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu128 \
    -r "$HERE/requirements.lock"
fi
PY="$WORK/venv/bin/python"
NV="$($PY -c 'import nvidia, os; print(os.path.dirname(nvidia.__path__[0]))')/nvidia"

# 3. CUDA toolchain for the sLSTM JIT kernel
have_toolchain() {
  command -v nvcc >/dev/null && nvcc --version | grep -q "release 12\." \
    && [[ "$(${CXX:-g++} -dumpversion | cut -d. -f1)" -le 14 ]]
}
if have_toolchain; then
  log "using system nvcc: $(command -v nvcc)"
  export CUDA_HOME="${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}"
else
  CU="$WORK/cuda"
  if [[ ! -x "$CU/bin/nvcc" ]]; then
    log "installing CUDA 12.8 nvcc + gcc 13 into $CU"
    mkdir -p "$WORK/mm"
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$WORK/mm" bin/micromamba
    "$WORK/mm/bin/micromamba" create -q -y -p "$CU" -c nvidia -c conda-forge \
      cuda-nvcc=12.8.93 cuda-cudart-dev=12.8.90 cuda-cccl=12.8.90 libcublas-dev=12.8.5.5 gxx_linux-64=13.4.0
  fi
  export CUDA_HOME="$CU" PATH="$CU/bin:$PATH"
  export CC="$CU/bin/x86_64-conda-linux-gnu-gcc" CXX="$CU/bin/x86_64-conda-linux-gnu-g++"
  export CUDAHOSTCXX="$CXX" NVCC_PREPEND_FLAGS="-ccbin $CXX"
  export CPATH="$CU/targets/x86_64-linux/include"
  export LIBRARY_PATH="$CU/lib:$CU/targets/x86_64-linux/lib"
  export LD_LIBRARY_PATH="$CU/lib:$NV/cublas/lib:${LD_LIBRARY_PATH:-}"
fi
for d in "$NV"/*/include; do export CPATH="${CPATH:+$CPATH:}$d"; done
export PATH="$WORK/venv/bin:$PATH"   # runner.sh calls `python`

# 4. Data (ETTh2 via the ProbTS downloader)
cd "$WORK/KGO/ProbTS"
if [[ ! -f ../datasets/ETT-small/ETTh2.csv ]]; then
  $PY probts/utils/download_datasets.py --data_path ../datasets
fi

# 5. Train + evaluate. Every run's full output is kept, including failures.
status=0
for H in $HORIZONS; do
  for S in $SEEDS; do
    log "run etth2 H=$H seed=$S"
    if bash scripts/runner.sh etth2 "$H" "$S" > "$OUT/logs/etth2_H${H}_seed${S}.log" 2>&1; then
      log "  ok"
    else
      log "  FAILED (see logs/etth2_H${H}_seed${S}.log)"; status=1
    fi
    cp "../logs/ltsf_etth2_KGOModel_96_${H}_${S}/status.json" "$OUT/logs/status_H${H}_seed${S}.json" 2>/dev/null || true
  done
done

# 6. Compare with the paper
$PY "$HERE/collect.py" "$OUT/logs" "$OUT"
exit $status
