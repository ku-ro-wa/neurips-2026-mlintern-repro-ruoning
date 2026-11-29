#!/usr/bin/env bash
# Other-machine check (PREP_PLAN §5c): run the Space's run.sh from scratch on an HF Jobs A10G,
# H=96 seed 0 only. The local 3080 gives test CRPS 0.1339330478 for this run.
# Launch (from the repo root):
#   hf jobs run --flavor a10g-small --timeout 1h --secrets HF_TOKEN \
#     nvidia/cuda:12.8.1-devel-ubuntu22.04 bash -c "$(cat spaces/kgo/hf_job.sh)"
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git curl ca-certificates build-essential bzip2 >/dev/null
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null; export PATH="$HOME/.local/bin:$PATH"
mkdir -p /work && cd /work
for f in run.sh collect.py requirements.lock; do
  curl -fsSL -H "Authorization: Bearer $HF_TOKEN" -o "$f" \
    "https://huggingface.co/spaces/Ruo-ning/kgo-repro/resolve/main/$f"
done
sha256sum run.sh collect.py requirements.lock
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
nvcc --version | tail -2; g++ --version | head -1
HORIZONS=96 SEEDS=0 bash run.sh || echo "run.sh exit $?"
echo "=== status.json ==="; cat results/logs/status_H96_seed0.json || true
echo "=== run log tail ==="; tail -40 results/logs/etth2_H96_seed0.log || true
