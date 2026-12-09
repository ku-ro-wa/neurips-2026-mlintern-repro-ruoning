#!/usr/bin/env bash
# Self-contained Hugging Face Jobs runner for RaPO (arXiv 2605.09640) on a100-large (1x A100 80GB).
#
# Launch example (from repo root, after uploading scripts to Ruo-ning/rapo-repro-runs/scripts/):
#   hf jobs run --detach --flavor a100-large --timeout 6h \
#     --name rapo-s1993 --secrets HF_TOKEN \
#     -e ARM=rapo -e SEED=1993 -e ROLLOUT_GPU_UTIL=0.50 \
#     nvidia/cuda:12.4.1-devel-ubuntu22.04 \
#     bash -c 'apt-get update -qq && apt-get install -y -qq curl ca-certificates >/dev/null && \
#       curl -fsSL -H "Authorization: Bearer $HF_TOKEN" \
#       "https://huggingface.co/datasets/Ruo-ning/rapo-repro-runs/resolve/main/scripts/hf_job_rapo.sh" \
#       -o /tmp/hf_job_rapo.sh && bash /tmp/hf_job_rapo.sh'
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
export PYTHONUNBUFFERED=1

ARM="${ARM:-rapo}"
SEED="${SEED:-1993}"
RAPO_MAX_TASKS="${RAPO_MAX_TASKS:-0}"
ROLLOUT_GPU_UTIL="${ROLLOUT_GPU_UTIL:-0.50}"
HF_REPO_ID="${HF_REPO_ID:-Ruo-ning/rapo-repro-runs}"
HF_PREFIX="${HF_PREFIX:-${ARM}_s${SEED}}"
UPLOAD_INTERVAL="${UPLOAD_INTERVAL:-300}"

WORK_DIR="/root/rapo-work"
RUN_OUT_DIR="$WORK_DIR/out/$ARM/inr/10task/seed$SEED"
mkdir -p "$WORK_DIR/logs" "$WORK_DIR/out" "$WORK_DIR/raw"
# Clear per-run telemetry from any prior run in the same runtime (keep venv/RaPO/raw cached).
rm -f "$WORK_DIR/logs/timings.tsv" "$WORK_DIR/logs/vram.csv" "$WORK_DIR/logs/hostmem_used_mib.log" \
  "$WORK_DIR/run_console.log" "$WORK_DIR/status_latest.txt"
cd "$WORK_DIR"

echo "=== HF Job RaPO launcher: ARM=$ARM SEED=$SEED MAX_TASKS=$RAPO_MAX_TASKS GPU_UTIL=$ROLLOUT_GPU_UTIL ==="
date -u +"UTC start: %Y-%m-%dT%H:%M:%SZ"
df -h / /tmp /dev/shm 2>/dev/null || true

echo "=== Installing system packages + uv ==="
apt-get update -qq
apt-get install -y -qq git curl wget ca-certificates build-essential procps libgl1 libglib2.0-0 >/dev/null
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
fi
export PATH="$HOME/.local/bin:$PATH"
uv --version

echo "=== Fetching pinned runner scripts from $HF_REPO_ID/scripts/ ==="
for f in run_probe_h100.sh limit_tasks.py grpo_cfg.json; do
  curl -fsSL -H "Authorization: Bearer $HF_TOKEN" \
    "https://huggingface.co/datasets/${HF_REPO_ID}/resolve/main/scripts/${f}" \
    -o "$WORK_DIR/$f"
done
sha256sum "$WORK_DIR/run_probe_h100.sh" "$WORK_DIR/limit_tasks.py" "$WORK_DIR/grpo_cfg.json"

pick_py() {
  if [ -x "$WORK_DIR/venv/bin/python" ] && "$WORK_DIR/venv/bin/python" -c "import huggingface_hub" 2>/dev/null; then
    echo "$WORK_DIR/venv/bin/python"
  else
    echo ""
  fi
}

upload_file() {
  local local_path="$1" remote_path="$2"
  [ -f "$local_path" ] || return 0
  local py
  py="$(pick_py)"
  [ -n "$py" ] || return 0
  "$py" - "$HF_REPO_ID" "$local_path" "$remote_path" <<'PY' 2>/dev/null || true
import os, sys
from huggingface_hub import HfApi
repo_id, local_path, remote_path = sys.argv[1:4]
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_file(path_or_fileobj=local_path, path_in_repo=remote_path, repo_id=repo_id, repo_type="dataset")
PY
}

write_status() {
  {
    echo "=== UTC $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
    echo "ARM=$ARM SEED=$SEED GPU_UTIL=$ROLLOUT_GPU_UTIL"
    nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || true
    free -h | head -2 || true
    echo "--- timings.tsv ---"
    cat "$WORK_DIR/logs/timings.tsv" 2>/dev/null || true
    echo "--- task_metrics (live) ---"
    TM=$(find "$RUN_OUT_DIR" -name task_metrics.log 2>/dev/null | head -1 || true)
    [ -n "$TM" ] && cat "$TM" || echo "(none yet)"
    echo "--- console tail (25 lines) ---"
    tail -25 "$WORK_DIR/logs/${ARM}_inr_s${SEED}.log" 2>/dev/null || tail -25 "$WORK_DIR/run_console.log" 2>/dev/null || true
  } > "$WORK_DIR/status_latest.txt"
}

UPLOADER_PID=""
start_uploader() {
  (
    while true; do
      sleep "$UPLOAD_INTERVAL"
      write_status
      upload_file "$WORK_DIR/status_latest.txt" "$HF_PREFIX/status_latest.txt"
      upload_file "$WORK_DIR/logs/timings.tsv" "$HF_PREFIX/timings.tsv"
      TM=$(find "$RUN_OUT_DIR" -name task_metrics.log 2>/dev/null | head -1 || true)
      [ -n "$TM" ] && upload_file "$TM" "$HF_PREFIX/task_metrics_live.log"
    done
  ) &
  UPLOADER_PID=$!
}

final_upload() {
  local rc=$?
  set +e
  [ -n "$UPLOADER_PID" ] && kill "$UPLOADER_PID" 2>/dev/null || true
  echo "=== Final upload to $HF_REPO_ID/$HF_PREFIX (exit rc=$rc) ==="
  write_status
  upload_file "$WORK_DIR/status_latest.txt" "$HF_PREFIX/status_latest.txt"
  upload_file "$WORK_DIR/logs/timings.tsv" "$HF_PREFIX/timings.tsv"
  TM=$(find "$RUN_OUT_DIR" -name task_metrics.log 2>/dev/null | head -1 || true)
  [ -n "$TM" ] && upload_file "$TM" "$HF_PREFIX/task_metrics_live.log"
  for f in "$WORK_DIR/logs/summary_${ARM}_s${SEED}.json" "$WORK_DIR/logs/task_metrics_${ARM}_s${SEED}.log"; do
    [ -f "$f" ] && upload_file "$f" "$HF_PREFIX/$(basename "$f")"
  done
  gzip -c "$WORK_DIR/logs/${ARM}_inr_s${SEED}.log" > "$WORK_DIR/logs/${ARM}_inr_s${SEED}.log.gz" 2>/dev/null || true
  rm -f "$WORK_DIR/logs/${ARM}_inr_s${SEED}.log" 2>/dev/null || true
  tar -czf "$WORK_DIR/${HF_PREFIX}_bundle.tar.gz" -C "$WORK_DIR" logs "out/$ARM/inr/10task/seed$SEED" run_console.log status_latest.txt 2>/dev/null || true
  upload_file "$WORK_DIR/${HF_PREFIX}_bundle.tar.gz" "$HF_PREFIX/${HF_PREFIX}_bundle.tar.gz"
  date -u +"UTC end: %Y-%m-%dT%H:%M:%SZ (rc=$rc)"
  exit "$rc"
}
trap final_upload EXIT

start_uploader

export WORK_DIR RAPO_MAX_TASKS SEEDS="$SEED" ARM ROLLOUT_GPU_UTIL
if [ "$ARM" = "grpo" ]; then
  export RAPO_CFG="$WORK_DIR/grpo_cfg.json"
fi

bash "$WORK_DIR/run_probe_h100.sh" 2>&1 | tee "$WORK_DIR/run_console.log"
