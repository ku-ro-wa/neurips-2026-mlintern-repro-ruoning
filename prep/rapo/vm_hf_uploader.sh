#!/usr/bin/env bash
# Runs detached ON the Lor VM to periodically upload status & final full bundle
# to a private Hugging Face dataset so results survive local desktop sleep/disconnects.
set -uo pipefail

W=/root/rapo-work
REPO_ID="${HF_REPO_ID:-Ruo-ning/rapo-repro-runs}"
PREFIX="${HF_PREFIX:-grpo_s1990}"
INTERVAL="${UPLOAD_INTERVAL:-600}"
TOKEN_FILE="${HF_TOKEN_FILE:-/root/.hf_token}"

cd "$W"

pick_py() {
  if [ -x "$W/venv/bin/python" ] && "$W/venv/bin/python" -c "import huggingface_hub" 2>/dev/null; then
    echo "$W/venv/bin/python"
  elif python3 -c "import huggingface_hub" 2>/dev/null; then
    echo "python3"
  else
    echo ""
  fi
}

upload_file() {
  local local_path="$1" remote_path="$2"
  [ -f "$local_path" ] || return 0
  local py
  py="$(pick_py)"
  [ -n "$py" ] || return 1
  HF_TOKEN="$(cat "$TOKEN_FILE")" "$py" - "$REPO_ID" "$local_path" "$remote_path" <<'PY'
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
    bash "$W/status_grpo_s1990.sh" 2>&1 || true
  } > "$W/status_latest.txt"
}

# Wait until huggingface_hub is importable (venv setup finishes in ~1 min).
for _ in $(seq 1 60); do
  [ -n "$(pick_py)" ] && break
  sleep 10
done

while true; do
  write_status
  upload_file "$W/status_latest.txt" "$PREFIX/status_latest.txt" || true
  upload_file "$W/logs/timings.tsv" "$PREFIX/timings.tsv" || true
  TM=$(find "$W/out" -name task_metrics.log 2>/dev/null | head -1)
  [ -n "$TM" ] && upload_file "$TM" "$PREFIX/task_metrics_live.log" || true

  PID=$(cat "$W/run.pid" 2>/dev/null || true)
  if [ -z "$PID" ] || ! kill -0 "$PID" 2>/dev/null; then
    break
  fi
  sleep "$INTERVAL"
done

# Final upload after PID exits.
sleep 5
write_status
upload_file "$W/status_latest.txt" "$PREFIX/status_latest.txt" || true
upload_file "$W/logs/timings.tsv" "$PREFIX/timings.tsv" || true
for f in "$W"/logs/summary_*.json "$W"/logs/task_metrics_*.log; do
  [ -f "$f" ] && upload_file "$f" "$PREFIX/$(basename "$f")" || true
done
tar -czf "$W/${PREFIX}_bundle.tar.gz" -C "$W" logs out run_grpo_s1990.log status_latest.txt 2>/dev/null || true
upload_file "$W/${PREFIX}_bundle.tar.gz" "$PREFIX/${PREFIX}_bundle.tar.gz" || true
echo "=== FINAL UPLOAD DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
