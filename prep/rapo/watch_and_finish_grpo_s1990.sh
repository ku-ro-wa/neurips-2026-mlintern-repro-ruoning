#!/usr/bin/env bash
# Local OS-level detached watchdog for Lor VM GRPO seed-1990 run.
# Periodically syncs logs locally; on completion downloads full logs/out,
# runs summarize_grpo_s1990.py, and deletes the Lor VM immediately.
# Usage: setsid nohup bash prep/rapo/watch_and_finish_grpo_s1990.sh <vm_id> <vm_running_utc> > prep/logs/rapo/grpo_s1990_watch.log 2>&1 < /dev/null &
set -uo pipefail

VM="$1"
VM_RUNNING_UTC="${2:-2026-12-09T05:50:00Z}"
L="${LOR:-$HOME/.lor/bin/lor}"
DEST="prep/logs/rapo/grpo_s1990"
INTERVAL="${SYNC_INTERVAL:-300}"

mkdir -p "$DEST"

echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Watchdog started for VM=$VM"

while true; do
  STATUS=$("$L" vm exec --vm-id "$VM" --command 'bash /root/rapo-work/status_grpo_s1990.sh' 2>&1 || true)
  echo "=== [$(date -u +%Y-%m-%dT%H:%M:%SZ)] ==="
  printf '%s\n' "$STATUS" | tail -12

  # Sync lightweight progress snapshot
  if "$L" vm exec --vm-id "$VM" --command \
      'cd /root/rapo-work && tar -czf /root/rapo-sync.tgz logs $(find out -name summary.json -o -name task_metrics.log -o -name cil_cfg.json 2>/dev/null)' >/dev/null 2>&1 \
     && "$L" vm cp "$VM:/root/rapo-sync.tgz" "$DEST/rapo-sync.tgz" >/dev/null 2>&1; then
    tar -xzf "$DEST/rapo-sync.tgz" -C "$DEST" 2>/dev/null || true
    rm -f "$DEST/rapo-sync.tgz"
  fi

  # Check if run finished (either timings.tsv has done/rc-error, or NOT RUNNING after timings exists)
  DONE=0
  if grep -qE $'\tdone$|_rc[1-9][0-9]*$' "$DEST/logs/timings.tsv" 2>/dev/null; then
    DONE=1
  elif printf '%s\n' "$STATUS" | grep -q '^NOT RUNNING$' && [ -f "$DEST/logs/timings.tsv" ]; then
    DONE=1
  fi

  if [ "$DONE" -eq 1 ]; then
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Run ended! Waiting up to 60s for VM HF uploader to finish..."
    for _ in $(seq 1 12); do
      if ! "$L" vm exec --vm-id "$VM" --command 'kill -0 "$(cat /root/rapo-work/uploader.pid 2>/dev/null)" 2>/dev/null' >/dev/null 2>&1; then
        break
      fi
      sleep 5
    done
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Downloading full bundle from VM..."
    if "$L" vm exec --vm-id "$VM" --command \
        'cd /root/rapo-work && gzip -c logs/grpo_inr_s1990.log > logs/grpo_inr_s1990.log.gz 2>/dev/null || true; gzip -c run_grpo_s1990.log > run_grpo_s1990.log.gz 2>/dev/null || true; tar -czf /root/rapo-final.tgz --exclude="logs/grpo_inr_s1990.log" logs out run_grpo_s1990.log.gz' >/dev/null 2>&1 \
       && "$L" vm cp "$VM:/root/rapo-final.tgz" "$DEST/rapo-final.tgz" >/dev/null 2>&1; then
      tar -xzf "$DEST/rapo-final.tgz" -C "$DEST"
      rm -f "$DEST/rapo-final.tgz"
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Full bundle extracted to $DEST"
      ls -lh "$DEST/logs/"
    else
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] ERROR: Final download failed!"
    fi

    # Delete VM immediately once logs are saved (or if already failed/finished)
    if [ -f "$DEST/logs/timings.tsv" ]; then
      DELETED_UTC=$(date -u +%Y-%m-%dT%H:%M:%SZ)
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Deleting VM $VM..."
      "$L" vm delete --vm-id "$VM" || true
      echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] VM delete requested at $DELETED_UTC"
      if grep -q $'\trun_end_grpo_s1990_rc0$' "$DEST/logs/timings.tsv"; then
        echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] Running summarize_grpo_s1990.py..."
        uv run prep/rapo/summarize_grpo_s1990.py "$VM_RUNNING_UTC" "$DELETED_UTC" || true
      fi
      echo "$DELETED_UTC" > "$DEST/.finished"
    fi
    exit 0
  fi

  sleep "$INTERVAL"
done
