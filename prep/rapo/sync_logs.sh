#!/usr/bin/env bash
# Periodically copy RaPO run logs back from a Lor VM (so a lost VM doesn't lose them).
# Usage: bash prep/rapo/sync_logs.sh <vm_id> <local_dest_dir> [interval_s]
# Stops by itself once timings.tsv on the VM contains "done" or a "run_end_*_rc[1-9]" line.
set -uo pipefail
VM="$1"; DEST="$2"; INTERVAL="${3:-180}"
L="${LOR:-$HOME/.lor/bin/lor}"
mkdir -p "$DEST"
while true; do
  if "$L" vm exec --vm-id "$VM" --command \
      'cd /root/rapo-work && tar -czf /root/rapo-logs.tgz logs $(find out -name summary.json -o -name task_metrics.log 2>/dev/null)' >/dev/null 2>&1 \
     && "$L" vm cp "$VM:/root/rapo-logs.tgz" "$DEST/rapo-logs.tgz" >/dev/null 2>&1; then
    tar -xzf "$DEST/rapo-logs.tgz" -C "$DEST"
    echo "$(date -u +%T) synced: $(tail -1 "$DEST/logs/timings.tsv" 2>/dev/null)"
    if grep -qE $'\tdone$|_rc[1-9][0-9]*$' "$DEST/logs/timings.tsv" 2>/dev/null; then
      echo "run finished; stopping sync"; exit 0
    fi
  else
    echo "$(date -u +%T) sync failed (VM unreachable?)"
  fi
  sleep "$INTERVAL"
done
