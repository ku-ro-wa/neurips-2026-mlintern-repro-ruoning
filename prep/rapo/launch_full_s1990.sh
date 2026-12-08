#!/usr/bin/env bash
# Launch the full 10-task RaPO seed-1990 run DETACHED on the Lor VM (lor vm exec times out at ~60 min).
# Expects run_probe_h100.sh + limit_tasks.py already copied to /root/rapo-work.
# The runner's own samplers log VRAM (logs/vram.csv, 5 s) and host RAM (logs/hostmem_used_mib.log, 10 s)
# and are killed by its EXIT trap, so nothing outlives the run.
set -euo pipefail
W=/root/rapo-work
cd "$W"
if [ -f run.pid ] && kill -0 "$(cat run.pid)" 2>/dev/null; then echo "already running pid $(cat run.pid)"; exit 0; fi
RAPO_MAX_TASKS=0 SEEDS="1990" ARM=rapo WORK_DIR="$W" \
  setsid nohup bash "$W/run_probe_h100.sh" > "$W/run_s1990.log" 2>&1 < /dev/null &
echo $! > "$W/run.pid"
echo "launched pid $(cat run.pid)"
