#!/usr/bin/env bash
# Launch the full 10-task sequential GRPO baseline seed-1990 run DETACHED on the Lor VM.
# Expects run_probe_h100.sh, limit_tasks.py, and grpo_cfg.json already copied to /root/rapo-work.
set -euo pipefail
W=/root/rapo-work
cd "$W"
if [ -f run.pid ] && kill -0 "$(cat run.pid)" 2>/dev/null; then echo "already running pid $(cat run.pid)"; exit 0; fi
RAPO_MAX_TASKS=0 SEEDS="1990" ARM=grpo RAPO_CFG="$W/grpo_cfg.json" WORK_DIR="$W" \
  setsid nohup bash "$W/run_probe_h100.sh" > "$W/run_grpo_s1990.log" 2>&1 < /dev/null &
echo $! > "$W/run.pid"
echo "launched pid $(cat run.pid)"
