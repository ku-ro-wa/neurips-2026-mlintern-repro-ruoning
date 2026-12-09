#!/usr/bin/env bash
# Brief status check for the GRPO seed-1990 run, run via `lor vm exec` (no pgrep).
W=/root/rapo-work
cd "$W" 2>/dev/null || exit 0
if kill -0 "$(cat run.pid 2>/dev/null)" 2>/dev/null; then echo "RUNNING pid $(cat run.pid)"; else echo "NOT RUNNING"; fi
tail -3 logs/timings.tsv 2>/dev/null
grep -a "Task .* Finished\|Traceback\|OutOfMemory\|Error" run_grpo_s1990.log 2>/dev/null | tail -6 | cut -c1-300
find out -name task_metrics.log -exec tail -3 {} \; 2>/dev/null | cut -c1-400
find out -name cil_cfg.json -exec sh -c 'echo "cil_cfg: $(tr -d " \n" < "$1" | cut -c1-600)"' _ {} \; 2>/dev/null | head -1
free -m | awk '/^Mem/{print "host RAM used MiB:", $3, "/", $2}'
echo "peak host RAM MiB: $(awk '{if ($2+0>m) m=$2+0} END {print m}' logs/hostmem_used_mib.log 2>/dev/null)"
echo "peak VRAM MiB: $(awk -F', ' '{if ($2+0>m) m=$2+0} END {print m}' logs/vram.csv 2>/dev/null)"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
L=$(ls -t out/grpo/inr/10task/seed1990/*/task_*/experiment_log.jsonl 2>/dev/null | head -1)
[ -n "$L" ] && echo "latest $L: $(tail -1 "$L" | grep -o '"response_length": {[^}]*}' | cut -c1-200)"
tail -2 run_grpo_s1990.log | cut -c1-250
