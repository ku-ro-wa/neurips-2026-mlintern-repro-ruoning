#!/usr/bin/env bash
# Brief status check run via `lor vm exec` (no pgrep).
W=/root/rapo-work
cd "$W" 2>/dev/null || exit 0
if kill -0 "$(cat run.pid 2>/dev/null)" 2>/dev/null; then echo "RUNNING pid $(cat run.pid)"; else echo "NOT RUNNING"; fi
tail -3 logs/timings.tsv 2>/dev/null
grep -a "Task .* Finished\|last_acc\|Traceback\|OutOfMemory\|Error" run_s1990.log 2>/dev/null | tail -8 | cut -c1-300
find out -name task_metrics.log -exec tail -5 {} \; 2>/dev/null | cut -c1-300
free -m | awk '/^Mem/{print "host RAM used MiB:", $3, "/", $2}'
echo "peak host RAM MiB: $(awk '{if ($2+0>m) m=$2+0} END {print m}' logs/hostmem_used_mib.log 2>/dev/null)"
echo "peak VRAM MiB: $(awk -F', ' '{if ($2+0>m) m=$2+0} END {print m}' logs/vram.csv 2>/dev/null)"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
tail -2 run_s1990.log | cut -c1-250
