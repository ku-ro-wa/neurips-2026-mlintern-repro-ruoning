#!/bin/bash
cd ~/projects/neurips-2026-mlintern-repro-ruoning/repos/llm-addiction
rm -f /tmp/series_g
/mnt/c/Users/riley/AppData/Local/Temp/mon.sh /tmp/series_g &
MP=$!
time timeout 1500 .venv/bin/python /mnt/c/Users/riley/AppData/Local/Temp/gamble_smoke.py ../../smoke/out/gamble_qwen15.json 3 BASE,GMHWP 2>&1 | grep -v Warning
kill $MP
echo PEAK_TOTAL_MIB $(sort -k2 -n /tmp/series_g | tail -1)
