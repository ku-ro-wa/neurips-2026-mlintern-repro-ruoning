#!/bin/bash
# job2.sh HORIZON SEED
source /mnt/c/Users/riley/AppData/Local/Temp/kenv.sh
rm -rf ~/.cache/torch_extensions/py310_cu128/slstm_*
rm -f /tmp/series_k$1
/mnt/c/Users/riley/AppData/Local/Temp/mon.sh /tmp/series_k$1 &
MP=$!
date +%s
time bash scripts/runner.sh etth2 $1 $2 2>&1 | tr '\r' '\n' | grep -v "it/s\]" | tail -400
date +%s
kill $MP
echo PEAK_TOTAL_MIB $(sort -k2 -n /tmp/series_k$1 | tail -1)
