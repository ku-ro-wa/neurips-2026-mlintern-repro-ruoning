#!/bin/bash
# job1.sh PHYS GAS STEPS EVAL DENOISE TAG
cd ~/projects/neurips-2026-mlintern-repro-ruoning/repos/re-exam-private-low-rank
rm -f /tmp/series_$6
/mnt/c/Users/riley/AppData/Local/Temp/mon.sh /tmp/series_$6 &
MP=$!
time .venv/bin/python glue/train.py --dataset_name qnli --model_name roberta-base --physical_batch_size $1 --gas $2 --delta 1e-5 --noise_multiplier 0.66650390625 --apply_svd_denoising $5 --correct_norm true --average_grad true --seed 42 --num_steps $3 --evaluation_steps $4 --output-dir ../../smoke/out/dp_$6 2>&1 | tr '\r' '\n' | grep -v -E "^Map|it/s\]$" 
date +%s
kill $MP
echo SERIES_FILE /tmp/series_$6
