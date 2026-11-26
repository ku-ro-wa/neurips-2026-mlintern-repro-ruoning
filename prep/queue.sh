#!/bin/bash
# Pre-start checks (PREP_PLAN.md §3). Sequential, each under the GPU lock. Not claim-scale.
R=~/projects/neurips-2026-mlintern-repro-ruoning
L=$R/prep/logs
stamp(){ echo "[$(date -Is)] $*"; }
gpumon(){ while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; sleep 2; done > $1; }

# 1. CFGRL humanoidmaze cost: 20k train steps, then 1 task x 3 episodes eval
stamp "humanoid start"
gpumon $L/humanoid_mem.txt & M=$!
( cd $R/repos/cfgrl/ogbench && export MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false && \
  flock /tmp/gpu.lock ../.venv/bin/python $R/smoke/b2/run_nowandb.py --env_name=humanoidmaze-medium-navigate-oraclerep-v0 \
  --agent=agents/cfgrl.py --train_steps=20000 --log_interval=2000 --eval_interval=20000 --eval_tasks=1 \
  --eval_episodes=3 --video_episodes=0 --save_dir=$R/prep/out/humanoid --run_group=prep ) > $L/humanoid.log 2>&1
stamp "humanoid exit $?"; kill $M

# 2. Truth compression minimal script, end to end at 300 steps
stamp "truth start"
gpumon $L/truth_mem.txt & M=$!
( cd $R/repos/compression-drives-truth && PY=.venv/bin/python flock /tmp/gpu.lock bash $R/prep/truth_min300.sh ) > $L/truth300.log 2>&1
stamp "truth exit $?"; kill $M

# 3. DP-LoRA denoiser arm, 200 steps, seed 42, real sigma for the 400-step schedule (constant lr, so = first half of a real run)
stamp "dplora start"
gpumon $L/dplora_mem.txt & M=$!
( cd $R/repos/re-exam-private-low-rank && flock /tmp/gpu.lock .venv/bin/python glue/train.py --dataset_name qnli --model_name roberta-base \
  --physical_batch_size 50 --gas 40 --delta 1e-5 --noise_multiplier 0.66650390625 --apply_svd_denoising true \
  --correct_norm true --average_grad true --seed 42 --num_steps 200 --evaluation_steps 50 \
  --output-dir $R/prep/out/dplora_den200 ) 2>&1 | tr '\r' '\n' | grep -v -E "^Map|it/s\]$" > $L/dplora_den200.log
stamp "dplora exit ${PIPESTATUS[0]}"; kill $M
stamp "queue done"
