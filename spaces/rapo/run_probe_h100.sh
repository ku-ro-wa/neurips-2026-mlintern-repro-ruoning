#!/usr/bin/env bash
# RaPO (arXiv 2605.09640) timing probe / runner on 1x H100 (Lor VM, pytorch image).
#
# Steps: clone LMMMEng/RaPO @ b6f76fe -> Python 3.11 uv venv (torch 2.6.0 cu124 + prebuilt
# flash-attn wheel + requirements.txt) -> ImageNet-R download + 5-shot CIL dataset build ->
# RaPO on inr 10-task setting (Qwen2-VL-2B-Instruct), stopping after RAPO_MAX_TASKS tasks.
#
# Reusable for full runs: RAPO_MAX_TASKS=0 runs all 10 tasks; SEEDS="1990 1993 1996";
# RAPO_CFG=<json> selects the arm (default upstream rapo_cfg.json).
#
# Copy this script and limit_tasks.py to $WORK_DIR on the VM, then:
#   bash $WORK_DIR/run_probe_h100.sh 2>&1 | tee $WORK_DIR/logs/probe_console.log
set -euo pipefail

WORK_DIR="${WORK_DIR:-/root/rapo-work}"
REPO_DIR="$WORK_DIR/RaPO"
PINNED_COMMIT="b6f76fe"
VENV="$WORK_DIR/venv"
RAW_DIR="$WORK_DIR/raw"
LOG_DIR="$WORK_DIR/logs"
OUT_ROOT="$WORK_DIR/out"
RAPO_MAX_TASKS="${RAPO_MAX_TASKS:-2}"
SEEDS="${SEEDS:-1990}"
ARM="${ARM:-rapo}"
TIMINGS="$LOG_DIR/timings.tsv"
mkdir -p "$LOG_DIR" "$OUT_ROOT" "$RAW_DIR"

mark() { printf '%s\t%s\n' "$(date +%s)" "$1" | tee -a "$TIMINGS"; }
mark "start"

echo "=== [0/5] Host & GPU info ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
free -h; nproc; df -h "$WORK_DIR" | tail -1

# VRAM sampler (killed by PID at the end; no pgrep).
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 5 \
  > "$LOG_DIR/vram.csv" 2>/dev/null &
SMI_PID=$!
# Host RAM sampler (attempt 1 lost the VM at 48 GiB, suspected host-RAM exhaustion).
( while true; do printf '%s %s\n' "$(date +%s)" "$(free -m | awk '/^Mem/{print $3}')"; sleep 10; done ) \
  > "$LOG_DIR/hostmem_used_mib.log" 2>/dev/null &
MEM_PID=$!
trap 'kill $SMI_PID $MEM_PID 2>/dev/null || true' EXIT

echo "=== [1/5] Clone RaPO @ $PINNED_COMMIT ==="
if [ ! -d "$REPO_DIR/.git" ]; then
  git clone -q https://github.com/LMMMEng/RaPO.git "$REPO_DIR"
fi
git -C "$REPO_DIR" checkout -q "$PINNED_COMMIT"
git -C "$REPO_DIR" log --oneline -1

echo "=== [2/5] Python 3.11 env ==="
mark "env_begin"
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null 2>&1 || pip install -q uv
if [ ! -x "$VENV/bin/python" ]; then
  uv venv -q --python 3.11 "$VENV"
fi
PY="$VENV/bin/python"
if ! "$PY" -c "import vllm, flash_attn, ray, liger_kernel, qwen_vl_utils, datasets, pyarrow, omegaconf; assert omegaconf.__version__.startswith('2.3')" 2>/dev/null; then
  uv pip install -p "$PY" torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu124
  # Prebuilt flash-attn wheel (torch 2.6 pip wheels use the pre-cxx11 ABI -> cxx11abiFALSE).
  FA_WHL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl"
  uv pip install -p "$PY" "$FA_WHL"
  # requirements.txt as-is (flash-attn>=2.4.3 already satisfied; verl is vendored, not installed).
  # FIX: vllm==0.8.1 pins xgrammar==0.1.16, which (like 0.1.14-0.1.16) has been removed from PyPI.
  # xgrammar is only used by vLLM's guided decoding (not used by RaPO), so override to 0.1.17.
  # FIX 2: vllm==0.8.1 pins numpy<2, but the latest pyarrow (26.x) needs numpy>=2 at import time
  # (undeclared in metadata) -> "pyarrow requires NumPy 2.0 or newer". Pin pyarrow==20.0.0.
  # FIX 3: omegaconf 2.4.0 strictly validates verl's `logger: Tuple[str] = ("console", "wandb")`
  # ("TupleConfig length 2 does not match type hint length 1"). Pin omegaconf==2.3.0.
  printf 'xgrammar==0.1.17\npyarrow==20.0.0\nomegaconf==2.3.0\n' > "$WORK_DIR/uv_overrides.txt"
  uv pip install -p "$PY" --override "$WORK_DIR/uv_overrides.txt" \
    -r "$REPO_DIR/requirements.txt" torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0
fi
# FIX 4: uv venvs ship without setuptools (conda envs, as in the README, include it); vLLM's
# model-registry subprocess -> triton imports it -> "No module named 'setuptools'".
"$PY" -c "import setuptools" 2>/dev/null || uv pip install -p "$PY" "setuptools<80"
"$PY" - <<'EOF'
import torch, vllm, flash_attn, transformers, ray
print("torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0))
print("vllm", vllm.__version__, "flash_attn", flash_attn.__version__, "transformers", transformers.__version__, "ray", ray.__version__)
EOF
uv pip freeze -p "$PY" > "$LOG_DIR/pip_freeze.txt"
mark "env_end"

echo "=== [3/5] ImageNet-R + 5-shot CIL dataset ==="
mark "data_begin"
DS_OUT="$REPO_DIR/data/image_cls_cil_dataset/imagenet-r"
if [ ! -d "$DS_OUT/train_5shots" ]; then
  if [ ! -d "$RAW_DIR/imagenet-r" ]; then
    if ! wget -q -O "$RAW_DIR/imagenet-r.tar" https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar; then
      echo "Berkeley mirror failed; falling back to Google Drive"
      uv pip install -p "$PY" gdown
      "$VENV/bin/gdown" 1SG4TbiL8_DooekztyCVK8mPmfhMo8fkR -O "$RAW_DIR/imagenet-r.tar"
    fi
    ls -lh "$RAW_DIR/imagenet-r.tar"
    tar -xf "$RAW_DIR/imagenet-r.tar" -C "$RAW_DIR"
    rm -f "$RAW_DIR/imagenet-r.tar"
  fi
  (cd "$REPO_DIR" && "$PY" data/create_image_cls_cil_dataset.py --dataset inr \
     --raw-root "$RAW_DIR/imagenet-r" --copy-mode symlink)
fi
N_TRAIN=$(find -L "$DS_OUT/train_5shots" -type f | wc -l)
N_TEST=$(find -L "$DS_OUT/test" -type f | wc -l)
echo "train_5shots=$N_TRAIN test=$N_TEST (expect 1000 / 6000)"
[ "$N_TRAIN" -eq 1000 ] && [ "$N_TEST" -eq 6000 ] || { echo "DATASET COUNT MISMATCH"; exit 1; }
mark "data_end"

echo "=== [4/5] Pre-download Qwen2-VL-2B-Instruct ==="
mark "model_dl_begin"
"$PY" -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2-VL-2B-Instruct'))"
mark "model_dl_end"

echo "=== [5/5] RaPO inr 10-task, RAPO_MAX_TASKS=$RAPO_MAX_TASKS, seeds: $SEEDS, arm: $ARM ==="
export WANDB_DISABLED=true WANDB_MODE=disabled
export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
export PATH="$VENV/bin:$PATH"
RAPO_CFG="${RAPO_CFG:-$REPO_DIR/scripts/img_cls/rapo_cfg.json}"
# 1-GPU deviation (paper: 4 GPUs, FSDP shards actor/optimizer/anchor 4 ways). With vLLM's default
# gpu_memory_utilization=0.8, Task 2 (anchor model now on GPU) OOMs when vLLM wakes from sleep.
# 0.55 only shrinks the vLLM KV-cache pool; the algorithm and hyperparameters are unchanged.
ROLLOUT_GPU_UTIL="${ROLLOUT_GPU_UTIL:-0.55}"
read -r -a EXTRA <<< "${EXTRA_OVERRIDES:-}"
cd "$REPO_DIR"
for SEED in $SEEDS; do
  OUT_DIR="$OUT_ROOT/$ARM/inr/10task/seed$SEED"
  mkdir -p "$OUT_DIR"
  mark "run_begin_${ARM}_s${SEED}"
  set +e
  # Same arguments as scripts/img_cls/inr/train_10task.sh, with NUM_GPUS=1 and --save_task_ckpt none.
  # Each output line gets a unix-time prefix (bash builtin printf, no fork) for per-phase timing.
  RAPO_MAX_TASKS="$RAPO_MAX_TASKS" "$PY" -u "$WORK_DIR/limit_tasks.py" \
    --base_classes 20 \
    --incremental_classes 20 \
    --class_order_seed "$SEED" \
    --save_dir "$OUT_DIR" \
    --launch_script "$REPO_DIR/scripts/img_cls/inr/train_10task.sh" \
    --prompt_seen_labels \
    --save_task_ckpt none \
    --cil_cfg "$RAPO_CFG" \
    config=examples/config.yaml \
    data.train_files="$DS_OUT/train_5shots" \
    data.val_files="$DS_OUT/test" \
    data.rollout_batch_size=8 \
    algorithm.kl_coef=2e-3 \
    worker.actor.model.model_path=Qwen/Qwen2-VL-2B-Instruct \
    worker.actor.global_batch_size=8 \
    worker.actor.micro_batch_size_per_device_for_update=4 \
    worker.actor.micro_batch_size_per_device_for_experience=4 \
    worker.rollout.n=8 \
    worker.rollout.tensor_parallel_size=1 \
    trainer.total_epochs=2 \
    trainer.project_name=rft_continual_learning \
    trainer.experiment_name="image_cls_cil_${ARM}_inr_10task_s${SEED}" \
    trainer.n_gpus_per_node=1 \
    worker.rollout.gpu_memory_utilization="$ROLLOUT_GPU_UTIL" \
    "${EXTRA[@]}" \
    2>&1 | while IFS= read -r line; do printf '%(%s)T %s\n' -1 "$line"; done \
    | tee "$LOG_DIR/${ARM}_inr_s${SEED}.log"
  rc=${PIPESTATUS[0]}
  set -e
  mark "run_end_${ARM}_s${SEED}_rc${rc}"
  [ "$rc" -eq 0 ] || { echo "RUN FAILED rc=$rc"; exit "$rc"; }
  find "$OUT_DIR" -name summary.json -exec cp {} "$LOG_DIR/summary_${ARM}_s${SEED}.json" \;
  find "$OUT_DIR" -name task_metrics.log -exec cp {} "$LOG_DIR/task_metrics_${ARM}_s${SEED}.log" \;
done
mark "done"
kill $SMI_PID $MEM_PID 2>/dev/null || true
echo "Peak VRAM (MiB): $(awk -F', ' '{if ($2+0>m) m=$2+0} END {print m}' "$LOG_DIR/vram.csv")"
echo "Peak host RAM used (MiB): $(awk '{if ($2+0>m) m=$2+0} END {print m}' "$LOG_DIR/hostmem_used_mib.log")"
