#!/usr/bin/env bash
# Stage 2 timing probe for C1 (StraTA, arXiv 2605.06642) on 1x H100 (80 GB).
# Runs 3 training steps of Qwen2.5-1.5B-Instruct on WebShop (exact paper batch/rollouts:
# batch 16, 4 strategies x 8 trajs = 32 rollouts/task) to measure wall-clock sec/step
# and extrapolate the full 150-step cost before committing to full runs.
set -euo pipefail

WORK_DIR="${WORK_DIR:-$HOME/strata-work}"
REPO_DIR="${REPO_DIR:-$WORK_DIR/StraTA}"
PINNED_COMMIT="4d31bb79c16ee0dae350bc85a412575c4e291116"
MM_BIN="${MM_BIN:-$WORK_DIR/bin/micromamba}"
WEBSHOP_ENV="$WORK_DIR/envs/webshop"
STRATA_ENV="$WORK_DIR/envs/strata"
PROBE_STEPS="${PROBE_STEPS:-3}"          # total_training_steps = PROBE_STEPS + 1
N_PARALLEL_TASKS="${N_PARALLEL_TASKS:-4}" # 4 x 32 = 128 envs (avoids 512-JVM RAM spike; same math)

mkdir -p "$WORK_DIR/bin" "$WORK_DIR/envs" "$WORK_DIR/logs"
ulimit -n 65536 2>/dev/null || true

if ! command -v curl >/dev/null || ! command -v bzip2 >/dev/null || ! command -v wget >/dev/null; then
  apt-get update -qq && apt-get install -y -qq curl bzip2 wget
fi

echo "=== [0/6] GPU & host info ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -h

echo "=== [1/6] Micromamba ==="
if [ ! -x "$MM_BIN" ]; then
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest \
    | tar -xvj -C "$WORK_DIR/bin" --strip-components=1 bin/micromamba
fi
"$MM_BIN" --version

echo "=== [2/6] Clone StraTA @ $PINNED_COMMIT ==="
if [ ! -d "$REPO_DIR/.git" ]; then
  git clone https://github.com/xxyQwQ/StraTA.git "$REPO_DIR"
fi
git -C "$REPO_DIR" checkout "$PINNED_COMMIT"

echo "=== [3/6] Setup webshop env (Python 3.8 + Java 11 + Lucene) ==="
if [ ! -d "$WEBSHOP_ENV" ]; then
  "$MM_BIN" create -y -p "$WEBSHOP_ENV" -c conda-forge python=3.8 faiss-cpu=1.7 openjdk=11
fi
export JAVA_HOME="$WEBSHOP_ENV/lib/jvm"

if ! "$MM_BIN" run -p "$WEBSHOP_ENV" python -c "import torch, pyserini, spacy; from agentenv_webshop import launch" 2>/dev/null; then
  (
    cd "$REPO_DIR/agentgym/agentenv-webshop"
    JAVA_HOME="$JAVA_HOME" "$MM_BIN" run -p "$WEBSHOP_ENV" bash ./setup.sh || true
    # Fix 2022 torch==1.11.0 execstack error on modern glibc + re-pin typing_extensions for spacy 3.3
    "$MM_BIN" run -p "$WEBSHOP_ENV" pip install -q "torch==2.4.1" --index-url https://download.pytorch.org/whl/cpu
    "$MM_BIN" run -p "$WEBSHOP_ENV" pip install -q -U "typing-inspect==0.8.0" "typing_extensions==4.5.0"
  )
fi

SE_DIR="$REPO_DIR/agentgym/agentenv-webshop/webshop/search_engine"
if [ ! -d "$SE_DIR/indexes_1k" ]; then
  (
    cd "$SE_DIR"
    mkdir -p resources resources_100 resources_1k resources_100k indexes
    if [ ! -f resources_1k/documents.jsonl ]; then
      JAVA_HOME="$JAVA_HOME" "$MM_BIN" run -p "$WEBSHOP_ENV" python convert_product_file_format.py
    fi
    JAVA_HOME="$JAVA_HOME" "$MM_BIN" run -p "$WEBSHOP_ENV" bash ./run_indexing.sh
  )
fi

echo "=== [4/6] Setup strata env (Python 3.10 + torch 2.8 + flash_attn + verl + vllm) ==="
if [ ! -d "$STRATA_ENV" ]; then
  "$MM_BIN" create -y -p "$STRATA_ENV" -c conda-forge python=3.10
fi
if ! "$MM_BIN" run -p "$STRATA_ENV" python -c "from rllm.trainer.verl.train_agent_ppo import TaskRunner; from sentence_transformers import SentenceTransformer; import vllm, flash_attn" 2>/dev/null; then
  (
    cd "$REPO_DIR"
    "$MM_BIN" run -p "$STRATA_ENV" bash ./examples/setup/scripts/install_package.sh
    # Upstream install_package.sh installs unpinned sentence_transformers (>=6.x) AFTER transformers==4.57.3,
    # which upgrades transformers to 5.x and breaks verl==0.6.1 (AutoModelForVision2Seq removed).
    "$MM_BIN" run -p "$STRATA_ENV" pip install -q \
      "transformers==4.57.3" "huggingface-hub==0.36.2" "tokenizers==0.22.2" \
      "sentence-transformers==4.1.0" "datasets==3.6.0"
  )
  "$MM_BIN" run -p "$STRATA_ENV" python -c "from rllm.trainer.verl.train_agent_ppo import TaskRunner; from sentence_transformers import SentenceTransformer; import transformers, sentence_transformers; print('STRATA IMPORTS OK:', transformers.__version__, sentence_transformers.__version__)"
fi

echo "=== [5/6] Register WebShop dataset + launch WebShop server ==="
cd "$REPO_DIR"
export WEBSHOP_API_IP="127.0.0.1"
export WEBSHOP_API_PORT="36001"
export WEBSHOP_API_URL="http://127.0.0.1:36001"
export WEBSHOP_API_BASE_URL="$WEBSHOP_API_URL"

"$MM_BIN" run -p "$STRATA_ENV" python ./examples/webshop/prepare_dataset.py

WS_LOG="$WORK_DIR/logs/webshop_server.log"
JAVA_HOME="$JAVA_HOME" "$MM_BIN" run -p "$WEBSHOP_ENV" webshop \
  --host "$WEBSHOP_API_IP" --port "$WEBSHOP_API_PORT" > "$WS_LOG" 2>&1 &
WEBSHOP_API_PID=$!
trap 'kill "$WEBSHOP_API_PID" 2>/dev/null || true' EXIT

for i in $(seq 1 45); do
  if curl -sf "${WEBSHOP_API_URL}/docs" > /dev/null 2>&1; then
    echo "WebShop server ready after ${i}s"
    break
  fi
  if ! kill -0 "$WEBSHOP_API_PID" 2>/dev/null; then
    echo "WebShop server died! Tail of $WS_LOG:"
    tail -n 50 "$WS_LOG"
    exit 1
  fi
  sleep 1
done

echo "=== [6/6] Run ${PROBE_STEPS}-step StraTA timing probe (Qwen2.5-1.5B-Instruct, 1x H100) ==="
export EXPERIMENT_NAME="probe-strata-webshop-qwen2.5-1.5b"
export CHECKPOINT_DIR="$WORK_DIR/checkpoints/${EXPERIMENT_NAME}"
export MODEL_PATH="Qwen/Qwen2.5-1.5B-Instruct"
export VERL_FILE_LOGGER_PATH="${CHECKPOINT_DIR}/logs.jsonl"
mkdir -p "$CHECKPOINT_DIR"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:False"
export VLLM_ATTENTION_BACKEND=FLASH_ATTN
export VLLM_USE_V1=1
export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export VLLM_ENGINE_ITERATION_TIMEOUT_S=100000000000
export WANDB_MODE=offline

TOTAL_STEPS=$((PROBE_STEPS + 1))
T_START=$(date +%s)

"$MM_BIN" run -p "$STRATA_ENV" python3 -m examples.webshop.launch_trainer \
  +experiment.method=strata \
  data.train_batch_size=16 \
  data.val_batch_size=16 \
  data.max_prompt_length=7168 \
  data.max_response_length=1024 \
  algorithm.adv_estimator=grpo \
  algorithm.gamma=0 \
  algorithm.kl_ctrl.kl_coef=0.001 \
  actor_rollout_ref.hybrid_engine=True \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum \
  actor_rollout_ref.actor.ppo_mini_batch_size=1024 \
  actor_rollout_ref.actor.use_dynamic_bsz=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=32768 \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  actor_rollout_ref.actor.kl_loss_type=low_var_kl \
  actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
  actor_rollout_ref.actor.fsdp_config.param_offload=True \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.checkpoint.save_contents=["hf_model"] \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.mode="async" \
  actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.val_kwargs.n=1 \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.7 \
  actor_rollout_ref.rollout.val_kwargs.top_p=0.8 \
  actor_rollout_ref.rollout.val_kwargs.top_k=20 \
  actor_rollout_ref.ref.fsdp_config.param_offload=True \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  trainer.critic_warmup=0 \
  trainer.logger=["console","file"] \
  trainer.project_name="strata" \
  trainer.experiment_name="${EXPERIMENT_NAME}" \
  trainer.nnodes=1 \
  trainer.n_gpus_per_node=1 \
  trainer.total_epochs=1 \
  trainer.total_training_steps="${TOTAL_STEPS}" \
  trainer.test_freq=999 \
  trainer.save_freq=999 \
  trainer.log_episodes=True \
  trainer.val_before_train=False \
  trainer.episode_log_dir="${CHECKPOINT_DIR}" \
  trainer.default_hdfs_dir=null \
  trainer.default_local_dir="${CHECKPOINT_DIR}/models" \
  hydra.run.dir="${CHECKPOINT_DIR}/hydra" \
  rllm.disable_thinking=True \
  rllm.mask_truncated_samples=False \
  rllm.rejection_sample.enable=False \
  rllm.rejection_sample.multiplier=1 \
  rllm.workflow.use_workflow=True \
  rllm.workflow.name=strata_workflow \
  rllm.workflow.n_parallel_tasks="${N_PARALLEL_TASKS}" \
  rllm.stepwise_advantage.enable=True \
  rllm.stepwise_advantage.mode=per_step \
  +rllm.workflow.workflow_args.env_args.base_url="${WEBSHOP_API_URL}" \
  +rllm.workflow.workflow_args.env_args.num_histories=2 \
  +rllm.workflow.workflow_args.use_length_reward=True \
  +rllm.workflow.workflow_args.use_format_reward=True \
  +rllm.workflow.workflow_args.use_diverse_stras=True \
  +rllm.workflow.workflow_args.use_self_judgment=True \
  +rllm.workflow.workflow_args.num_pre_trajs_per_run=1 \
  +rllm.workflow.workflow_args.num_stras_per_run=4 \
  +rllm.workflow.workflow_args.num_cands_per_stra=8 \
  +rllm.workflow.workflow_args.num_trajs_per_stra=8 \
  +rllm.workflow.workflow_args.max_response_length=1024 \
  +rllm.workflow.workflow_args.lambda_coef=0.5 \
  +rllm.workflow.workflow_args.delta_coef=0.5 \
  +rllm.workflow.workflow_args.kappa_coef=0.1 \
  +rllm.workflow.workflow_args.embed_path="sentence-transformers/all-MiniLM-L6-v2" \
  +rllm.workflow.workflow_args.embed_device="cpu" \
  2>&1 | tee "$WORK_DIR/logs/probe_train.log"

T_END=$(date +%s)
ELAPSED=$((T_END - T_START))
echo "=== PROBE DONE: ${PROBE_STEPS} steps in ${ELAPSED}s (incl. startup) ==="
echo "Per-step timings logged in: ${VERL_FILE_LOGGER_PATH}"
if [ -f "${VERL_FILE_LOGGER_PATH}" ]; then
  cat "${VERL_FILE_LOGGER_PATH}"
fi
