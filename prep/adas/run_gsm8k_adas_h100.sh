#!/usr/bin/env bash
# Setup + run final ADAS arm: gsm8k_adas (LLaDA-8B-Base, 8-shot, gen=256, steps=32, k=8).
set -euo pipefail

WORK_DIR="${WORK_DIR:-$HOME/adas-work}"
REPO_DIR="$WORK_DIR/ADAS"
OUT_DIR="$WORK_DIR/out"
LOG_DIR="$WORK_DIR/logs"
PINNED_COMMIT="ba936d2839e04cf5483706bbaf5d64f59d8fe3b9"
mkdir -p "$WORK_DIR" "$OUT_DIR" "$LOG_DIR"

export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  if ! command -v curl >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq curl ca-certificates git
  fi
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
if [ ! -d "$REPO_DIR/.git" ]; then
  git clone https://github.com/yusufsahin99/ADAS.git "$REPO_DIR"
fi
git -C "$REPO_DIR" checkout -f "$PINNED_COMMIT"
sed -i 's/\bgamma=self.gamma,/dbes_gamma=self.gamma,/' "$REPO_DIR/eval_llada.py"

VENV="$WORK_DIR/.venv"
if [ ! -x "$VENV/bin/python" ]; then
  uv venv --python 3.10 "$VENV"
  uv pip install --python "$VENV/bin/python" -r "$REPO_DIR/requirements.txt"
fi

if [ "${SETUP_ONLY:-0}" = "1" ]; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
  echo "SETUP_OK"
  exit 0
fi

export HF_ALLOW_CODE_EVAL=1
export TOKENIZERS_PARALLELISM=false
cd "$REPO_DIR"
"$VENV/bin/python" eval_llada.py \
  --model llada_dist \
  --model_args "model_path=GSAI-ML/LLaDA-8B-Base,max_length=4096,gen_length=256,block_length=256,steps=32,sampler=attention_discounted,sampler_variant=attention_discounted,attention_discount_alpha=40,attention_discount_mode=candidate_to_selected,attention_discount_score_rule=additive,attention_discount_selected_uncertainty=confidence_gap,attention_discount_aggregation=sequential,attention_capture_aggregation=last_layer_mean,is_check_greedy=false,pad_to_max_seq_len=false,generation_batch_size=1,generation_stats_path=${OUT_DIR}/gsm8k_adas_stats.json" \
  --tasks gsm8k \
  --num_fewshot 8 \
  --include_path lm_eval_tasks \
  --output_path "${OUT_DIR}/gsm8k_adas" \
  --log_samples \
  > "${LOG_DIR}/gsm8k_adas.log" 2>&1
echo "EXIT_CODE=$?" >> "${LOG_DIR}/gsm8k_adas.done"
