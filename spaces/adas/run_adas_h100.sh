#!/usr/bin/env bash
# Reproduce ADAS (arXiv 2606.10829) Table 19 on LLaDA-8B-Base, Top-k (k=8) vs Top-k+AD:
#   GSM8K (8-shot, gen=256, steps=32), HumanEval (0-shot, gen=512, steps=64),
#   MATH500 (4-shot built into math500.yaml -> num_fewshot=0, gen=512, steps=64),
#   MBPP (3-shot, gen=512, steps=64).
set -euo pipefail

WORK_DIR="${WORK_DIR:-$HOME/adas-work}"
REPO_DIR="$WORK_DIR/ADAS"
OUT_DIR="$WORK_DIR/out"
LOG_DIR="$WORK_DIR/logs"
PINNED_COMMIT="ba936d2839e04cf5483706bbaf5d64f59d8fe3b9"
GEN_BS="${GEN_BS:-1}"  # check_batch_equiv.py confirmed LLaDA left-padding alters bs>1 outputs; use exact paper bs=1
mkdir -p "$WORK_DIR" "$OUT_DIR" "$LOG_DIR"

echo "=== [0/4] Host & GPU info ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -h

echo "=== [1/4] Ensure uv & clone ADAS @ $PINNED_COMMIT ==="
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
git -C "$REPO_DIR" checkout "$PINNED_COMMIT"
# Minimal documented 1-line fix for upstream ba936d2 bug: eval_llada.py passes gamma=self.gamma
# to generate_attention_discounted(), whose parameter name in attention_guided_sampling.py is dbes_gamma.
sed -i 's/gamma=self.gamma,/dbes_gamma=self.gamma,/' "$REPO_DIR/eval_llada.py"
git -C "$REPO_DIR" diff -- eval_llada.py

echo "=== [2/4] Setup Python 3.10 venv with repo requirements.txt ==="
VENV="$WORK_DIR/.venv"
if [ ! -x "$VENV/bin/python" ]; then
  uv venv --python 3.10 "$VENV"
  uv pip install --python "$VENV/bin/python" -r "$REPO_DIR/requirements.txt"
fi
"$VENV/bin/python" -c "import importlib.metadata, torch, transformers, lm_eval, math_verify; print('ENV OK:', torch.__version__, transformers.__version__, importlib.metadata.version('lm-eval'))"

export HF_ALLOW_CODE_EVAL=1
export TOKENIZERS_PARALLELISM=false

echo "=== [3/4] Batch-size invariance check (bs=1 vs bs=4) ==="
if [ "$GEN_BS" = "auto" ]; then
  CHECK_OUT=$("$VENV/bin/python" "$WORK_DIR/check_batch_equiv.py" "$REPO_DIR" | tee "$LOG_DIR/batch_check.log")
  if echo "$CHECK_OUT" | grep -q "exact=4/4"; then
    GEN_BS=16
    echo "Batch equivalence PASSED (4/4 exact) -> using generation_batch_size=$GEN_BS"
  else
    GEN_BS=1
    echo "Batch equivalence DIFFERED -> falling back to exact paper generation_batch_size=1"
  fi
else
  echo "Using explicit generation_batch_size=$GEN_BS"
fi

run_arm() {
  local tag="$1"
  local task="$2"
  local fewshot="$3"
  local gen_len="$4"
  local steps="$5"
  local variant="$6"
  local extra_flags="$7"

  local out_dir="$OUT_DIR/$tag"
  local stats_path="$OUT_DIR/${tag}_stats.json"
  local log_file="$LOG_DIR/${tag}.log"

  if [ -d "$out_dir" ] && find "$out_dir" -name "results_*.json" | grep -q .; then
    echo "=== SKIP $tag (already done) ==="
    return 0
  fi

  local margs="model_path=GSAI-ML/LLaDA-8B-Base,max_length=4096,gen_length=${gen_len},block_length=${gen_len},steps=${steps},sampler=attention_discounted,sampler_variant=${variant},attention_discount_alpha=40,attention_discount_mode=candidate_to_selected,attention_discount_score_rule=additive,attention_discount_selected_uncertainty=confidence_gap,attention_discount_aggregation=sequential,attention_capture_aggregation=last_layer_mean,is_check_greedy=false,pad_to_max_seq_len=false,generation_batch_size=${GEN_BS},generation_stats_path=${stats_path}"

  echo "=== RUN $tag (task=$task fewshot=$fewshot gen=$gen_len steps=$steps variant=$variant bs=$GEN_BS) ==="
  local t0
  t0=$(date +%s)
  (
    cd "$REPO_DIR"
    "$VENV/bin/python" eval_llada.py \
      --model llada_dist \
      --model_args "$margs" \
      --tasks "$task" \
      --num_fewshot "$fewshot" \
      --include_path lm_eval_tasks \
      --output_path "$out_dir" \
      --log_samples \
      $extra_flags
  ) 2>&1 | tee "$log_file"
  local t1
  t1=$(date +%s)
  echo "=== DONE $tag in $((t1 - t0))s ==="
}

echo "=== [4/4] Running all 4 benchmarks x 2 arms (k=8) ==="
T_ALL0=$(date +%s)

# Fastest first so we verify scores early
run_arm "humaneval_topk"  "humaneval_llada_paper" 0 512 64 "confidence_topk"      "--confirm_run_unsafe_code"
run_arm "humaneval_adas"  "humaneval_llada_paper" 0 512 64 "attention_discounted" "--confirm_run_unsafe_code"

run_arm "mbpp_topk"       "mbpp"                  3 512 64 "confidence_topk"      "--confirm_run_unsafe_code"
run_arm "mbpp_adas"       "mbpp"                  3 512 64 "attention_discounted" "--confirm_run_unsafe_code"

run_arm "math500_topk"    "math500"               0 512 64 "confidence_topk"      ""
run_arm "math500_adas"    "math500"               0 512 64 "attention_discounted" ""

run_arm "gsm8k_topk"      "gsm8k"                 8 256 32 "confidence_topk"      ""
run_arm "gsm8k_adas"      "gsm8k"                 8 256 32 "attention_discounted" ""

T_ALL1=$(date +%s)
echo "=== ALL ADAS ARMS COMPLETE in $((T_ALL1 - T_ALL0))s ==="
