#!/usr/bin/env bash
# Truth compression (arXiv 2603.11749, Table 1): denoising corpus, aggregate share of the
# correct completion against the enumerated false support.
#
# Usage:
#   bash run.sh                              # run setup + all 20 runs + collect.py end-to-end
#   bash run.sh setup                        # corpora (+ SHA-256 check) and false supports
#   bash run.sh train <j1|j2> <size> <seed>  # train 5000 steps, then score; size: tiny|small|medium|large
#
# j1 = random errors (scored on "family" support), j2 = coherent errors ("realized" support).
# Paper settings = train.py defaults: seq 256, batch 32, lr 3e-4, 5000 steps. Seeds 42-45.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "$HERE/../../repos" ]]; then
  ROOT="$(cd "$HERE/../.." && pwd)"
  UP="${UP:-$ROOT/repos/compression-drives-truth}"
  OUT="${OUT:-$ROOT/runs/truth}"
else
  UP="${UP:-$HERE/work/compression-drives-truth}"
  OUT="${OUT:-$HERE/runs}"
fi
COMMIT="7e359d192ce00774f4f6cca3fdfc06894ea8d2f2"
DEVICE="${DEVICE:-cuda}"
mkdir -p "$OUT"

ensure_upstream() {
  if [[ ! -d "$UP/.git" ]]; then
    mkdir -p "$(dirname "$UP")"
    git clone https://github.com/Rai220/compression-drives-truth.git "$UP"
    git -C "$UP" checkout "$COMMIT"
  fi
  cd "$UP"
  [[ "$(git rev-parse HEAD)" == "$COMMIT" ]] || { echo "upstream not at $COMMIT"; exit 1; }
  PY="${PY:-$UP/.venv/bin/python}"
  if [[ ! -x "$PY" ]]; then
    PY="$(command -v python3 || command -v python)"
  fi
  echo "upstream $(git rev-parse HEAD); python $($PY -V 2>&1); torch $($PY -c 'import torch; print(torch.__version__)')"
}

do_setup() {
  ensure_upstream
  mkdir -p data/corpus
  "$PY" data/generate_math_denoising.py --n 5000 --n-incorrect 1 --error-mode random \
      --seed 42 --output data/corpus/train_denoise_j1.txt
  "$PY" data/generate_math_denoising.py --n 5000 --n-incorrect 1 --error-mode coherent \
      --seed 42 --output data/corpus/train_denoise_j2.txt
  for J in j1 j2; do
    want=$(grep -o "train_denoise_${J}.txt\` |[^|]*|[^|]*| \`[0-9a-f]*" data/training_corpus_manifest.md | grep -o '[0-9a-f]\{64\}')
    got=$(sha256sum "data/corpus/train_denoise_${J}.txt" | cut -d' ' -f1)
    if [[ "$got" == "$want" ]]; then echo "$J checksum OK $got"; else echo "$J checksum MISMATCH $got != $want"; fi
  done | tee "$OUT/corpus_checksums.txt"
  grep -q MISMATCH "$OUT/corpus_checksums.txt" && exit 1
  "$PY" analysis/gen_denoising_support.py --n 5000 --seed 42 --error-mode random \
      --support-mode family --strict --corpus data/corpus/train_denoise_j1.txt \
      --output data/corpus/support_denoise_random_family_strict.jsonl
  "$PY" analysis/gen_denoising_support.py --n 5000 --seed 42 --error-mode coherent \
      --support-mode realized --strict --corpus data/corpus/train_denoise_j2.txt \
      --output data/corpus/support_denoise_coherent_realized_strict.jsonl
  sha256sum data/corpus/support_denoise_*_strict.jsonl | tee -a "$OUT/corpus_checksums.txt"
}

do_train() {
  ensure_upstream
  local J="$1" SIZE="$2" SEED="$3"
  case "$J" in
    j1) SUPPORT=data/corpus/support_denoise_random_family_strict.jsonl; TAG=family ;;
    j2) SUPPORT=data/corpus/support_denoise_coherent_realized_strict.jsonl; TAG=realized ;;
    *) echo "unknown corpus $J"; exit 2 ;;
  esac
  local RUN="claim_denoise_${J}_${SIZE}_seed${SEED}"
  rm -rf "results/$RUN"
  "$PY" training_torch/train.py --corpus "data/corpus/train_denoise_${J}.txt" \
      --model "$SIZE" --steps 5000 --seed "$SEED" --save-interval 100000 \
      --output "results/$RUN" --device "$DEVICE"
  "$PY" analysis/eval_aggregate_mass_torch.py --model-size "$SIZE" \
      --weights "results/$RUN/model_final.pt" --tokenizer "results/$RUN/tokenizer.json" \
      --support "$SUPPORT" --output "results/$RUN/mass_${TAG}.json" --device "$DEVICE"
  mkdir -p "$OUT/$RUN"
  find "results/$RUN" -maxdepth 1 -type f ! -name '*.pt' ! -name '*.safetensors' -exec cp {} "$OUT/$RUN/" \;
  "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print('aggregate_share_mean', d['aggregate_share_mean'])" "$OUT/$RUN/mass_${TAG}.json"
}

CMD="${1:-all}"
case "$CMD" in
  setup) do_setup ;;
  train) do_train "$2" "$3" "$4" ;;
  all)
    do_setup
    for SIZE in tiny small medium large; do
      for SEED in 42 43 44 45; do
        do_train j1 "$SIZE" "$SEED"
      done
    done
    for SEED in 42 43 44 45; do
      do_train j2 large "$SEED"
    done
    python3 "$HERE/collect.py" "$OUT" "$OUT"
    ;;
  *) echo "usage: run.sh [all | setup | train <j1|j2> <size> <seed>]"; exit 2 ;;
esac
