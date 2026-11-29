#!/usr/bin/env bash
# Truth compression (arXiv 2603.11749, Table 1): denoising corpus, aggregate share of the
# correct completion against the enumerated false support.
#
# Usage:
#   bash run.sh setup                    # corpora (+ SHA-256 check against the manifest) and false supports
#   bash run.sh train <j1|j2> <size> <seed>   # train 5000 steps, then score; size: tiny|small|medium|large
#
# j1 = random errors (scored on the "family" support), j2 = coherent errors ("realized" support),
# the same pairing as the authors' scripts/reproduce_minimal.sh and results_cluster/results/denoise2_*.
# Paper settings = train.py defaults: seq 256, batch 32, lr 3e-4, 5000 steps. Seeds 42-45.
# Weights stay in the upstream checkout (results/claim_*); the score JSON, the training
# log/metrics and the checksums are copied to runs/truth/ in this repo.
set -euo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
UP="${UP:-$R/repos/compression-drives-truth}"
COMMIT="7e359d192ce00774f4f6cca3fdfc06894ea8d2f2"
OUT="$R/runs/truth"
PY="${PY:-$UP/.venv/bin/python}"
DEVICE="${DEVICE:-cuda}"
mkdir -p "$OUT"
cd "$UP"
[[ "$(git rev-parse HEAD)" == "$COMMIT" ]] || { echo "upstream not at $COMMIT"; exit 1; }
echo "upstream $(git rev-parse HEAD); python $($PY -V 2>&1); torch $($PY -c 'import torch; print(torch.__version__)')"

case "$1" in
setup)
  mkdir -p data/corpus
  $PY data/generate_math_denoising.py --n 5000 --n-incorrect 1 --error-mode random \
      --seed 42 --output data/corpus/train_denoise_j1.txt
  $PY data/generate_math_denoising.py --n 5000 --n-incorrect 1 --error-mode coherent \
      --seed 42 --output data/corpus/train_denoise_j2.txt
  ok=1
  for J in j1 j2; do
    want=$(grep -o "train_denoise_${J}.txt\` |[^|]*|[^|]*| \`[0-9a-f]*" data/training_corpus_manifest.md | grep -o '[0-9a-f]\{64\}')
    got=$(sha256sum data/corpus/train_denoise_${J}.txt | cut -d' ' -f1)
    if [[ "$got" == "$want" ]]; then echo "$J checksum OK $got"; else echo "$J checksum MISMATCH $got != $want"; ok=0; fi
  done | tee "$OUT/corpus_checksums.txt"
  grep -q MISMATCH "$OUT/corpus_checksums.txt" && exit 1
  $PY analysis/gen_denoising_support.py --n 5000 --seed 42 --error-mode random \
      --support-mode family --strict --corpus data/corpus/train_denoise_j1.txt \
      --output data/corpus/support_denoise_random_family_strict.jsonl
  $PY analysis/gen_denoising_support.py --n 5000 --seed 42 --error-mode coherent \
      --support-mode realized --strict --corpus data/corpus/train_denoise_j2.txt \
      --output data/corpus/support_denoise_coherent_realized_strict.jsonl
  sha256sum data/corpus/support_denoise_*_strict.jsonl | tee -a "$OUT/corpus_checksums.txt"
  ;;
train)
  J="$2" SIZE="$3" SEED="$4"
  case "$J" in
    j1) SUPPORT=data/corpus/support_denoise_random_family_strict.jsonl; TAG=family ;;
    j2) SUPPORT=data/corpus/support_denoise_coherent_realized_strict.jsonl; TAG=realized ;;
    *) echo "unknown corpus $J"; exit 2 ;;
  esac
  RUN="claim_denoise_${J}_${SIZE}_seed${SEED}"
  rm -rf "results/$RUN"   # a rerun after an interruption starts clean
  $PY training_torch/train.py --corpus "data/corpus/train_denoise_${J}.txt" \
      --model "$SIZE" --steps 5000 --seed "$SEED" --save-interval 100000 \
      --output "results/$RUN" --device "$DEVICE"
  $PY analysis/eval_aggregate_mass_torch.py --model-size "$SIZE" \
      --weights "results/$RUN/model_final.pt" --tokenizer "results/$RUN/tokenizer.json" \
      --support "$SUPPORT" --output "results/$RUN/mass_${TAG}.json" --device "$DEVICE"
  mkdir -p "$OUT/$RUN"
  find "results/$RUN" -maxdepth 1 -type f ! -name '*.pt' ! -name '*.safetensors' -exec cp {} "$OUT/$RUN/" \;
  $PY -c "import json,sys; d=json.load(open(sys.argv[1])); print('aggregate_share_mean', d['aggregate_share_mean'])" "$OUT/$RUN/mass_${TAG}.json"
  ;;
*) echo "usage: run.sh setup | train <j1|j2> <size> <seed>"; exit 2 ;;
esac
