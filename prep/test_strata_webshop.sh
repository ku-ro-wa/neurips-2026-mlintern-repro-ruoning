#!/usr/bin/env bash
set -euo pipefail

ENV_DIR="$HOME/runs-work/strata-envs/webshop"
MM="$HOME/.local/bin/micromamba"
export JAVA_HOME="$ENV_DIR/lib/jvm"

mkdir -p prep/logs
LOG="prep/logs/webshop_test.log"

SE_DIR="$PWD/repos/StraTA/agentgym/agentenv-webshop/webshop/search_engine"
if [ ! -d "$SE_DIR/indexes_1k" ]; then
  echo "=== 0. Building Lucene indexes (indexes_1k) ==="
  (
    cd "$SE_DIR"
    mkdir -p resources resources_100 resources_1k resources_100k indexes
    if [ ! -f resources_1k/documents.jsonl ]; then
      JAVA_HOME="$JAVA_HOME" "$MM" run -p "$ENV_DIR" python convert_product_file_format.py
    fi
    JAVA_HOME="$JAVA_HOME" "$MM" run -p "$ENV_DIR" bash ./run_indexing.sh
  )
fi

echo "=== 1. Start WebShop server on 127.0.0.1:36001 ==="
JAVA_HOME="$JAVA_HOME" "$MM" run -p "$ENV_DIR" webshop --host 127.0.0.1 --port 36001 > "$LOG" 2>&1 &
PID=$!
cleanup() {
  local rc=$?
  kill "$PID" 2>/dev/null || true
  if [ "$rc" -ne 0 ]; then
    echo "--- Server log ($LOG) ---"
    tail -n 60 "$LOG" || true
  fi
}
trap cleanup EXIT

for i in $(seq 1 30); do
  if curl -sf http://127.0.0.1:36001/docs > /dev/null 2>&1; then
    echo "Server up after ${i}s"
    break
  fi
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "Server exited early!"
    exit 1
  fi
  sleep 1
done

echo "=== 2. Smoke-test /create -> /reset -> /step (Lucene search) -> /close ==="
echo "Calling /create (first env loads spacy + products, may take ~15s)..."
ENV_ID=$(curl -sS -f -X POST http://127.0.0.1:36001/create)
echo "create -> env_idx=$ENV_ID"

curl -sS -f -X POST http://127.0.0.1:36001/reset \
  -H "Content-Type: application/json" \
  -d "{\"env_idx\": $ENV_ID, \"session_id\": 0}" | head -c 400
echo ""

echo "--- search[headphones] ---"
curl -sS -f -X POST http://127.0.0.1:36001/step \
  -H "Content-Type: application/json" \
  -d "{\"env_idx\": $ENV_ID, \"action\": \"search[headphones]\"}" | head -c 500
echo ""

curl -sS -f -X POST http://127.0.0.1:36001/close \
  -H "Content-Type: application/json" \
  -d "{\"env_idx\": $ENV_ID}"
echo ""
echo "=== STAGE 1 PASSED ==="
