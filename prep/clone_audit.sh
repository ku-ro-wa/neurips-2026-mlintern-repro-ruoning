#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/repos" "$ROOT/prep/logs"

clone_one() {
  local name="$1"
  local url="$2"
  if [ -d "$ROOT/repos/$name/.git" ]; then
    echo "=== $name: already cloned ($(git -C "$ROOT/repos/$name" rev-parse --short HEAD)) ==="
  else
    echo "=== Cloning $name ==="
    git clone --depth 1 "$url" "$ROOT/repos/$name"
  fi
}

clone_one RaPO https://github.com/LMMMEng/RaPO.git
clone_one ADAS https://github.com/yusufsahin99/ADAS.git
clone_one lrm_safety_deliberation https://github.com/narutatsuri/lrm_safety_deliberation.git
clone_one Image-Retrieval-Heads https://github.com/parkquasar/Image-Retrieval-Heads.git

OUT="$ROOT/prep/logs/audit_trees.txt"
{
  for name in RaPO ADAS lrm_safety_deliberation Image-Retrieval-Heads CoT-OOD; do
    echo "========================================"
    echo "REPO: $name ($(git -C "$ROOT/repos/$name" rev-parse HEAD 2>/dev/null || echo no-git))"
    echo "========================================"
    find "$ROOT/repos/$name" -maxdepth 3 -not -path '*/.git*' -not -path '*/.venv*' | sort
    echo
  done
} > "$OUT"

echo "Done! Wrote file trees to $OUT"
