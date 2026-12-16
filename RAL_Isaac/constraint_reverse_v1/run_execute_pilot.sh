#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="\${PYTHON_BIN:-python}"
DEVICE="\${DEVICE:-cuda:0}"
OBJECT_ID="\${OBJECT_ID:-gomp_seen_001}"
SEED="\${SEED:-73025}"
OUT="outputs/constraint_reverse_v1/\${OBJECT_ID}_execute"
mkdir -p "$(dirname "$OUT")"

"$PYTHON_BIN" -u constraint_reverse_v1/run_v1.py \
  --object-id "$OBJECT_ID" \
  --out "$OUT" \
  --execute \
  --seed "$SEED" \
  --drop-mode so3 \
  --pose-attempts 4 \
  --headless --enable_cameras --device "$DEVICE" \
  2>&1 | tee "$OUT.log"

echo "Physical pilot complete. Inspect $OUT/reverse_summary.json."
