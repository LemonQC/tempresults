#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="\${PYTHON_BIN:-python}"
DEVICE="\${DEVICE:-cuda:0}"
SEED="\${SEED:-73025}"
OUT="outputs/constraint_reverse_v1"
mkdir -p "$OUT"

"$PYTHON_BIN" -u constraint_reverse_v1/planner.py

for oid in gomp_seen_001 gomp_seen_004 gomp_seen_009 gomp_seen_013; do
  echo "===== GEOMETRY PLAN: $oid ====="
  "$PYTHON_BIN" -u constraint_reverse_v1/run_v1.py \
    --object-id "$oid" \
    --out "$OUT/$oid" \
    --plan-only \
    --seed "$SEED" \
    --drop-mode so3 \
    --pose-attempts 4 \
    --headless --enable_cameras --device "$DEVICE" \
    2>&1 | tee "$OUT/$oid.log"
done

echo "Plan pilot complete. Inspect $OUT/*/reverse_plan.json and reverse_summary.json."
