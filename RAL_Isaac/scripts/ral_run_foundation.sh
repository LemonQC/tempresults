#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${OUT:-datasets/foundation_v1}"
PY="${PYTHON_BIN:-python}"
test ! -e "$OUT/collection_config.json" || { echo "Output already exists. Use OUT=datasets/foundation_v2 to keep old evidence."; exit 2; }
"$PY" -m compileall -q scripts/ral_isaac_state_collect.py scripts/ral_isaac_state_bank.py scripts/ral_isaac_joint_ik.py
mkdir -p "$OUT"
"$PY" -u scripts/ral_isaac_state_collect.py \
  --robot-urdf ../RAL_MuJoCo/RobotSR5/source/assembled_portable.urdf \
  --foundation-test --cartesian-plan --objects gomp_seen_007 \
  --num-envs 4 --rounds 4 --seed 7173 \
  --drop-mode support --reverse-per-positive 0 \
  --grasp-controller joint --robot-dynamics gomp \
  --graspnet-collision-thresh .01 --candidate-policy vertical --min-down 0 --top-k 10 \
  --archive-mode labeled --width 640 --height 480 \
  --case-envs 1 --case-rounds 2 --case-fps 20 \
  --headless --enable_cameras --device cuda:0 --out "$OUT" --exit-on-complete \
  2>&1 | tee "$OUT/run.log"
