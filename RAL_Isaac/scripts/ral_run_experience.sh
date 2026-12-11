#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
SOURCE="${SOURCE:-datasets/state_bank_train_v1}"
OUT="${OUT:-datasets/experience_v1}"
CKPT="${CKPT:-checkpoints/experience_v1}"
ROUNDS="${ROUNDS:-16}"
PY="${PYTHON_BIN:-python}"
[[ -f "$SOURCE/campaign_config.json" && -f "$SOURCE/positive_bank.json" && -f "$SOURCE/hard_state_bank.json" ]] || { echo "Missing source experience bank"; exit 2; }
mkdir -p "$OUT" "$CKPT"
[[ ! -f "$OUT/fatal.json" ]] || { echo "Previous collection failed; inspect $OUT/fatal.json before retry"; exit 2; }
resume=()
if [[ -f "$OUT/collection_config.json" ]]; then resume=(--resume); fi
"$PY" -u scripts/ral_train_experience_stream.py \
  --source "$SOURCE" --experience "$OUT" --out "$CKPT" \
  --rounds "$ROUNDS" --epochs-per-update 10 --threads 2 \
  --update-every 2 --interval 10 >> "$CKPT/train.log" 2>&1 &
learner=$!
cleanup() { if kill -0 "$learner" 2>/dev/null; then kill "$learner" 2>/dev/null || true; wait "$learner" 2>/dev/null || true; fi; }
trap cleanup EXIT
echo "Concurrent learner PID=$learner, log=$CKPT/train.log"
"$PY" -u scripts/ral_isaac_state_collect.py \
  --robot-urdf ../RAL_MuJoCo/RobotSR5/source/assembled_portable.urdf \
  --experience-bank "$SOURCE" \
  --objects gomp_seen_001 gomp_seen_002 gomp_seen_007 gomp_seen_004 \
  --num-envs 8 --rounds "$ROUNDS" --seed 4173 \
  --drop-mode support --reverse-per-positive 0 \
  --grasp-controller joint --robot-dynamics gomp \
  --graspnet-collision-thresh .01 --candidate-policy vertical --min-down 0 --top-k 10 \
  --archive-mode labeled --width 640 --height 480 \
  --index-every 1 --case-envs 1 --case-rounds 2 --case-fps 20 \
  --headless --enable_cameras --device cuda:0 --out "$OUT" --exit-on-complete \
  "${resume[@]}" 2>&1 | tee -a "$OUT/run.log"
wait "$learner"
trap - EXIT
echo "Collection and learning finished. Summaries: $OUT/experience_summary.json $CKPT/learning_summary.json"
