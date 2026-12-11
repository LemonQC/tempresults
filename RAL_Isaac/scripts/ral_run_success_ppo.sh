#!/usr/bin/env bash
# Use the existing Isaac environment. Fresh output: no legacy checkpoint.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
PY="${PYTHON_BIN:-python}"
OUT="${OUT:-datasets/success_ppo_external_v2_smoke}"
mkdir -p "$OUT"
"$PY" -m py_compile scripts/ral_isaac_online_success.py scripts/ral_isaac_state_collect.py scripts/ral_isaac_state_bank.py
"$PY" -u scripts/ral_isaac_state_collect.py --robot-urdf ../RAL_MuJoCo/RobotSR5/source/assembled_portable.urdf \
 --online --success-ppo --tensor-executor --cartesian-plan --grasp-controller joint --robot-dynamics gomp \
 --objects gomp_seen_001 gomp_seen_002 gomp_seen_004 gomp_seen_005 gomp_seen_006 gomp_seen_007 \
 --num-envs 6 --rounds "${ROUNDS:-12}" --horizon 3 --reverse-per-positive 0 --drop-mode support \
 --top-k 1 --min-hard-attempts 1 --proposal-repeats 3 --candidate-policy vertical --min-down 0 \
 --archive-mode labeled --case-envs 2 --case-rounds 2 --case-ppo-rounds 2 --case-fps 15 \
 --headless --enable_cameras --device "${DEVICE:-cuda:0}" --exit-on-complete --out "$OUT" "$@" 2>&1 | tee "$OUT/run.log"
