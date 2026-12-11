#!/usr/bin/env bash
# Engineering only: no state bank, learning, or object teleport during execution.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
MODE="${1:-all}"
ROOT="${OUT:-datasets/tensor_platform_v1}"
PY="${PYTHON_BIN:-python}"
case "$MODE" in all|vision|scale) ;; *) echo "Use all, vision or scale"; exit 2;; esac
mkdir -p "$ROOT"
"$PY" -m compileall -q scripts/ral_isaac_state_collect.py scripts/ral_isaac_state_bank.py scripts/ral_isaac_tensor_executor.py scripts/ral_isaac_batch_foundation.py scripts/ral_isaac_joint_ik.py
COMMON=(--robot-urdf ../RAL_MuJoCo/RobotSR5/source/assembled_portable.urdf
  --foundation-test --cartesian-plan --tensor-executor --objects gomp_seen_007
  --drop-mode support --reverse-per-positive 0
  --grasp-controller joint --robot-dynamics gomp
  --graspnet-collision-thresh .01 --candidate-policy vertical --min-down 0 --top-k 10
  --archive-mode labeled --width 640 --height 480
  --headless --device cuda:0 --exit-on-complete)
run() {
  local name="$1"; shift
  local dest="$ROOT/$name"
  if [[ -e "$dest/launch.json" ]]; then
    if [[ "$name" == vision ]]; then
      summary="$dest/foundation_summary.json"
    else
      summary="$dest/batch_foundation_summary.json"
    fi
    if [[ -f "$summary" ]] && "$PY" -c 'import json,sys; x=json.load(open(sys.argv[1]));sys.exit(0 if x["status"] in ("COMPLETE","FOUNDATION_TEST_COMPLETE","MOTION_GATE_FAILED","MANUAL_GRASP_GATE_FAILED") else 1)' "$summary"; then
      echo "Existing completed test: $dest; keep it unchanged"; return 0
    fi
    echo "Incomplete test exists: $dest. Use a new OUT path or move that directory aside."; return 1
  fi
  mkdir -p "$dest"
  echo "===== $name ====="
  local rc=0
  "$PY" -u scripts/ral_isaac_state_collect.py "${COMMON[@]}" "$@" --out "$dest" 2>&1 | tee "$dest/run.log" || rc=$?
  echo "$rc" > "$dest/exit_code.txt"
  if [[ "$name" == vision ]]; then
    summary="$dest/foundation_summary.json"
  else
    summary="$dest/batch_foundation_summary.json"
  fi
  if [[ -f "$dest/fatal.json" || ! -f "$summary" ]]; then
    echo "Runtime failure: inspect $dest/run.log and fatal.json; stopping"; return 1
  fi
  if ! "$PY" -c 'import json,sys; x=json.load(open(sys.argv[1]));sys.exit(0 if x["status"] in ("COMPLETE","FOUNDATION_TEST_COMPLETE","MOTION_GATE_FAILED","MANUAL_GRASP_GATE_FAILED") else 1)' "$summary"; then
    echo "Incomplete report: $summary"; return 1
  fi
  echo "Test complete: $name (exit $rc, inspect gate result)"
}
# Vision and scale are independent; low grasp score is a report, not a crash.
if [[ "$MODE" != scale ]]; then
  run vision --num-envs 8 --rounds 4 --seed 8173 --proposal-repeats 3 \
    --enable_cameras --case-envs 1 --case-rounds 2 --case-fps 20
fi
if [[ "$MODE" != vision ]]; then
  for n in 32 128 512; do
    run "physics_${n}" --batch-foundation --num-envs "$n" --rounds 2 --seed 9173
  done
fi
echo "Reports saved under $ROOT"
