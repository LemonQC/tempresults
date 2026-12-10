#!/usr/bin/env bash
# Run from RAL_MuJoCo, existing ral environment. One GPU, one training process.
set -euo pipefail
STAGE="${1:-train}"
SCENE="${RAL_SCENE:-m3_seen_011}"
SOURCE="${RAL_RESUME_FROM:-outputs/ral_dynamic_positive_${SCENE}}"
if [[ "$STAGE" == resume ]]; then
  OUT="${RAL_DYNAMIC_OUT:-${SOURCE}_resume1}"
else
  OUT="${RAL_DYNAMIC_OUT:-outputs/ral_dynamic_positive_${SCENE}}"
fi
BASE="outputs/ral_positive_ppo_$SCENE"
DATASET="outputs/ral_graspnet_dataset/$SCENE/dataset.npz"
UNTIL="${RAL_UNTIL:-$(TZ=Asia/Shanghai date -d 'tomorrow 09:00' +%FT%T%:z)}"
ENVS="${RAL_ENVS:-2048}"
UPDATES="${RAL_UPDATES:-10000}"
WARM="${RAL_WARMSTART:-outputs/ral_positive_long_${SCENE}_e2048_u250_v10_mb2048/reverse/policy.pt}"
export PYTHONPATH="$PWD/.deps/upstream-mj-v1:$PWD/.deps/mjwarp-3.5-v1:$PWD:${PYTHONPATH:-}"
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m py_compile scripts/ral_dynamic_positive.py scripts/ral_direct_first_audit.py
case "$STAGE" in
  train|resume)
    [[ ! -e "$OUT" ]] || { echo "Existing experiment: $OUT. Use a new RAL_DYNAMIC_OUT." >&2; exit 2; }
    for F in "$BASE/config.json" "$BASE/frozen_pool.npz" "$DATASET"; do
      [[ -f "$F" ]] || { echo "Missing $F" >&2; exit 2; }
    done
    ARGS=(--base "$BASE" --dataset "$DATASET" --out "$OUT" --until "$UNTIL"
      --envs "$ENVS" --updates "$UPDATES" --eval-every 25 --verify-every 10
      --verify-count 4 --max-checks 800 --reserve-minutes 10)
    if [[ "$STAGE" == resume ]]; then
      for F in config.json reverse/policy.pt reverse/training_history.json positive_bank.npz dynamic_reset_pool.npz; do
        [[ -f "$SOURCE/$F" ]] || { echo "Missing resume artifact: $SOURCE/$F" >&2; exit 2; }
      done
      ARGS+=(--resume-from "$SOURCE")
    elif [[ "$WARM" != none ]]; then
      [[ -f "$WARM" ]] || { echo "Missing warm-start $WARM; set RAL_WARMSTART=none for fresh start." >&2; exit 2; }
      ARGS+=(--warmstart "$WARM")
    fi
    echo "RAL_OVERNIGHT_CONFIG until=$UNTIL envs=$ENVS out=$OUT warmstart=$WARM"
    python -X faulthandler -u scripts/ral_dynamic_positive.py "${ARGS[@]}"
    if [[ -f "$OUT/reverse/eval_poses.npz" ]]; then
      python -u scripts/ral_direct_first_audit.py --run "$OUT" --dataset "$DATASET" \
        --out "$OUT/direct_first" --modes reverse --until "$UNTIL"
    else
      echo "No final rollout available; actual test audit not started."
    fi
    ;;
  audit)
    AUDIT_OUT="${RAL_AUDIT_OUT:-$OUT/direct_first_manual}"
    python -u scripts/ral_direct_first_audit.py --run "$OUT" --dataset "$DATASET" \
      --out "$AUDIT_OUT" --modes reverse
    ;;
  *) echo "Usage: bash scripts/ral_dynamic_overnight.sh {train|resume|audit}" >&2; exit 2;;
esac
