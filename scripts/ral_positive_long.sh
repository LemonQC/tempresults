#!/usr/bin/env bash
# Long matched training from the already frozen M1 pool. Run from RAL_MuJoCo.
# Does not overwrite the original 32-world experiment.
set -euo pipefail
STAGE="${1:-train}"
SCENE="${2:-m3_seen_011}"
ENVS="${RAL_ENVS:-256}"
UPDATES="${RAL_UPDATES:-500}"
EVAL_EVERY="${RAL_EVAL_EVERY:-50}"
MINIBATCH="${RAL_MINIBATCH:-256}"
CURRICULUM_GATE="${RAL_CURRICULUM_GATE:-legacy}"
BASE="outputs/ral_positive_ppo_$SCENE"
OUT="outputs/ral_positive_long_${SCENE}_e${ENVS}_u${UPDATES}_v${EVAL_EVERY}"
if [[ "$MINIBATCH" != 256 ]]; then OUT="${OUT}_mb${MINIBATCH}"; fi
if [[ "$CURRICULUM_GATE" != legacy ]]; then OUT="${OUT}_gate${CURRICULUM_GATE}"; fi
DATASET="outputs/ral_graspnet_dataset/$SCENE/dataset.npz"
export PYTHONPATH="$PWD/.deps/upstream-mj-v1:$PWD/.deps/mjwarp-3.5-v1:$PWD:${PYTHONPATH:-}"
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m py_compile scripts/ral_positive_ppo.py scripts/ral_direct_first_audit.py
ARGS=(--dataset "$DATASET" --out "$OUT" --device cuda:0 --envs "$ENVS"
    --updates "$UPDATES" --steps 32 --extra-drops 96 --reverse-fraction 0.7
    --seed 31 --eval-every "$EVAL_EVERY" --minibatch "$MINIBATCH" --curriculum-gate "$CURRICULUM_GATE")
case "$STAGE" in
  train)
    if [[ -e "$OUT" ]]; then echo "Existing run: $OUT; do not overwrite evidence" >&2; exit 2; fi
    for F in config.json frozen_pool.npz pool_report.json; do
      [[ -f "$BASE/$F" ]] || { echo "Missing $BASE/$F" >&2; exit 2; }
    done
    mkdir -p "$OUT"
    cp "$BASE"/{config.json,frozen_pool.npz,pool_report.json} "$OUT/"
    if [[ -f "$BASE/coverage.json" ]]; then cp "$BASE/coverage.json" "$OUT/"; fi
    echo "RAL_LONG_BUDGET envs=$ENVS updates=$UPDATES steps=32 minibatch=$MINIBATCH per_mode=$((ENVS*UPDATES*32)) both=$((2*ENVS*UPDATES*32)) eval_every=$EVAL_EVERY curriculum_gate=$CURRICULUM_GATE"
    python -u scripts/ral_positive_ppo.py "${ARGS[@]}" --stage train 2>&1 | tee "${OUT##*/}_train.log"
    ;;
  audit)
    [[ -f "$OUT/summary.json" && -f "$OUT/reverse/eval_poses.npz" ]] || { echo "Both training modes must finish first" >&2; exit 2; }
    python -u scripts/ral_direct_first_audit.py --run "$OUT" --dataset "$DATASET" \
      --out "$OUT/direct_first" 2>&1 | tee "${OUT##*/}_audit.log"
    ;;
  *) echo "Usage: bash scripts/ral_positive_long.sh {train|audit} [scene]" >&2; exit 2;;
esac
