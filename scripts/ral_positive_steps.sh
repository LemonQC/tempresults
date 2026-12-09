#!/usr/bin/env bash
# Run from the existing RAL_MuJoCo root with conda environment ral active.
# Deliberately run ONE milestone at a time. Never auto-train after prepare.
set -euo pipefail
STAGE="${1:-audit}"
SCENE="${2:-m3_seen_011}"
DATA_ROOT="outputs/ral_graspnet_dataset"
DATASET="$DATA_ROOT/$SCENE/dataset.npz"
OUT="outputs/ral_positive_ppo_$SCENE"
export PYTHONPATH="$PWD/.deps/upstream-mj-v1:$PWD/.deps/mjwarp-3.5-v1:$PWD:${PYTHONPATH:-}"
export MUJOCO_GL=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ ! -f scripts/ral_positive_ppo.py || ! -f scripts/ral_positive_coverage.py ]]; then
    echo "Copy current scripts from tempresults to RAL_MuJoCo/scripts first" >&2
    exit 2
fi
python -m py_compile scripts/ral_positive_ppo.py scripts/ral_positive_coverage.py
if [[ "$STAGE" == "audit" ]]; then
    python -u scripts/ral_positive_coverage.py --dataset-root "$DATA_ROOT" \
        --out outputs/ral_positive_coverage/collected.json 2>&1 | tee ral_positive_coverage.log
    exit
fi
if [[ ! -f "$DATASET" ]]; then echo "Missing dataset $DATASET" >&2; exit 2; fi
ENVS="${RAL_ENVS:-128}"
UPDATES="${RAL_UPDATES:-100}"
# Keep preparation at its original 32-world setting by default. Reuse its pool.
if [[ "$STAGE" == "prepare" ]]; then ENVS="${RAL_PREP_ENVS:-32}"; fi
ARGS=(--dataset "$DATASET" --out "$OUT" --device cuda:0 --envs "$ENVS"
    --updates "$UPDATES" --steps 32 --extra-drops 96 --reverse-fraction 0.7 --seed 31)
if [[ "$STAGE" == "train" ]]; then
    echo "RAL_BUDGET envs=$ENVS updates=$UPDATES steps=32 transitions_per_mode=$((ENVS*UPDATES*32)) both=$((2*ENVS*UPDATES*32))"
fi
case "$STAGE" in
    prepare)
        python -u scripts/ral_positive_ppo.py "${ARGS[@]}" --stage prepare \
            2>&1 | tee "ral_positive_ppo_${SCENE}_prepare.log"
        python -u scripts/ral_positive_coverage.py --dataset "$DATASET" \
            --frozen-pool "$OUT/frozen_pool.npz" \
            --out "$OUT/coverage.json" 2>&1 | tee "ral_positive_ppo_${SCENE}_coverage.log"
        ;;
    train|verify)
        python -u scripts/ral_positive_ppo.py "${ARGS[@]}" --stage "$STAGE" \
            2>&1 | tee "ral_positive_ppo_${SCENE}_${STAGE}.log"
        ;;
    *) echo "Usage: bash scripts/ral_positive_steps.sh {audit|prepare|train|verify} [m3_seen_011]" >&2; exit 2 ;;
esac
