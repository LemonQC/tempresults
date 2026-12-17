#!/usr/bin/env bash
# Small-scale GOMP multi-object data pilot + candidate-conditioned F_exec learner.
# Run from RAL_Isaac; activate the existing Isaac Lab environment first.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."

OUT="${OUT:-datasets/fexec_pilot_v1}"
CKPT="${CKPT:-checkpoints/fexec_pilot_v1}"
ROUNDS="${ROUNDS:-12}"
PY="${PYTHON_BIN:-python}"
COLLECTION_MODE="${COLLECTION_MODE:-random}"
POSITIVE_REFERENCE="${POSITIVE_REFERENCE:-}"
OBJECT_ID="${OBJECT_ID:-}"
NUM_ENVS="${NUM_ENVS:-6}"
SKIP_TRAINING="${SKIP_TRAINING:-0}"
EPOCHS="${FEXEC_EPOCHS:-60}"
POINTS="${FEXEC_POINTS:-512}"
MIN_PER_CLASS="${FEXEC_MIN_PER_CLASS:-8}"

if [[ -e "$OUT/collection_config.json" || -e "$OUT/launch.json" || -e "$OUT/run.log" ]]; then
  echo "Output already exists: $OUT"
  echo "Choose a fresh OUT path to preserve previous evidence."
  exit 2
fi
if [[ -e "$CKPT/best.pt" || -e "$CKPT/training_summary.json" || -e "$CKPT/train.log" || -e "$CKPT/data_audit.json" ]]; then
  echo "Checkpoint output already contains prior evidence: $CKPT"
  echo "Choose a fresh CKPT path to avoid overwriting it."
  exit 2
fi
# Resolve the SR5 source repo from either a sibling checkout or a repo-local copy.
# Override ROBOT_URDF or RAL_MUJOCO_ROOT when the workstation uses another layout.
RAL_MUJOCO_ROOT="${RAL_MUJOCO_ROOT:-}"
ROBOT_URDF="${ROBOT_URDF:-}"
# Resolve the external checkout once, then use it consistently for robot and GraspNet assets.
if [[ -z "$RAL_MUJOCO_ROOT" ]]; then
  for root in ../RAL_MuJoCo ../../RAL_MuJoCo; do
    if [[ -f "$root/RobotSR5/source/assembled_portable.urdf" ]]; then
      RAL_MUJOCO_ROOT="$(readlink -f "$root")"
      break
    fi
  done
fi
if [[ -z "$ROBOT_URDF" && -n "$RAL_MUJOCO_ROOT" ]]; then
  ROBOT_URDF="$RAL_MUJOCO_ROOT/RobotSR5/source/assembled_portable.urdf"
fi
if [[ -z "$ROBOT_URDF" || ! -f "$ROBOT_URDF" ]]; then
  echo "Cannot find SR5 URDF. Checked ../RAL_MuJoCo and ../../RAL_MuJoCo."
  echo "Set ROBOT_URDF=/absolute/path/to/assembled_portable.urdf and retry."
  exit 2
fi
ROBOT_URDF="$(readlink -f "$ROBOT_URDF")"
if [[ -z "$RAL_MUJOCO_ROOT" ]]; then
  echo "Cannot resolve RAL_MUJOCO_ROOT for GraspNet assets."
  echo "Set RAL_MUJOCO_ROOT=/absolute/path/to/RAL_MuJoCo and retry."
  exit 2
fi
GRASPNET_PYTHON="${GRASPNET_PYTHON:-$HOME/miniconda3/envs/ral/bin/python}"
GRASPNET_ROOT="${GRASPNET_ROOT:-$RAL_MUJOCO_ROOT/third_party/graspnet-baseline}"
GRASPNET_CHECKPOINT="${GRASPNET_CHECKPOINT:-$GRASPNET_ROOT/checkpoint-rs.tar}"
if [[ ! -x "$GRASPNET_PYTHON" ]]; then
  echo "GraspNet Python is missing or not executable: $GRASPNET_PYTHON"
  echo "Set GRASPNET_PYTHON=/absolute/path/to/GraspNet/environment/bin/python."
  exit 2
fi
if [[ ! -d "$GRASPNET_ROOT" ]]; then
  echo "GraspNet source directory is missing: $GRASPNET_ROOT"
  echo "Set GRASPNET_ROOT=/absolute/path/to/graspnet-baseline."
  exit 2
fi
if [[ ! -f "$GRASPNET_CHECKPOINT" ]]; then
  echo "GraspNet checkpoint is missing: $GRASPNET_CHECKPOINT"
  echo "Set GRASPNET_CHECKPOINT=/absolute/path/to/checkpoint-rs.tar."
  exit 2
fi
test -f assets/gomp_manifest.json || { echo "Missing official GOMP manifest: $PWD/assets/gomp_manifest.json"; exit 2; }
mkdir -p "$OUT" "$CKPT"

bash -n "$0"
"$PY" -m py_compile \
  scripts/ral_isaac_state_collect.py \
  scripts/ral_isaac_state_bank.py \
  scripts/ral_isaac_joint_ik.py \
  scripts/ral_train_fexec.py \
  scripts/ral_fexec_smoke_test.py \
  scripts/ral_make_positive_reference.py
"$PY" scripts/ral_fexec_smoke_test.py

# Avoid starting Isaac Sim while another job occupies most of the 4090.
MIN_FREE_GPU_MB="${MIN_FREE_GPU_MB:-10000}"
if command -v nvidia-smi >/dev/null 2>&1; then
  FREE_GPU_MB="$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  if [[ "$FREE_GPU_MB" =~ ^[0-9]+$ ]] && (( FREE_GPU_MB < MIN_FREE_GPU_MB )); then
    echo "GPU 0 has only ${FREE_GPU_MB} MiB free; this pilot requires at least ${MIN_FREE_GPU_MB} MiB."
    echo "Check nvidia-smi and wait for the existing GPU job to finish; do not kill it blindly."
    exit 3
  fi
fi

# Load the exact GraspNet provider and checkpoint before launching Isaac Sim.
# This catches path, Python-package, CUDA-extension and checkpoint errors cheaply.
echo "=== GraspNet preflight (before Isaac Sim) ==="
PYTHONPATH="$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}" "$GRASPNET_PYTHON" - "$GRASPNET_ROOT" "$GRASPNET_CHECKPOINT" <<'PY'
import argparse, sys
from ral_isaac_graspnet_worker import GraspNetProvider
args = argparse.Namespace(
    graspnet_root=sys.argv[1],
    graspnet_checkpoint=sys.argv[2],
    graspnet_device="cuda:0",
    graspnet_points=20000,
    grasp_budget=30,
    graspnet_collision_thresh=0.01,
)
provider = GraspNetProvider(args)
print("RAL_GRASPNET_PREFLIGHT_OK", provider.identity, flush=True)
PY

echo "SR5 URDF: $ROBOT_URDF"
echo "RAL_MUJOCO_ROOT: $RAL_MUJOCO_ROOT"
echo "GraspNet Python: $GRASPNET_PYTHON"
echo "GraspNet root: $GRASPNET_ROOT"
echo "GraspNet checkpoint: $GRASPNET_CHECKPOINT"
echo "=== F_exec v1 collection ==="

COLLECT_ARGS=(
  --robot-urdf "$ROBOT_URDF"
  --graspnet-python "$GRASPNET_PYTHON"
  --graspnet-root "$GRASPNET_ROOT"
  --graspnet-checkpoint "$GRASPNET_CHECKPOINT"
  --num-envs "$NUM_ENVS" --rounds "$ROUNDS" --seed 12173
  --drop-mode support --reverse-per-positive 0 --min-hard-attempts 2
  --grasp-controller joint --robot-dynamics gomp --cartesian-plan
  --graspnet-collision-thresh .01 --top-k 10 --grasp-budget 30
  --archive-mode labeled --points-only --width 640 --height 480
  --headless --enable_cameras --device cuda:0
  --out "$OUT" --exit-on-complete
)
case "$COLLECTION_MODE" in
  random)
    COLLECT_ARGS+=(--objects gomp_seen_000 gomp_seen_001 gomp_seen_002 gomp_seen_003 gomp_seen_004 gomp_seen_005)
    echo "Mode: random-state baseline | worlds: $NUM_ENVS | rounds: $ROUNDS"
    ;;
  physical_reverse)
    if [[ -z "$POSITIVE_REFERENCE" || ! -f "$POSITIVE_REFERENCE" ]]; then
      echo "Set POSITIVE_REFERENCE to a verified ral_first_positive_v1 JSON file."
      exit 2
    fi
    if [[ -z "$OBJECT_ID" ]]; then
      echo "Set OBJECT_ID to the object ID in the verified positive reference."
      exit 2
    fi
    if (( NUM_ENVS > 6 || ROUNDS > 4 )); then
      echo "Physical-reverse pilot is bounded to at most 6 worlds and 4 rounds."
      exit 2
    fi
    COLLECT_ARGS+=(--objects "$OBJECT_ID" --from-positive "$POSITIVE_REFERENCE")
    echo "Mode: physical reverse from verified positive | object: $OBJECT_ID | worlds: $NUM_ENVS | max rounds: $ROUNDS"
    ;;
  *)
    echo "COLLECTION_MODE must be random or physical_reverse."
    exit 2
    ;;
esac

"$PY" -u scripts/ral_isaac_state_collect.py "${COLLECT_ARGS[@]}" 2>&1 | tee "$OUT/run.log"

if [[ -f "$OUT/fatal.json" ]]; then
  echo "Collection failed; inspect $OUT/fatal.json and $OUT/run.log"
  exit 2
fi
if [[ ! -f "$OUT/positive_bank.json" || ! -f "$OUT/hard_state_bank.json" ]]; then
  echo "Collection did not produce both label banks; inspect $OUT/summary.json"
  exit 2
fi

if [[ "$SKIP_TRAINING" == "1" ]]; then
  echo "F_exec training skipped by request; collection evidence is preserved in $OUT."
else
  echo "=== F_exec v1 candidate-level training ==="
  "$PY" -u scripts/ral_train_fexec.py \
    --dataset "$OUT" --out "$CKPT" \
    --epochs "$EPOCHS" --points "$POINTS" \
    --min-per-class "$MIN_PER_CLASS" --device cuda:0 --threads 2 \
    2>&1 | tee "$CKPT/train.log"
fi

echo "Collection summary: $OUT/summary.json"
echo "F_exec data audit:   $CKPT/data_audit.json"
echo "F_exec train report: $CKPT/training_summary.json"
echo "Checkpoint (only if data gate passes): $CKPT/best.pt"
