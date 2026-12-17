#!/usr/bin/env bash
# Independent Positive -> HARD replication on GOMP gomp_seen_002.
# Reuse the archived independent Positive by default; search again only if no saved reference is supplied.
# Transfer the previous physical HARD-producing action into the target support-tangent frame
# and runs the same six fixed-action amplitude levels. No PPO or training is started.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."

PY="${PYTHON_BIN:-python}"
OUT_ROOT="${OUT_ROOT:-reports/fexec_support_transfer_seen002_v1_$(date +%Y%m%d_%H%M%S)}"
ACTION_SPEC="${ACTION_SPEC:-reports/fexec_reverse_seen002_v1/pair_spec.json}"
FIRST_POSITIVE_ROUNDS="${FIRST_POSITIVE_ROUNDS:-60}"
POSITIVE_REFERENCE="${POSITIVE_REFERENCE:-reports/fexec_transfer_audit_seen002_v1/first_positive.json}"
MIN_FREE_GPU_MB="${MIN_FREE_GPU_MB:-10000}"
NUM_ENVS=6

if [[ -e "$OUT_ROOT" ]]; then
  echo "Output already exists: $OUT_ROOT"
  echo "Choose a fresh OUT_ROOT; previous evidence is never overwritten."
  exit 2
fi
if [[ ! -f "$ACTION_SPEC" ]]; then
  echo "Missing baseline physical action spec: $ACTION_SPEC"
  echo "Set ACTION_SPEC to the original HARD-producing pair_spec.json from fexec_reverse_seen002_v1."
  exit 2
fi
if (( FIRST_POSITIVE_ROUNDS < 1 || FIRST_POSITIVE_ROUNDS > 240 )); then
  echo "FIRST_POSITIVE_ROUNDS must be within [1, 240]."
  exit 2
fi

RAL_MUJOCO_ROOT="${RAL_MUJOCO_ROOT:-}"
ROBOT_URDF="${ROBOT_URDF:-}"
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
  echo "Cannot find SR5 URDF. Set ROBOT_URDF=/absolute/path/to/assembled_portable.urdf."
  exit 2
fi
ROBOT_URDF="$(readlink -f "$ROBOT_URDF")"
if [[ -z "$RAL_MUJOCO_ROOT" ]]; then
  echo "Cannot resolve RAL_MUJOCO_ROOT. Set it to the RAL_MuJoCo checkout."
  exit 2
fi

GRASPNET_PYTHON="${GRASPNET_PYTHON:-$HOME/miniconda3/envs/ral/bin/python}"
GRASPNET_ROOT="${GRASPNET_ROOT:-$RAL_MUJOCO_ROOT/third_party/graspnet-baseline}"
GRASPNET_CHECKPOINT="${GRASPNET_CHECKPOINT:-$GRASPNET_ROOT/checkpoint-rs.tar}"
if [[ ! -x "$GRASPNET_PYTHON" || ! -d "$GRASPNET_ROOT" || ! -f "$GRASPNET_CHECKPOINT" ]]; then
  echo "GraspNet preflight paths are invalid."
  echo "GRASPNET_PYTHON=$GRASPNET_PYTHON"
  echo "GRASPNET_ROOT=$GRASPNET_ROOT"
  echo "GRASPNET_CHECKPOINT=$GRASPNET_CHECKPOINT"
  exit 2
fi
test -f assets/gomp_manifest.json || { echo "Missing assets/gomp_manifest.json"; exit 2; }
test -f assets/sr5_contract.json || { echo "Missing assets/sr5_contract.json"; exit 2; }

mkdir -p "$OUT_ROOT/action_sweep"
exec > >(tee -a "$OUT_ROOT/run.log") 2>&1

bash -n "$0"
"$PY" -m py_compile \
  scripts/ral_isaac_state_collect.py \
  scripts/ral_isaac_state_bank.py \
  scripts/ral_isaac_joint_ik.py \
  scripts/ral_action_transfer.py \
  scripts/ral_action_transfer_smoke_test.py \
  scripts/ral_fexec_smoke_test.py
"$PY" scripts/ral_fexec_smoke_test.py
"$PY" scripts/ral_action_transfer_smoke_test.py

if command -v nvidia-smi >/dev/null 2>&1; then
  FREE_GPU_MB="$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  if [[ "$FREE_GPU_MB" =~ ^[0-9]+$ ]] && (( FREE_GPU_MB < MIN_FREE_GPU_MB )); then
    echo "GPU 0 has only ${FREE_GPU_MB} MiB free; need at least ${MIN_FREE_GPU_MB} MiB."
    echo "Wait for the current GPU workload to finish; do not terminate it blindly."
    exit 3
  fi
fi

echo "=== GraspNet preflight ==="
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
echo "Baseline action: $ACTION_SPEC"
echo "Output root: $OUT_ROOT"

COMMON_ARGS=(
  --robot-urdf "$ROBOT_URDF"
  --manifest assets/gomp_manifest.json
  --contract assets/sr5_contract.json
  --graspnet-python "$GRASPNET_PYTHON"
  --graspnet-root "$GRASPNET_ROOT"
  --graspnet-checkpoint "$GRASPNET_CHECKPOINT"
  --num-envs "$NUM_ENVS"
  --objects gomp_seen_002
  --drop-mode support
  --reverse-per-positive 0
  --min-hard-attempts 2
  --grasp-controller joint
  --robot-dynamics gomp
  --cartesian-plan
  --graspnet-collision-thresh .01
  --top-k 10
  --grasp-budget 30
  --width 640
  --height 480
  --headless
  --enable_cameras
  --device cuda:0
  --exit-on-complete
)

echo
echo "=== Select an independent physically verified Positive ==="
if [[ -n "$POSITIVE_REFERENCE" && -f "$POSITIVE_REFERENCE" ]]; then
  POSITIVE_PATH="$POSITIVE_REFERENCE"
  echo "Reusing saved Positive; no new search or duplicate collection:"
  echo "$POSITIVE_PATH"
  POSITIVE_IS_SAVED=1
else
  if [[ -n "$POSITIVE_REFERENCE" ]]; then
    echo "Saved Positive reference not found: $POSITIVE_REFERENCE"
    echo "Falling back to a fresh first-positive search."
  fi
  POSITIVE_OUT="$OUT_ROOT/positive_search"
  mkdir -p "$POSITIVE_OUT"
  echo "=== Phase 1: find an independent physically verified Positive ==="
  "$PY" -u scripts/ral_isaac_state_collect.py \
    "${COMMON_ARGS[@]}" \
    --rounds "$FIRST_POSITIVE_ROUNDS" \
    --seed 53173 \
    --first-positive \
    --archive-mode labeled \
    --out "$POSITIVE_OUT" \
    2>&1 | tee "$POSITIVE_OUT/run.log"

  if [[ -f "$POSITIVE_OUT/fatal.json" ]]; then
    echo "Positive search failed; inspect $POSITIVE_OUT/fatal.json and run.log."
    exit 2
  fi
  if [[ ! -f "$POSITIVE_OUT/first_positive.json" ]]; then
    echo "No independent Positive found within $FIRST_POSITIVE_ROUNDS rounds."
    echo "No action sweep was run. Inspect $POSITIVE_OUT/summary.json."
    exit 4
  fi
  POSITIVE_PATH="$POSITIVE_OUT/first_positive.json"
  POSITIVE_IS_SAVED=0
fi

"$PY" - "$POSITIVE_PATH" "$ACTION_SPEC" "$POSITIVE_IS_SAVED" <<'PY'
import json, sys
from pathlib import Path
reference_path = Path(sys.argv[1])
positive = json.load(open(reference_path, encoding="utf-8"))
action = json.load(open(sys.argv[2], encoding="utf-8"))
saved = sys.argv[3] == "1"
state = positive.get("state", {})
template = action.get("parent", {})
assert positive.get("protocol") == "ral_first_positive_v1"
assert state.get("label") == "POSITIVE" and state.get("physical_success") is True
assert state.get("successful_grasp")
assert state.get("state_id") != template.get("state_id"), "The target Positive must be independent of the action-template parent."
assert state.get("object_id") == template.get("object_id") == "gomp_seen_002"
assert state.get("asset_sha256") == template.get("asset_sha256"), "Object asset hash mismatch."
if not saved:
    summary = json.load(open(reference_path.parent / "summary.json", encoding="utf-8"))
    assert summary.get("status") == "FIRST_POSITIVE_FOUND"
    views = state.get("views", {})
    for view in ("wrist", "external"):
        relative = views.get(view)
        assert relative and (reference_path.parent / relative).is_file(), f"Missing archived {view} observation."
print("RAL_INDEPENDENT_POSITIVE_OK", state["state_id"], "saved_reference", saved, flush=True)
PY

echo
echo "=== Phase 2: support-constrained transfer and bounded amplitude sweep ==="
SWEEP_OUT="$OUT_ROOT/action_sweep"
"$PY" -u scripts/ral_isaac_state_collect.py \
  "${COMMON_ARGS[@]}" \
  --rounds 1 \
  --seed 63173 \
  --from-positive "$POSITIVE_PATH" \
  --action-spec "$ACTION_SPEC" \
  --amplitude-scales .5 .6 .7 .8 .9 1.0 \
  --archive-mode labeled \
  --points-only \
  --out "$SWEEP_OUT" \
  2>&1 | tee "$SWEEP_OUT/run.log"

if [[ -f "$SWEEP_OUT/fatal.json" ]]; then
  echo "Action sweep failed; inspect $SWEEP_OUT/fatal.json and run.log."
  exit 2
fi
if [[ ! -f "$SWEEP_OUT/amplitude_sweep_summary.json" ]]; then
  echo "Action sweep summary is missing; inspect $SWEEP_OUT/summary.json."
  exit 2
fi

"$PY" - "$SWEEP_OUT/amplitude_sweep_summary.json" <<'PY'
import json, sys
from pathlib import Path
data = json.load(open(sys.argv[1], encoding="utf-8"))
preflight_path = Path(sys.argv[1]).parent / "action_transfer_preflight.json"
preflight = json.load(open(preflight_path, encoding="utf-8")) if preflight_path.is_file() else {}
print("RAL_SUPPORT_TRANSFER_SWEEP_SUMMARY", json.dumps({
    "status": data.get("status"),
    "parent_state_id": data.get("parent_state_id"),
    "action_frame": data.get("action_frame"),
    "transfer_preflight_status": preflight.get("status"),
    "label_counts": data.get("label_counts"),
    "results": [{
        "scale": x.get("amplitude_scale"),
        "preflight": x.get("transfer_preflight_status"),
        "preflight_reasons": x.get("transfer_preflight_reasons"),
        "accepted": x.get("accepted"),
        "shift_m": x.get("shift_m"),
        "rotation_rad": x.get("rotation_rad"),
        "label": x.get("child_label"),
        "eligible_count": x.get("eligible_count"),
        "trial_statuses": [t.get("status") for t in x.get("trials", [])],
    } for x in data.get("results", [])],
}, ensure_ascii=False), flush=True)
PY

echo
echo "Support-constrained transfer collection complete."
echo "Positive reference: $POSITIVE_PATH"
echo "Amplitude results: $SWEEP_OUT/amplitude_sweep_summary.json"
echo "No PPO training was run."
