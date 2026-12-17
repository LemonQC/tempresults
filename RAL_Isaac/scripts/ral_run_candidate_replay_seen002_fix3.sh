#!/usr/bin/env bash
# Re-run the exact 15 recorded GOMP seen002 candidates with the v3 Cartesian
# planner/endpoint servo. No new GraspNet inference, pushing, or training.
set -euo pipefail
cd "$(dirname -- "\${BASH_SOURCE[0]}")/.."

PY="\${PYTHON_BIN:-python}"
INPUT="\${CANDIDATE_REPLAY:-reports/fexec_candidate_replay_audit_seen002_v1_20261217_1517/candidate_replay_input.json}"
OUT_ROOT="\${OUT_ROOT:-reports/fexec_candidate_replay_repair_seen002_v3_$(date +%Y%m%d_%H%M%S)}"
MIN_FREE_GPU_MB="\${MIN_FREE_GPU_MB:-8000}"
NUM_ENVS=1

if [[ -e "$OUT_ROOT" ]]; then
  echo "Output already exists: $OUT_ROOT"
  echo "Choose a fresh OUT_ROOT; previous evidence is never overwritten."
  exit 2
fi
if [[ ! -f "$INPUT" ]]; then
  echo "Missing recorded candidate input: $INPUT"
  exit 2
fi
test -f assets/gomp_manifest.json || { echo "Missing assets/gomp_manifest.json"; exit 2; }
test -f assets/sr5_contract.json || { echo "Missing assets/sr5_contract.json"; exit 2; }

RAL_MUJOCO_ROOT="\${RAL_MUJOCO_ROOT:-}"
ROBOT_URDF="\${ROBOT_URDF:-}"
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
if [[ -z "$RAL_MUJOCO_ROOT" || -z "$ROBOT_URDF" || ! -f "$ROBOT_URDF" ]]; then
  echo "Cannot resolve SR5 URDF. Set RAL_MUJOCO_ROOT and/or ROBOT_URDF."
  exit 2
fi
ROBOT_URDF="$(readlink -f "$ROBOT_URDF")"

GRASPNET_PYTHON="\${GRASPNET_PYTHON:-$HOME/miniconda3/envs/ral/bin/python}"
GRASPNET_ROOT="\${GRASPNET_ROOT:-$RAL_MUJOCO_ROOT/third_party/graspnet-baseline}"
GRASPNET_CHECKPOINT="\${GRASPNET_CHECKPOINT:-$GRASPNET_ROOT/checkpoint-rs.tar}"

mkdir -p "$OUT_ROOT"
exec > >(tee -a "$OUT_ROOT/run.log") 2>&1

bash -n "$0"
"$PY" -m py_compile \
  scripts/ral_isaac_state_collect.py \
  scripts/ral_isaac_state_bank.py \
  scripts/ral_isaac_tensor_executor.py \
  scripts/ral_isaac_joint_ik.py

"$PY" - "$INPUT" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
data = json.loads(p.read_text(encoding="utf-8"))
cases = data.get("cases")
assert data.get("protocol") == "ral_audited_candidate_replay_v1"
assert isinstance(cases, list) and len(cases) == 15
assert data.get("case_count") == 15
assert cases[0].get("case_id") == "positive_control"
assert (cases[0].get("source") or {}).get("kind") == "verified_positive_control"
assert all((x.get("candidate") or {}).get("tcp_local") for x in cases)
print("RAL_REPLAY_INPUT_OK", p, "cases", len(cases), flush=True)
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  FREE_GPU_MB="$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  if [[ "$FREE_GPU_MB" =~ ^[0-9]+$ ]] && (( FREE_GPU_MB < MIN_FREE_GPU_MB )); then
    echo "GPU 0 has only \${FREE_GPU_MB} MiB free; need at least $MIN_FREE_GPU_MB MiB."
    echo "Wait for the current GPU workload to finish; do not terminate it blindly."
    exit 3
  fi
fi

echo "Robot URDF: $ROBOT_URDF"
echo "Candidate input: $INPUT"
echo "Output root: $OUT_ROOT"
echo "Controller: joint + GOMP dynamics + adaptive Cartesian plan v3"
echo "GraspNet inference: disabled (recorded candidates only)"
echo "Training/pushing: disabled"

"$PY" -u scripts/ral_isaac_state_collect.py \
  --robot-urdf "$ROBOT_URDF" \
  --manifest assets/gomp_manifest.json \
  --contract assets/sr5_contract.json \
  --graspnet-python "$GRASPNET_PYTHON" \
  --graspnet-root "$GRASPNET_ROOT" \
  --graspnet-checkpoint "$GRASPNET_CHECKPOINT" \
  --num-envs "$NUM_ENVS" \
  --objects gomp_seen_002 \
  --grasp-controller joint \
  --robot-dynamics gomp \
  --cartesian-plan \
  --candidate-replay "$INPUT" \
  --rounds 1 \
  --top-k 10 \
  --grasp-budget 30 \
  --min-hard-attempts 2 \
  --width 640 \
  --height 480 \
  --archive-mode key \
  --headless \
  --enable_cameras \
  --device cuda:0 \
  --exit-on-complete \
  --out "$OUT_ROOT" \
  2>&1 | tee "$OUT_ROOT/isaac_replay.log"

"$PY" - "$OUT_ROOT" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
result_path = out / "candidate_replay_result.json"
assert result_path.is_file(), f"Missing {result_path}"
result = json.loads(result_path.read_text(encoding="utf-8"))
assert result.get("status") == "COMPLETE", result.get("status")
assert result.get("control_gate_passed") is True, "Positive Control did not pass"
assert result.get("case_count") == result.get("completed_cases") == 15
assert result.get("matched_pose_count") == 15
assert result.get("physical_success_count", 0) >= 1
assert result.get("no_graspnet_inference") is True
assert result.get("graspnet_daemon_started") is False
assert result.get("training") is False

positive = result["cases"][0]["trial"]
assert positive["status"] == "PHYSICAL_GRASP_SUCCESS"
assert positive["physical_success"] is True
assert positive.get("close_force_trace"), "Missing close-force diagnostics"
assert positive.get("hold_force_trace"), "Missing hold/slip diagnostics"

detail_path = out / result["cases"][0]["detail_file"]
detail = json.loads(detail_path.read_text(encoding="utf-8"))
stages = {x["phase"]: x for x in detail.get("stages", [])}
for phase in ("pregrasp", "approach", "lift"):
    assert phase in stages, f"Missing {phase} phase"
    stage = stages[phase]
    for key in ("plan_attempts", "plan_records", "endpoint_servo_steps",
                "contact_samples", "max_object_displacement_m"):
        assert key in stage, f"{phase}: missing {key}"
for phase in ("pregrasp", "approach"):
    samples = stages[phase].get("tracking_samples", [])
    assert any("joint_position_error_rad" in x for x in samples), \
        f"{phase}: missing per-joint tracking residuals"

print("RAL_REPLAY_REPAIR_V3_PASS")
print(json.dumps({
    "status": result["status"],
    "control_gate_passed": result["control_gate_passed"],
    "case_count": result["case_count"],
    "physical_success_count": result["physical_success_count"],
    "status_counts": result["status_counts"],
    "positive_close_forces_n": positive.get("close_forces_n"),
    "positive_lift_m": positive.get("lift_m"),
    "positive_hold_steps": positive.get("hold_steps"),
    "pregrasp_plan_attempts": stages["pregrasp"].get("plan_attempts"),
    "approach_plan_attempts": stages["approach"].get("plan_attempts"),
    "pregrasp_endpoint_servo_steps": stages["pregrasp"].get("endpoint_servo_steps"),
    "approach_endpoint_servo_steps": stages["approach"].get("endpoint_servo_steps"),
}, ensure_ascii=False), flush=True)
PY

echo
echo "Candidate replay repair v3 completed."
echo "Full evidence: $OUT_ROOT"
echo "No PPO training, pushing, or new GraspNet inference was run."
