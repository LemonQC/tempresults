#!/usr/bin/env bash
# Paired five-case diagnostic replay with parked-target motion counterfactual:
# - same recorded poses/candidates as v3
# - half-speed Cartesian joint interpolation
# - runtime PhysX-vs-model Jacobian and predicted-vs-actual DLS telemetry
# No new GraspNet inference, pushing, or training.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."

PY="${PYTHON_BIN:-python}"
SOURCE_INPUT="${CANDIDATE_REPLAY:-reports/fexec_candidate_replay_audit_seen002_v1_20261217_1517/candidate_replay_input.json}"
OUT_ROOT="${OUT_ROOT:-reports/fexec_candidate_replay_contact_counterfactual_seen002_v5_$(date +%Y%m%d_%H%M%S)}"
CARTESIAN_SPEED_SCALE="${CARTESIAN_SPEED_SCALE:-0.5}"
MIN_FREE_GPU_MB="${MIN_FREE_GPU_MB:-8000}"
NUM_ENVS=1
SELECTED_CASES="positive_control,candidate_0001,candidate_0006,candidate_0008,candidate_0012"

if [[ -e "$OUT_ROOT" ]]; then
  echo "Output already exists: $OUT_ROOT"
  echo "Choose a fresh OUT_ROOT; previous evidence is never overwritten."
  exit 2
fi
if [[ ! -f "$SOURCE_INPUT" ]]; then
  echo "Missing recorded candidate input: $SOURCE_INPUT"
  exit 2
fi
test -f assets/gomp_manifest.json || { echo "Missing assets/gomp_manifest.json"; exit 2; }
test -f assets/sr5_contract.json || { echo "Missing assets/sr5_contract.json"; exit 2; }
"$PY" - "$CARTESIAN_SPEED_SCALE" <<'PY'
import sys
x=float(sys.argv[1])
assert 0.1 <= x <= 1.0, "CARTESIAN_SPEED_SCALE must be within [0.1, 1.0]"
PY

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
if [[ -z "$RAL_MUJOCO_ROOT" || -z "$ROBOT_URDF" || ! -f "$ROBOT_URDF" ]]; then
  echo "Cannot resolve SR5 URDF. Set RAL_MUJOCO_ROOT and/or ROBOT_URDF."
  exit 2
fi
ROBOT_URDF="$(readlink -f "$ROBOT_URDF")"

GRASPNET_PYTHON="${GRASPNET_PYTHON:-$HOME/miniconda3/envs/ral/bin/python}"
GRASPNET_ROOT="${GRASPNET_ROOT:-$RAL_MUJOCO_ROOT/third_party/graspnet-baseline}"
GRASPNET_CHECKPOINT="${GRASPNET_CHECKPOINT:-$GRASPNET_ROOT/checkpoint-rs.tar}"

mkdir -p "$OUT_ROOT"
exec > >(tee -a "$OUT_ROOT/run.log") 2>&1
FILTERED_INPUT="$OUT_ROOT/candidate_replay_input_v5.json"

bash -n "$0"
"$PY" -m py_compile \
  scripts/ral_isaac_state_collect.py \
  scripts/ral_isaac_state_bank.py \
  scripts/ral_isaac_tensor_executor.py \
  scripts/ral_isaac_joint_ik.py

"$PY" - "$SOURCE_INPUT" "$FILTERED_INPUT" <<'PY'
import json, sys
from pathlib import Path
src, dst = map(Path, sys.argv[1:])
data = json.loads(src.read_text(encoding="utf-8"))
assert data.get("protocol") == "ral_audited_candidate_replay_v1"
selected = ["positive_control", "candidate_0001", "candidate_0006",
            "candidate_0008", "candidate_0012"]
by_id = {x["case_id"]: x for x in data.get("cases", [])}
assert all(x in by_id for x in selected)
cases = [by_id[x] for x in selected]
assert (cases[0].get("source") or {}).get("kind") == "verified_positive_control"
assert all((x.get("candidate") or {}).get("tcp_local") for x in cases)
data["cases"] = cases
data["case_count"] = len(cases)
data["positive_control_count"] = 1
data["recorded_candidate_count"] = len(cases) - 1
data["case_order"] = "positive control first, then selected diagnostic cases in explicit v5 order"
dst.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("RAL_REPLAY_INPUT_OK", dst, "cases", selected, flush=True)
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  FREE_GPU_MB="$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  if [[ "$FREE_GPU_MB" =~ ^[0-9]+$ ]] && (( FREE_GPU_MB < MIN_FREE_GPU_MB )); then
    echo "GPU 0 has only ${FREE_GPU_MB} MiB free; need at least $MIN_FREE_GPU_MB MiB."
    echo "Wait for the current GPU workload to finish; do not terminate it blindly."
    exit 3
  fi
fi

echo "Robot URDF: $ROBOT_URDF"
echo "Source candidates: $SOURCE_INPUT"
echo "Selected cases: $SELECTED_CASES"
echo "Cartesian speed scale: $CARTESIAN_SPEED_SCALE"
echo "Output root: $OUT_ROOT"
echo "Controller: joint + GOMP dynamics + v4 motion with v5 parked-target counterfactual"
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
  --cartesian-speed-scale "$CARTESIAN_SPEED_SCALE" \
  --candidate-replay "$FILTERED_INPUT" \
  --contact-counterfactual \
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

"$PY" - "$OUT_ROOT" "$CARTESIAN_SPEED_SCALE" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
speed = float(sys.argv[2])
result_path = out / "candidate_replay_result.json"
assert result_path.is_file(), f"Missing {result_path}"
result = json.loads(result_path.read_text(encoding="utf-8"))
assert result.get("status") == "COMPLETE", result.get("status")
assert result.get("control_gate_passed") is True, "Positive Control did not pass"
assert result.get("case_count") == result.get("completed_cases") == 5
assert result.get("matched_pose_count") == 5
assert result.get("physical_success_count", 0) >= 1
assert result.get("no_graspnet_inference") is True
assert result.get("graspnet_daemon_started") is False
assert result.get("training") is False
config = json.loads((out / "collection_config.json").read_text(encoding="utf-8"))
assert abs(config.get("cartesian_speed_scale", -1) - speed) < 1e-9
assert config.get("cartesian_runtime_servo_audit") == \
       "physx_vs_model_jacobian_and_predicted_actual_delta_v1"

assert config.get("contact_counterfactual_protocol") == "parked_target_same_candidate_motion_only_v1"
positive = result["cases"][0]["trial"]
assert positive["status"] == "PHYSICAL_GRASP_SUCCESS"
assert positive["physical_success"] is True
assert positive.get("close_force_trace"), "Missing close-force diagnostics"
assert positive.get("hold_force_trace"), "Missing hold/slip diagnostics"

summaries = []
paired = []
for case in result["cases"]:
    detail_path = out / case["detail_file"]
    detail = json.loads(detail_path.read_text(encoding="utf-8"))
    stages = {x["phase"]: x for x in detail.get("stages", [])}
    cf = case.get("contact_counterfactual")
    assert cf and cf.get("diagnostic_only") is True, f"{case['case_id']}: missing paired diagnostic"
    paired.append({"case_id": case["case_id"], "physical_status": case["trial"]["status"],
        "physical_phases": [{k: stage.get(k) for k in ("phase","success","plan_success","steps","final_position_error_m","final_rotation_error_rad","peak_target_contact_forces_n","first_target_contact_step","max_object_displacement_m","endpoint_servo_steps")} for stage in stages.values()],
        "parked": cf})
    servo_records = []
    tracking_records = []
    for stage in stages.values():
        for sample in stage.get("tracking_samples", []):
            track = sample.get("tracking_diagnostics")
            if track is not None:
                required_tracking = (
                    "physx_vs_model_jacobian_relative_error",
                    "jacobian_singular_values",
                    "jacobian_condition_number",
                    "actual_position_progress_m",
                    "actual_tcp_delta_world_m",
                    "predicted_tcp_delta_from_actual",
                    "jacobian_prediction_position_residual_m",
                )
                assert all(k in track for k in required_tracking), \
                    f"{case['case_id']}: incomplete interpolation diagnostics"
                tracking_records.append({
                    "phase": stage["phase"], "step": sample["step"],
                    "tracking": track,
                })
            if sample.get("controller") == "damped_least_squares_endpoint_correction":
                diag = sample.get("servo_diagnostics")
                assert diag, f"{case['case_id']}: missing runtime servo diagnostics"
                required = (
                    "physx_vs_model_jacobian_relative_error",
                    "jacobian_singular_values",
                    "jacobian_condition_number",
                    "model_position_error_before_m",
                    "model_position_error_after_command_m",
                    "actual_position_progress_m",
                    "actual_tcp_delta_world_m",
                    "predicted_tcp_delta_from_actual",
                    "jacobian_prediction_position_residual_m",
                )
                assert all(k in diag for k in required), \
                    f"{case['case_id']}: incomplete servo diagnostics"
                servo_records.append({
                    "phase": stage["phase"], "step": sample["step"],
                    "position_error_m": sample.get("position_error_m"),
                    "rotation_error_rad": sample.get("rotation_error_rad"),
                    "diagnostics": diag,
                })
    summaries.append({
        "case_id": case["case_id"],
        "status": case["trial"]["status"],
        "failure_stage": case["trial"].get("failure_stage"),
        "failure_class": case["trial"].get("failure_class"),
        "phases": {
            name: {
                "success": stage.get("success"),
                "planned_segments": stage.get("planned_segments"),
                "endpoint_servo_steps": stage.get("endpoint_servo_steps"),
                "cartesian_speed_scale": stage.get("cartesian_speed_scale"),
                "max_object_displacement_m": stage.get("max_object_displacement_m"),
            }
            for name, stage in stages.items()
        },
        "tracking_diagnostic_samples": len(tracking_records),
        "tracking_tail": tracking_records[-1] if tracking_records else None,
        "servo_diagnostic_samples": len(servo_records),
        "servo_tail": servo_records[-1] if servo_records else None,
    })
    assert tracking_records, f"{case['case_id']}: no runtime interpolation diagnostics were recorded"

paired_summary = dict(protocol="ral_parked_target_counterfactual_v1", diagnostic_only=True,
    physical_control_passed=result["control_gate_passed"], case_count=len(paired),
    physical_success_count=result["physical_success_count"], cartesian_speed_scale=speed, cases=paired,
    note="Parked-target success is motion-only, never physical grasp success. Sampled finger contact and target AABB separation do not establish full-arm collision freedom.")
(out / "paired_contact_causality_summary.json").write_text(json.dumps(paired_summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
for row in paired:
    print("RAL_CONTACT_PAIR", row["case_id"], row["physical_status"], row["parked"]["status"], flush=True)
print("RAL_REPLAY_CONTACT_COUNTERFACTUAL_V5_COMPLETE")
print(json.dumps({
    "status": result["status"],
    "control_gate_passed": result["control_gate_passed"],
    "case_count": result["case_count"],
    "physical_success_count": result["physical_success_count"],
    "status_counts": result["status_counts"],
    "cartesian_speed_scale": speed,
    "positive_close_forces_n": positive.get("close_forces_n"),
    "positive_lift_m": positive.get("lift_m"),
    "positive_hold_steps": positive.get("hold_steps"),
    "cases": summaries,
}, ensure_ascii=False), flush=True)
PY

echo
echo "Candidate replay contact counterfactual v5 completed."
echo "Full evidence: $OUT_ROOT"
echo "No PPO training, pushing, or new GraspNet inference was run."
