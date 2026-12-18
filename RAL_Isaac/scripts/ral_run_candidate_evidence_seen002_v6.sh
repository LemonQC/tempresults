#!/usr/bin/env bash
# Paired seven-case follow-up: positive control plus six not-yet-paired v3 execution failures.
# - same recorded poses/candidates as v3
# - half-speed Cartesian joint interpolation
# - runtime PhysX-vs-model Jacobian and predicted-vs-actual DLS telemetry
# No new GraspNet inference, pushing, or training.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."

PY="${PYTHON_BIN:-python}"
SOURCE_INPUT="${CANDIDATE_REPLAY:-reports/fexec_candidate_replay_audit_seen002_v1_20261217_1517/candidate_replay_input.json}"
OUT_ROOT="${OUT_ROOT:-reports/fexec_candidate_evidence_seen002_v6_$(date +%Y%m%d_%H%M%S)}"
CARTESIAN_SPEED_SCALE="${CARTESIAN_SPEED_SCALE:-0.5}"
MIN_FREE_GPU_MB="${MIN_FREE_GPU_MB:-8000}"
NUM_ENVS=1
SELECTED_CASES="positive_control,candidate_0002,candidate_0004,candidate_0007,candidate_0010,candidate_0011,candidate_0014"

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
FILTERED_INPUT="$OUT_ROOT/candidate_replay_input_v6.json"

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
selected = ["positive_control", "candidate_0002", "candidate_0004",
            "candidate_0007", "candidate_0010", "candidate_0011", "candidate_0014"]
by_id = {x["case_id"]: x for x in data.get("cases", [])}
assert all(x in by_id for x in selected)
cases = [by_id[x] for x in selected]
assert (cases[0].get("source") or {}).get("kind") == "verified_positive_control"
assert all((x.get("candidate") or {}).get("tcp_local") for x in cases)
data["cases"] = cases
data["case_count"] = len(cases)
data["positive_control_count"] = 1
data["recorded_candidate_count"] = len(cases) - 1
data["case_order"] = "positive control first, then selected diagnostic cases in explicit v6 order"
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
echo "Controller: unchanged v5 paired motion, remaining six cases"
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
assert result.get("case_count") == result.get("completed_cases") == 7
assert result.get("matched_pose_count") == 7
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

# Evidence is candidate/policy-specific, not a state label or a training set.
def peak(stage):
    values = stage.get("peak_target_contact_forces_n")
    if not isinstance(values, list) or not values or not values[0]:
        return None
    vals = values[0]
    if any(not isinstance(v, (float, int)) for v in vals):
        return None
    return max(vals)

def succeeded(stage):
    return stage.get("success") == [True]

paired = []
for case in result["cases"]:
    trial = case.get("trial") or {}
    status = trial.get("status")
    detail_path = case.get("detail_file")
    detail = json.loads((out / detail_path).read_text(encoding="utf-8")) if detail_path else {}
    stages = {x["phase"]: x for x in detail.get("stages", [])}
    cf = case.get("contact_counterfactual") or {}
    phase = {"TRACKING_FAILED_PREGRASP": "pregrasp",
             "TRACKING_FAILED_APPROACH": "approach"}.get(status)
    contact = peak(stages.get(phase, {}))
    parked_stages = {x["phase"]: x for x in cf.get("phases", [])}
    parked_ok = (cf.get("diagnostic_only") is True and
                 cf.get("status") == "PARKED_MOTION_COMPLETE" and
                 cf.get("peak_sampled_target_contact_n") == 0 and
                 all(succeeded(parked_stages.get(k, {})) for k in ("pregrasp", "approach")) and
                 cf.get("settled") is True and
                 cf.get("parked_aabb_xy_clearance_m", -1) >= .12 and
                 cf.get("start_joint_error_rad", 1) <= .01 and
                 cf.get("start_tcp_error_m", 1) <= .003 and
                 cf.get("start_tcp_rotation_error_rad", 1) <= .03 and
                 cf.get("start_jaw_error_m", 1) <= .003)
    if not case.get("matched_pose"):
        evidence = "UNKNOWN_RESET"
    elif status == "PHYSICAL_GRASP_SUCCESS" and trial.get("physical_success") is True:
        evidence = "PHYSICAL_SUCCESS_OBSERVED"
    elif phase and parked_ok and contact is not None and contact > .1:
        evidence = "TARGET_CONTACT_BLOCKING_SUPPORTED"
    elif phase and parked_ok:
        evidence = "TARGET_DEPENDENT_FAILURE_CONTACT_UNCONFIRMED"
    elif phase:
        evidence = "UNKNOWN_EXECUTION_OR_COUNTERFACTUAL"
    elif status in ("NO_BILATERAL_CONTACT", "LIFT_OR_HOLD_FAILED", "APPROACH_DISPLACED"):
        evidence = "PHYSICAL_FAILURE_OBSERVED"
    else:
        evidence = "UNKNOWN_OR_PLANNING"
    stage_keys = ("phase", "success", "plan_success", "steps", "final_position_error_m",
                  "final_rotation_error_rad", "peak_target_contact_forces_n",
                  "first_target_contact_step", "max_object_displacement_m", "endpoint_servo_steps")
    paired.append(dict(case_id=case["case_id"], source=case.get("source"),
        candidate=trial.get("candidate"), physical_status=status,
        matched_pose=case.get("matched_pose"), physical_success=trial.get("physical_success"),
        physical_phases=[{k: st.get(k) for k in stage_keys} for st in stages.values()],
        parked=cf, failed_phase=phase, failed_phase_peak_sampled_contact_n=contact,
        evidence=evidence, formal_ready=False))
counts = {}
for row in paired:
    counts[row["evidence"]] = counts.get(row["evidence"], 0) + 1
summary = dict(protocol="ral_candidate_execution_evidence_v1",
    diagnostic_only=True, formal_ready=False, object_id=result["object_id"],
    input_sha256=result["input_sha256"], controller_revision=result["controller_revision"],
    cartesian_speed_scale=speed, physical_control_passed=True,
    case_count=len(paired), evidence_counts=counts, cases=paired,
    note="Evidence applies to a recorded candidate and execution policy, not object-state graspability. Target parking is a motion-only counterfactual; it does not prove full-arm collision freedom. A sampled force above 0.1 N is evidence under the existing contact detector, not a calibrated universal threshold.")
(out / "candidate_execution_evidence.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
for row in paired:
    print("RAL_CANDIDATE_EVIDENCE", row["case_id"], row["physical_status"], row["parked"].get("status"), row["evidence"], flush=True)
print("RAL_CANDIDATE_EVIDENCE_V6_COMPLETE", json.dumps(counts), flush=True)
PY

echo
echo "Remaining seen002 paired candidate evidence v6 completed."
echo "Full evidence: $OUT_ROOT"
echo "No PPO training, pushing, or new GraspNet inference was run."
