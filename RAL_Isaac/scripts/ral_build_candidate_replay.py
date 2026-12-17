#!/usr/bin/env python3
"""Build a provenance-checked, inference-free candidate replay audit input.

The first case is the verified Positive control. Every remaining case replays
one exact candidate from a recorded changed-state trial. No pose, TCP, rotation,
approach vector, or joint state is synthesized or modified here.
"""
import argparse
import json
import math
from pathlib import Path


PROTOCOL = "ral_audited_candidate_replay_v1"


def read_json(path):
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_vector(value, length, name):
    require(isinstance(value, list) and len(value) == length,
            f"{name} must be a list of {length} numbers")
    require(all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in value),
            f"{name} contains a non-finite or non-numeric value")


def validate_candidate(candidate, where):
    require(isinstance(candidate, dict), f"{where}: candidate must be an object")
    for key in ("rank", "width_m", "tcp_local", "rotation", "approach"):
        require(key in candidate, f"{where}: candidate missing {key}")
    require(isinstance(candidate["rank"], int) and candidate["rank"] > 0,
            f"{where}: candidate rank must be a positive integer")
    require(isinstance(candidate["width_m"], (int, float))
            and math.isfinite(float(candidate["width_m"]))
            and float(candidate["width_m"]) > 0,
            f"{where}: invalid candidate width_m")
    finite_vector(candidate["tcp_local"], 3, f"{where}.candidate.tcp_local")
    finite_vector(candidate["approach"], 3, f"{where}.candidate.approach")
    rotation = candidate["rotation"]
    require(isinstance(rotation, list) and len(rotation) == 3,
            f"{where}: candidate rotation must be 3x3")
    for row_index, row in enumerate(rotation):
        finite_vector(row, 3, f"{where}.candidate.rotation[{row_index}]")


def validate_state(state, object_id, asset_sha256, where):
    require(isinstance(state, dict), f"{where}: state must be an object")
    require(state.get("object_id") == object_id, f"{where}: object_id mismatch")
    require(state.get("asset_sha256") == asset_sha256, f"{where}: asset SHA256 mismatch")
    finite_vector(state.get("pose_local"), 7, f"{where}.pose_local")
    joints = state.get("joint_pos")
    require(isinstance(joints, list) and len(joints) == 8,
            f"{where}.joint_pos must contain the 8 recorded SR5 arm/jaw positions")
    require(all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in joints),
            f"{where}.joint_pos contains a non-finite or non-numeric value")


def build_replay_payload(positive_doc, round_doc, expected_candidate_count=14,
                         positive_source="positive_reference.json",
                         round_source="round_0000001.json"):
    require(positive_doc.get("protocol") == "ral_first_positive_v1",
            "Positive reference protocol mismatch")
    positive = positive_doc.get("state")
    require(isinstance(positive, dict), "Positive reference is missing state")
    require(positive.get("label") == "POSITIVE" and positive.get("physical_success") is True,
            "Control case must be a physically verified POSITIVE")
    object_id = positive.get("object_id")
    asset_sha256 = positive.get("asset_sha256")
    config = positive_doc.get("config", {})
    manifest_sha256 = config.get("manifest_sha256")
    contract_sha256 = config.get("contract_sha256")
    require(object_id and asset_sha256, "Positive reference is missing object identity")
    require(manifest_sha256 and contract_sha256,
            "Positive reference is missing manifest/contract provenance")
    validate_state(positive, object_id, asset_sha256, "positive_control")
    positive_candidate = positive.get("successful_grasp")
    validate_candidate(positive_candidate, "positive_control")

    cases = [{
        "case_id": "positive_control",
        "source": {
            "kind": "verified_positive_control",
            "archive": str(positive_source),
            "state_id": positive.get("state_id"),
            "env": positive.get("env"),
        },
        "old_status": "PHYSICAL_GRASP_SUCCESS",
        "pose_local": positive["pose_local"],
        "joint_pos": positive["joint_pos"],
        "candidate": positive_candidate,
    }]

    states = round_doc.get("states")
    require(isinstance(states, list), "Round archive is missing states[]")
    ordered_states = sorted(states, key=lambda item: int(item.get("env", -1)))
    candidate_index = 0
    seen = set()
    for state in ordered_states:
        validate_state(state, object_id, asset_sha256,
                       f"round_state_env_{state.get('env')}")
        trials = state.get("trials")
        require(isinstance(trials, list), f"env {state.get('env')}: trials must be a list")
        for trial_index, trial in enumerate(trials):
            candidate = trial.get("candidate") if isinstance(trial, dict) else None
            where = f"env_{state.get('env')}_trial_{trial_index}"
            validate_candidate(candidate, where)
            identity = (state.get("state_id"), candidate.get("rank"), trial_index)
            require(identity not in seen, f"{where}: duplicate candidate record")
            seen.add(identity)
            candidate_index += 1
            cases.append({
                "case_id": f"candidate_{candidate_index:04d}",
                "source": {
                    "kind": "recorded_changed_state_candidate",
                    "archive": str(round_source),
                    "state_id": state.get("state_id"),
                    "state_label": state.get("label"),
                    "env": state.get("env"),
                    "trial_index": trial_index,
                    "candidate_rank": candidate.get("rank"),
                },
                "old_status": trial.get("status", "UNKNOWN_OLD_STATUS"),
                "pose_local": state["pose_local"],
                "joint_pos": state["joint_pos"],
                "candidate": candidate,
            })

    require(candidate_index == expected_candidate_count,
            f"Expected {expected_candidate_count} recorded candidates, found {candidate_index}. "
            "Refusing to silently omit or add replay cases.")
    require(len(cases) == expected_candidate_count + 1,
            "Internal case-count invariant failed")

    return {
        "protocol": PROTOCOL,
        "formal_ready": False,
        "object_id": object_id,
        "asset_sha256": asset_sha256,
        "manifest_sha256": manifest_sha256,
        "contract_sha256": contract_sha256,
        "source_archives": {
            "positive_reference": str(positive_source),
            "changed_round": str(round_source),
        },
        "case_count": len(cases),
        "positive_control_count": 1,
        "recorded_candidate_count": candidate_index,
        "case_order": "positive control first, then env ascending and recorded trial order",
        "replay_policy": (
            "Exact recorded local object pose, 8 joint positions and candidate geometry. "
            "No object pushing, no GraspNet inference, no candidate regeneration."
        ),
        "cases": cases,
    }


def self_test():
    candidate = {
        "rank": 1, "score": 0.5, "width_m": 0.07,
        "tcp_local": [0.4, 0.0, 0.08],
        "rotation": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        "approach": [0, 0, -1],
    }
    state = {
        "state_id": "positive", "object_id": "test_object",
        "asset_sha256": "asset", "label": "POSITIVE",
        "physical_success": True, "env": 0,
        "pose_local": [0, 0, 0, 1, 0, 0, 0],
        "joint_pos": [0] * 8, "successful_grasp": candidate,
    }
    positive_doc = {
        "protocol": "ral_first_positive_v1", "state": state,
        "config": {"manifest_sha256": "manifest", "contract_sha256": "contract"},
    }
    trials = [{"candidate": dict(candidate, rank=i + 1), "status": "TRACKING_FAILED_PREGRASP"}
              for i in range(14)]
    changed_state = dict(state, state_id="changed", label="UNKNOWN_EXECUTION_OR_BUDGET",
                         physical_success=False, trials=trials)
    payload = build_replay_payload(
        positive_doc, {"states": [changed_state]}, expected_candidate_count=14
    )
    assert payload["case_count"] == 15
    assert payload["cases"][0]["case_id"] == "positive_control"
    assert payload["cases"][1]["case_id"] == "candidate_0001"
    assert payload["cases"][-1]["case_id"] == "candidate_0014"
    print("SELF_TEST_PASS: 1 positive control + 14 candidates = 15 replay cases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--positive-reference", type=Path)
    parser.add_argument("--round", dest="round_file", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--expected-candidate-count", type=int, default=14)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        self_test()
        return
    require(args.positive_reference is not None and args.round_file is not None and args.out is not None,
            "Provide --positive-reference, --round and --out (or use --self-test)")
    positive_doc = read_json(args.positive_reference)
    round_doc = read_json(args.round_file)
    payload = build_replay_payload(
        positive_doc, round_doc, args.expected_candidate_count,
        args.positive_reference, args.round_file
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(json.dumps({
        "status": "CANDIDATE_REPLAY_INPUT_READY",
        "output": str(args.out),
        "object_id": payload["object_id"],
        "case_count": payload["case_count"],
        "positive_control_count": payload["positive_control_count"],
        "recorded_candidate_count": payload["recorded_candidate_count"],
        "old_status_counts": {
            status: sum(case["old_status"] == status for case in payload["cases"])
            for status in sorted({case["old_status"] for case in payload["cases"]})
        },
        "formal_ready": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
