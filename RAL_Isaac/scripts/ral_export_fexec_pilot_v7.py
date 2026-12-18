#!/usr/bin/env python3
"""Export policy-specific candidate outcomes, never state-level negatives.
The raw rounds and point arrays remain local; upload the compact summary only.
"""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

NEGATIVE = {"NO_BILATERAL_CONTACT", "LIFT_OR_HOLD_FAILED", "APPROACH_DISPLACED"}
TRACKING = {"TRACKING_FAILED_PREGRASP": "pregrasp", "TRACKING_FAILED_APPROACH": "approach"}
OBJECTS = ["gomp_seen_000", "gomp_seen_002", "gomp_seen_004", "gomp_seen_005",
           "gomp_seen_011", "gomp_seen_012"]

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def write(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)

def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def finite_shape(value, shape):
    try:
        arr = np.asarray(value, dtype=float)
        return arr.shape == shape and bool(np.isfinite(arr).all())
    except (ValueError, TypeError):
        return False

def candidate_geometry(candidate):
    return (finite_shape(candidate.get("tcp_local"), (3,)) and
            finite_shape(candidate.get("rotation"), (3, 3)) and
            finite_shape(candidate.get("approach"), (3,)) and
            finite_shape(candidate.get("width_m"), ()) and
            float(candidate["width_m"]) > 0)

def classify(trial):
    status = trial.get("status")
    if status == "PHYSICAL_GRASP_SUCCESS":
        if (trial.get("physical_success") is True and
            (trial.get("hold_steps") or 0) >= 40 and
            (trial.get("lift_m") or 0) >= .06):
            return 1, "PHYSICAL_SUCCESS_OBSERVED"
        return None, "INCONSISTENT_POSITIVE"
    if status in NEGATIVE and trial.get("physical_success") is False:
        return 0, "PHYSICAL_FAILURE_OBSERVED"
    if status in TRACKING:
        phase = trial.get("phase_diagnostics", {}).get(TRACKING[status], {})
        force = phase.get("peak_target_contact_forces_n")
        if finite_shape(force, (2,)) and max(force) > .1:
            return None, "CONTACT_OBSERVED_NEEDS_PAIRED_VALIDATION"
        return None, "EXECUTION_FAILURE_UNRESOLVED"
    return None, "UNRESOLVED_OR_NOT_EXECUTED"

def point_file(root, rel):
    if not isinstance(rel, str):
        return False
    try:
        path = (root / rel).resolve()
        if root not in path.parents or not path.is_file():
            return False
        with np.load(path, allow_pickle=False) as data:
            for key in ("target_points_local", "scene_points_local"):
                arr = data[key]
                if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) < 128 or not np.isfinite(arr).all():
                    return False
        return True
    except (OSError, ValueError, KeyError):
        return False

def export(root):
    root = root.resolve()
    config = read(root / "collection_config.json")
    summary = read(root / "summary.json")
    if (summary.get("status") != "COLLECTION_COMPLETE" or
        config.get("grasp_controller_revision") != "joint_cartesian_path_v4_runtime_audit" or
        config.get("cartesian_speed_scale") != .5 or config.get("online") or
        config.get("reverse_per_positive") != 0 or not config.get("retain_audit_observations") or
        config.get("keep_rgbd") or config.get("archive_mode") != "labeled"):
        raise ValueError("Not a complete v7 fixed-policy offline pilot")
    if set(config["objects"]) != set(OBJECTS) or config["worlds"] != len(OBJECTS):
        raise ValueError("Unexpected object assignment")
    files = sorted((root / "rounds").glob("round_*.json"))
    if len(files) != summary["rounds_completed"]:
        raise ValueError("Round count mismatch")
    states = []
    for f in files:
        block = read(f)
        if block.get("transitions"):
            raise ValueError("Unexpected transition in grasp-only pilot")
        states.extend(block["states"])
    if len(states) != summary["states"] or len({s["state_id"] for s in states}) != len(states):
        raise ValueError("State count or identity mismatch")
    counts = {oid: Counter() for oid in OBJECTS}
    statuses = {oid: Counter() for oid in OBJECTS}
    reasons = {oid: Counter() for oid in OBJECTS}
    state_labels = {oid: Counter() for oid in OBJECTS}
    rows = []
    positive_refs = defaultdict(list)
    for state in states:
        oid = state["object_id"]
        c = counts[oid]
        c["states"] += 1
        state_labels[oid][state["label"]] += 1
        wrist = state.get("views", {}).get("wrist")
        obs_ok = point_file(root, wrist)
        c["states_with_valid_wrist_points"] += int(obs_ok)
        c["eligible_candidates"] += state.get("eligible_count", 0)
        trials = state.get("trials", [])
        if len(trials) > state.get("eligible_count", 0):
            raise ValueError("Attempt count exceeds eligible budget")
        c["not_executed_candidates"] += state.get("eligible_count", 0) - len(trials)
        c["states_without_trials"] += int(not trials)
        labels = []
        for i, trial in enumerate(trials):
            label, reason = classify(trial)
            candidate = trial.get("candidate") or {}
            statuses[oid][trial.get("status") or "MISSING_STATUS"] += 1
            if label is not None and not (obs_ok and candidate_geometry(candidate)):
                label, reason = None, "MISSING_OR_INVALID_INPUT"
            elif label is None and not obs_ok:
                c["unresolved_without_valid_points"] += 1
            c["attempt_records"] += 1
            c["positive_candidates" if label == 1 else "negative_candidates" if label == 0 else "unresolved_candidates"] += 1
            reasons[oid][reason] += 1
            labels.append(label)
            # Geometry, initial robot configuration and points are inputs.
            # Contact, success, object motion and hold data are OUTPUTS, not features.
            rows.append(dict(state_id=state["state_id"], object_id=oid, asset_sha256=state["asset_sha256"],
                trial_index=i, label=label, reason=reason, raw_status=trial.get("status"),
                wrist_points_file=wrist if obs_ok else None,
                candidate_geometry={k:candidate.get(k) for k in ("tcp_local","rotation","approach","width_m","score","rank")},
                initial_joint_pos=state.get("joint_pos"), initial_tcp_local=state.get("current_tcp_local"),
                object_pose_local_audit_only=state.get("pose_local"),
                phase_diagnostics_audit_only=trial.get("phase_diagnostics"),
                hold_steps_audit_only=trial.get("hold_steps"), lift_m_audit_only=trial.get("lift_m"),
                grasp_controller_revision=config["grasp_controller_revision"]))
        c["states_with_positive_candidate"] += int(1 in labels)
        c["states_with_negative_candidate"] += int(0 in labels)
        c["states_with_both_classes"] += int(0 in labels and 1 in labels)
        if 1 in labels:
            positive_refs[oid].append(state["state_id"])
    out = root / "candidate_index.jsonl"
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    tmp.replace(out)
    report = dict(protocol="ral_fexec_multiobject_pilot_v7", formal_ready=False,
        training=False, physical_transitions=False, privileged_segmentation=True,
        controller_revision=config["grasp_controller_revision"],
        collection_config_sha256=digest(root / "collection_config.json"),
        candidate_index_sha256=digest(out), rounds=summary["rounds_completed"],
        requested_state_attempts=summary["random_drop_attempts"], states=len(states),
        object_counts={oid:dict(counts[oid]) for oid in OBJECTS},
        raw_status_counts={oid:dict(statuses[oid]) for oid in OBJECTS},
        evidence_counts={oid:dict(reasons[oid]) for oid in OBJECTS},
        state_label_counts={oid:dict(state_labels[oid]) for oid in OBJECTS},
        positive_state_ids=dict(positive_refs),
        objects_with_positive=sum(counts[o]["positive_candidates"]>0 for o in OBJECTS),
        objects_with_both_candidate_classes=sum(counts[o]["positive_candidates"]>0 and counts[o]["negative_candidates"]>0 for o in OBJECTS),
        total_candidate_counts={k:sum(counts[o][k] for o in OBJECTS) for k in ("attempt_records","positive_candidates","negative_candidates","unresolved_candidates")},
        note="Candidate outcomes are conditional on the frozen execution policy; unexecuted and unresolved trials never become negatives. State counts are records, not symmetry-deduplicated poses. Do not train on post-action diagnostics. Wrist segmentation is simulator privileged. No held-out evaluation has been performed.")
    write(root / "fexec_pilot_summary.json", report)
    print("RAL_FEXEC_PILOT_V7_COMPLETE", json.dumps(report["total_candidate_counts"]), flush=True)
    print(json.dumps(report["object_counts"], indent=2), flush=True)

def self_test():
    assert classify({"status":"PHYSICAL_GRASP_SUCCESS","physical_success":True,"hold_steps":80,"lift_m":.09})[0] == 1
    assert classify({"status":"PHYSICAL_GRASP_SUCCESS","physical_success":True,"hold_steps":0,"lift_m":.09})[0] is None
    for status in NEGATIVE:
        assert classify({"status":status,"physical_success":False})[0] == 0
        assert classify({"status":status,"physical_success":True})[0] is None
    assert classify({"status":"TRACKING_FAILED_APPROACH","phase_diagnostics":{"approach":{"peak_target_contact_forces_n":[0,100]}}}) == (None,"CONTACT_OBSERVED_NEEDS_PAIRED_VALIDATION")
    assert classify({"status":"RESET_MISMATCH"})[0] is None
    print("RAL_FEXEC_EXPORT_SELF_TEST_OK", flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="?", type=Path)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
    elif a.root:
        export(a.root)
    else:
        p.error("Specify a run directory or --self-test")
