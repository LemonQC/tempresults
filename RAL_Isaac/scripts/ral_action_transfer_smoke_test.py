#!/usr/bin/env python3
"""CPU regression tests for support-constrained action transfer."""
import itertools
import numpy as np

from ral_action_transfer import (
    assess_support_transfer,
    quat_wxyz_to_matrix,
    transfer_support_tangent,
)


def main():
    # Recorded GOMP seen002 template Positive and the independently found
    # target Positive from the 2026-12-17 replication pilot.
    template_pose = np.asarray([
        0.5645065307617188, 0.01327880471944809, 0.04609093442559242,
        0.6169036626815796, 0.34473830461502075,
        0.6166819334030151, -0.34682679176330566,
    ])
    target_pose = np.asarray([
        0.566199779510498, -0.03260742872953415, 0.08778843283653259,
        0.0052259983494877815, 0.009314462542533875,
        0.6879265308380127, 0.7257018089294434,
    ])
    start = np.asarray([0.4079517126083374, -0.014428138732910156, 0.05743974819779396])
    end = np.asarray([0.6966060400009155, 0.028555631637573242, 0.05743974819779396])

    transferred = transfer_support_tangent(template_pose, target_pose, start, end)
    p0 = np.asarray(transferred["start"])
    p1 = np.asarray(transferred["end"])
    direction = np.asarray(transferred["direction"])
    distance = np.linalg.norm(end - start)

    if abs(direction[2]) > 1e-8:
        raise RuntimeError("Transferred push is not tangent to the support plane")
    if abs(np.linalg.norm(p1 - p0) - distance) > 1e-8:
        raise RuntimeError("Transfer changed the recorded sweep distance")
    if abs(p0[2] - (target_pose[2] + (start[2] - template_pose[2]))) > 1e-6:
        raise RuntimeError("Transfer did not preserve support-relative TCP height")
    if transferred["diagnostics"]["reference_axis_object_index"] != 2:
        raise RuntimeError("Unexpected common support-tangent reference axis")

    # GOMP seen002 sugar-box local dimensions: long axis is local Y, with the
    # target Positive resting on that face. These are a regression fixture;
    # runtime preflight uses the exact USD-derived corners instead.
    corners = np.asarray(list(itertools.product(
        (-0.046, 0.046), (-0.0925, 0.0925), (-0.025, 0.025)
    )))
    scales = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    reports = []
    for scale in scales:
        result = assess_support_transfer(
            p0, p0 + scale * (p1 - p0), target_pose, corners,
            finger_clearance_m=0.05,
        )
        if not result["accepted"]:
            raise RuntimeError(f"Expected support-feasible scale {scale}: {result}")
        reports.append(result["metrics"])

    # Reject a path whose support-plane corridor misses the target footprint.
    miss = assess_support_transfer(
        p0 + np.asarray([0.0, 0.30, 0.0]),
        p0 + scale * (p1 - p0) + np.asarray([0.0, 0.30, 0.0]),
        target_pose, corners, finger_clearance_m=0.05,
    )
    if miss["accepted"] or "ACTION_MISSES_OBJECT_FOOTPRINT" not in miss["reasons"]:
        raise RuntimeError("Off-object transfer corridor was not rejected")

    low_clearance = assess_support_transfer(
        p0, p0 + (p1 - p0), target_pose, corners,
        finger_clearance_m=-0.01,
    )
    if low_clearance["accepted"] or "FINGER_SUPPORT_CLEARANCE_LOW" not in low_clearance["reasons"]:
        raise RuntimeError("Insufficient finger-floor clearance was not rejected")

    # Confirm the old full-SE(3) mapping is the failure being guarded against.
    Rs = quat_wxyz_to_matrix(template_pose[3:7])
    Rt = quat_wxyz_to_matrix(target_pose[3:7])
    old_direction = Rt @ (Rs.T @ (end - start))
    old_vertical_fraction = abs(old_direction[2] / np.linalg.norm(old_direction))
    if old_vertical_fraction < 0.80:
        raise RuntimeError("Regression fixture no longer reproduces the old vertical-action failure")

    print("RAL_ACTION_TRANSFER_SMOKE_OK", {
        "frame": transferred["diagnostics"]["method"],
        "reference_axis": transferred["diagnostics"]["reference_axis_object_index"],
        "start": p0.tolist(),
        "end": p1.tolist(),
        "direction": direction.tolist(),
        "old_full_se3_vertical_fraction": old_vertical_fraction,
        "support_feasible_scales": list(scales),
        "max_cross_track_outside_m": max(x["cross_track_outside_m"] for x in reports),
    })


if __name__ == "__main__":
    main()
