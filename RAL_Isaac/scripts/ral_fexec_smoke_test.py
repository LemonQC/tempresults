#!/usr/bin/env python3
"""CPU smoke test for F_exec features, network, and candidate-level bank ingestion."""
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from ral_train_fexec import (
    FExecNet, META_DIM, candidate_meta, load_candidate_records,
)


def main():
    state = dict(
        pose_local=[0.50, 0.01, 0.05, 1.0, 0.0, 0.0, 0.0],
        current_tcp_local=[0.56, 0.0, 0.30],
        current_tcp_quaternion=[1.0, 0.0, 0.0, 0.0],
        joint_pos=[0.0, -0.2, -1.0, 0.0, -1.0, 1.0, 0.04, 0.04],
        joint_velocity=[0.0] * 8,
        object_velocity=[0.0] * 6,
    )
    candidate = dict(
        tcp_local=[0.52, 0.0, 0.09],
        rotation=np.eye(3).tolist(),
        approach=[0.0, 0.0, -1.0],
        width_m=0.05,
        score=0.5,
        finger_clearance_m=0.02,
        rank=1,
    )
    meta = candidate_meta(state, candidate)
    if meta.shape != (META_DIM,) or not np.isfinite(meta).all():
        raise RuntimeError("F_exec metadata feature smoke test failed")

    model = FExecNet(META_DIM)
    object_points = torch.randn(2, 512, 3)
    scene_points = torch.randn(2, 512, 3)
    features = torch.from_numpy(np.stack((meta, meta)))
    logits = model(object_points, scene_points, features)
    if logits.shape != (2,) or not torch.isfinite(logits).all():
        raise RuntimeError("F_exec forward smoke test failed")
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.tensor([0.0, 1.0]))
    loss.backward()
    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()):
        raise RuntimeError("F_exec backward smoke test failed")

    # Regression test: a state-level UNKNOWN may still contain an individually
    # verified physical candidate failure. Keep that candidate; exclude tracking.
    with tempfile.TemporaryDirectory(prefix="ral_fexec_unknown_") as tmp:
        root = Path(tmp)
        (root / "rgbd").mkdir()
        points = np.random.default_rng(7).uniform(0.2, 0.8, size=(64, 3)).astype(np.float32)
        for view in ("wrist", "external"):
            np.savez_compressed(
                root / "rgbd" / f"{view}.npz",
                target_points_local=points,
                scene_points_local=points + np.asarray([0.01, 0.0, 0.0], dtype=np.float32),
            )
        unknown_state = dict(
            state_id="smoke_unknown_state",
            object_id="gomp_seen_000",
            label="UNKNOWN_EXECUTION_OR_BUDGET",
            pose_local=state["pose_local"],
            current_tcp_local=state["current_tcp_local"],
            current_tcp_quaternion=state["current_tcp_quaternion"],
            joint_pos=state["joint_pos"],
            joint_velocity=state["joint_velocity"],
            object_velocity=state["object_velocity"],
            grasp_controller_revision="joint_cartesian_path_v1",
            views={"wrist": "rgbd/wrist.npz", "external": "rgbd/external.npz"},
            trials=[
                dict(status="NO_BILATERAL_CONTACT", physical_success=False, candidate=candidate),
                dict(status="TRACKING_FAILED_PREGRASP", physical_success=False, candidate=candidate),
            ],
        )
        (root / "unknown_bank.json").write_text(
            json.dumps({"records": [unknown_state]}), encoding="utf-8"
        )
        samples, skipped, _, revisions = load_candidate_records([root], points=64, seed=11)
        if len(samples) != 1 or samples[0]["label"] != 0:
            raise RuntimeError("F_exec UNKNOWN-state candidate-label regression failed")
        if skipped["non_physical_or_unresolved_trial"] != 1:
            raise RuntimeError("F_exec must exclude tracking failures candidate by candidate")
        if revisions != ["joint_cartesian_path_v1"]:
            raise RuntimeError("F_exec controller revision audit failed")

    print("RAL_FEXEC_SMOKE_OK", dict(
        meta_dim=META_DIM,
        logits=logits.detach().tolist(),
        unknown_state_physical_candidates=1,
        tracking_failures_excluded=1,
    ))


if __name__ == "__main__":
    main()
