#!/usr/bin/env python3
"""CPU smoke test for F_exec feature construction and network forward/backward."""
import numpy as np
import torch

from ral_train_fexec import FExecNet, META_DIM, candidate_meta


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
    print("RAL_FEXEC_SMOKE_OK", dict(meta_dim=META_DIM, logits=logits.detach().tolist()))


if __name__ == "__main__":
    main()
