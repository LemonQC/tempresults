"""GPU batched Cartesian controller for calibrated SR5.

Quaternion convention: WXYZ.
All TCP targets are expressed in world coordinates.
No object teleportation or external object forces.
"""

import torch


def quat_mul(a, b):
    aw, av = a[..., :1], a[..., 1:]
    bw, bv = b[..., :1], b[..., 1:]

    return torch.cat((
        aw * bw - (av * bv).sum(-1, keepdim=True),
        aw * bv + bw * av +
        torch.cross(av, bv, dim=-1)
    ), dim=-1)


def quat_inv(q):
    return torch.cat(
        (q[..., :1], -q[..., 1:]), dim=-1
    ) / q.square().sum(-1, keepdim=True).clamp_min(1e-12)


def quat_apply(q, v):
    w, u = q[..., :1], q[..., 1:]
    return v + 2 * torch.cross(
        u, torch.cross(u, v, dim=-1) + w * v,
        dim=-1
    )


def orientation_error(target, current):
    q = quat_mul(target, quat_inv(current))
    q = torch.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    n = v.norm(dim=-1, keepdim=True)
    angle = 2 * torch.atan2(
        n, q[..., :1].clamp_min(1e-8)
    )
    return v * angle / n.clamp_min(1e-8)


class SR5BatchController:

    def __init__(
        self,
        robot,
        contract,
        damping=0.05,
        position_gain=0.7,
        rotation_gain=0.5,
        max_joint_step=0.04,
    ):
        self.robot = robot
        self.device = robot.device
        self.n = robot.num_instances

        self.damping = damping
        self.position_gain = position_gain
        self.rotation_gain = rotation_gain
        self.max_joint_step = max_joint_step

        self.arm_names = [
            f"joint{i}" for i in range(1, 7)
        ]

        self.jaw_names = [
            "ral_left_jaw",
            "ral_right_jaw",
        ]

        self.arm_ids = [
            robot.joint_names.index(n)
            for n in self.arm_names
        ]

        self.jaw_ids = [
            robot.joint_names.index(n)
            for n in self.jaw_names
        ]

        tcp = contract["tcp"]

        self.body_id = robot.body_names.index(
            tcp["parent"]
        )

        # Fixed-base Jacobian excludes root body.
        self.jac_id = (
            self.body_id - 1
            if robot.is_fixed_base
            else self.body_id
        )

        if self.jac_id < 0:
            raise RuntimeError("Invalid TCP body")

        self.jac_cols = [
            j if robot.is_fixed_base else j + 6
            for j in self.arm_ids
        ]

        self.tcp_offset = torch.tensor(
            tcp["local_position"],
            device=self.device,
            dtype=torch.float32,
        ).expand(self.n, -1)

        self.tcp_quat = torch.tensor(
            tcp["local_quaternion_wxyz"],
            device=self.device,
            dtype=torch.float32,
        ).expand(self.n, -1)

        joints = {
            j["name"]: j
            for j in contract["joints"]
        }

        self.home = torch.tensor(
            [
                joints[n]["home"]
                for n in self.arm_names
            ],
            device=self.device
        ).expand(self.n, -1)

        self.eye = torch.eye(
            6, device=self.device
        ).expand(self.n, -1, -1)

    def tcp_pose(self):
        body = self.robot.data.body_state_w[
            :, self.body_id
        ]

        p, q = body[:, :3], body[:, 3:7]

        offset_w = quat_apply(
            q, self.tcp_offset
        )

        tcp_p = p + offset_w
        tcp_q = quat_mul(q, self.tcp_quat)

        return tcp_p, tcp_q, offset_w

    def jacobian(self, offset_w):
        j = self.robot.root_physx_view.get_jacobians()

        j = j[:, self.jac_id, :, :]
        j = j[:, :, self.jac_cols].clone()

        # Shift Jacobian from link origin to TCP.
        jv = j[:, :3, :]
        jw = j[:, 3:, :]

        r = offset_w[:, None, :].expand(
            -1, len(self.arm_ids), -1
        )

        correction = torch.cross(
            jw.transpose(1, 2),
            r,
            dim=-1
        ).transpose(1, 2)

        j[:, :3, :] = jv + correction

        return j

    def command(
        self,
        target_p,
        target_q,
        active=None,
    ):
        p, q, offset = self.tcp_pose()

        ep = target_p - p
        er = orientation_error(target_q, q)

        error = torch.cat((
            ep * self.position_gain,
            er * self.rotation_gain,
        ), dim=-1)

        j = self.jacobian(offset)

        # Damped least-squares IK.
        jt = j.transpose(1, 2)

        dq = (
            jt @ torch.linalg.solve(
                j @ jt +
                self.damping ** 2 * self.eye,
                error.unsqueeze(-1)
            )
        ).squeeze(-1)

        dq = torch.nan_to_num(
            dq, nan=0., posinf=0., neginf=0.
        )

        dq = dq.clamp(
            -self.max_joint_step,
            self.max_joint_step
        )

        current = self.robot.data.joint_pos[
            :, self.arm_ids
        ]

        limits = self.robot.data.soft_joint_pos_limits[
            :, self.arm_ids
        ]

        target = torch.maximum(
            torch.minimum(
                current + dq, limits[..., 1]
            ),
            limits[..., 0]
        )

        finite = (
            torch.isfinite(ep).all(-1) &
            torch.isfinite(er).all(-1) &
            torch.isfinite(j).all(dim=(1, 2))
        )

        if active is not None:
            finite = finite & active

        target = torch.where(
            finite[:, None], target, current
        )

        self.robot.set_joint_position_target(
            target, joint_ids=self.arm_ids
        )

        return {
            "position_error": ep.norm(dim=-1),
            "rotation_error": er.norm(dim=-1),
            "valid": finite,
        }

    def command_jaws(self, targets):
        limits = self.robot.data.soft_joint_pos_limits[
            :, self.jaw_ids
        ]

        targets = torch.maximum(
            torch.minimum(
                targets, limits[..., 1]
            ),
            limits[..., 0]
        )

        self.robot.set_joint_position_target(
            targets, joint_ids=self.jaw_ids
        )

    def reset(self):
        q = self.robot.data.default_joint_pos.clone()
        q[:, self.arm_ids] = self.home

        self.robot.write_joint_state_to_sim(
            q, torch.zeros_like(q)
        )

        self.robot.set_joint_position_target(q)
        self.robot.reset()
        self.robot.write_data_to_sim()
