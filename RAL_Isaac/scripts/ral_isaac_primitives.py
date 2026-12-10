"""Batched Cartesian manipulation trajectory primitives."""

import torch


def normalize(x):
    return x / x.norm(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)


def lerp(a, b, t):
    return a + (b - a) * t


def nlerp(a, b, t):
    b = torch.where(
        (a * b).sum(-1, keepdim=True) < 0,
        -b, b
    )
    return normalize(lerp(a, b, t))


def segment(p0, q0, p1, q1, steps):
    if steps < 2:
        raise ValueError("Need at least two steps")

    t = torch.linspace(
        0, 1, steps,
        device=p0.device,
        dtype=p0.dtype
    )[None, :, None]

    # Smooth interpolation.
    t = t.square() * (3 - 2 * t)

    p = lerp(
        p0[:, None], p1[:, None], t
    )

    q = nlerp(
        q0[:, None], q1[:, None], t
    )

    return torch.cat((p, q), dim=-1)


def assemble(poses, durations):
    if len(durations) != len(poses) - 1:
        raise ValueError("Invalid trajectory")

    trajectories = []

    for i, steps in enumerate(durations):
        p0, q0 = poses[i]
        p1, q1 = poses[i + 1]

        trajectories.append(
            segment(p0, q0, p1, q1, steps)
        )

    return torch.cat(trajectories, dim=1)


def push_trajectory(
    current_p,
    current_q,
    contact_p,
    contact_q,
    direction,
    distance,
    clearance=0.08,
    precontact=0.035,
):
    direction = normalize(direction)

    up = torch.zeros_like(contact_p)
    up[:, 2] = 1.

    pre = contact_p - direction * precontact

    end = contact_p + direction * distance

    return assemble(
        [
            (current_p, current_q),
            (pre + up * clearance, contact_q),
            (pre, contact_q),
            (contact_p, contact_q),
            (end, contact_q),
            (end + up * clearance, contact_q),
        ],
        [80, 50, 30, 100, 50]
    )


def arc_trajectory(
    current_p,
    current_q,
    contact_p,
    contact_q,
    pivot,
    axis,
    angle,
    steps=120,
):
    """Candidate arc motion for rotate/flip.

    Whether the object actually rotates or flips must
    be determined from measured physical outcomes.
    """
    axis = normalize(axis)

    t = torch.linspace(
        0, 1, steps,
        device=contact_p.device
    )[None, :, None]

    theta = angle.reshape(-1, 1, 1) * t

    u = axis[:, None, :]
    v = (contact_p - pivot)[:, None, :]

    uv = torch.cross(
        u.expand_as(v), v, dim=-1
    )

    p = (
        v * theta.cos() +
        uv * theta.sin() +
        u * (u * v).sum(
            -1, keepdim=True
        ) * (1 - theta.cos())
    ) + pivot[:, None, :]

    arc = torch.cat((
        p,
        contact_q[:, None, :].expand(
            -1, steps, -1
        )
    ), dim=-1)

    up = torch.zeros_like(contact_p)
    up[:, 2] = 0.08

    approach = assemble(
        [
            (current_p, current_q),
            (contact_p + up, contact_q),
            (contact_p, contact_q),
        ],
        [80, 60]
    )

    retreat = segment(
        p[:, -1], contact_q,
        p[:, -1] + up, contact_q, 50
    )

    return torch.cat(
        (approach, arc, retreat), dim=1
    )


def grasp_trajectory(
    current_p,
    current_q,
    grasp_p,
    grasp_q,
    approach_direction,
    pregrasp_distance=0.08,
    lift_height=0.12,
):
    direction = normalize(
        approach_direction
    )

    pre = (
        grasp_p -
        direction * pregrasp_distance
    )

    lift = grasp_p.clone()
    lift[:, 2] += lift_height

    approach = assemble(
        [
            (current_p, current_q),
            (pre, grasp_q),
            (grasp_p, grasp_q),
        ],
        [100, 60]
    )

    hold = approach[:, -1:, :].expand(
        -1, 80, -1
    )

    lift_path = segment(
        grasp_p, grasp_q,
        lift, grasp_q, 100
    )

    return (
        torch.cat(
            (approach, hold, lift_path),
            dim=1
        ),
        {
            "close_start": 160,
            "lift_start": 240,
        }
    )
