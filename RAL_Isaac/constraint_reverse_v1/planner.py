#!/usr/bin/env python3
"""Geometry-first reverse planner for grasp-constrained tabletop interaction.

The planner does NOT move an object or certify robot reachability. It:
1) finds a candidate grasp whose SR5 gripper sweep conflicts with the table;
2) searches rotations about the current support-polygon boundary;
3) finds a surface contact whose horizontal push produces the required pivot torque;
4) returns a target object motion and a robot-side push pose for physical validation.

Coordinates are metres, rotations are 3x3 matrices, and table normal is +Z.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

PROTOCOL = "ral_constraint_reverse_geometry_v1"
# Conservative proxy already used by ral_spatial_grasp.py:
# two fingers and the palm in the calibrated SR5 TCP frame.
GRIPPER_BOXES = (
    ((0.040, -0.012, -0.1385), (0.052, 0.012, 0.0165)),
    ((-0.052, -0.012, -0.1385), (-0.040, 0.012, 0.0165)),
    ((-0.052, -0.020, -0.2000), (0.052, 0.020, -0.0385)),
)


def _vec(x: Any, shape=(3,)) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Expected finite array with shape {shape}, got {a.shape}")
    return a


def normalize(x: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    n = float(np.linalg.norm(x))
    if not math.isfinite(n) or n < eps:
        raise ValueError("Cannot normalize a zero/nonfinite vector")
    return x / n


def rodrigues(axis: np.ndarray, angle: float) -> np.ndarray:
    a = normalize(_vec(axis))
    x, y, z = a
    c, s, v = math.cos(float(angle)), math.sin(float(angle)), 1.0 - math.cos(float(angle))
    return np.array([
        [c + x*x*v, x*y*v - z*s, x*z*v + y*s],
        [y*x*v + z*s, c + y*y*v, y*z*v - x*s],
        [z*x*v - y*s, z*y*v + x*s, c + z*z*v],
    ], dtype=np.float64)


def convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Monotone-chain convex hull; returns CCW vertices without duplication."""
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) == 0:
        return np.empty((0, 2), dtype=np.float64)
    p = np.unique(np.round(p, 7), axis=0)
    if len(p) <= 2:
        return p

    order = np.lexsort((p[:, 1], p[:, 0]))
    q = p[order]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower = []
    for x in q:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], x) <= 1e-10:
            lower.pop()
        lower.append(x)
    upper = []
    for x in q[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], x) <= 1e-10:
            upper.pop()
        upper.append(x)
    return np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)


def support_edges(
    surface_points_local: np.ndarray,
    object_position: np.ndarray,
    object_rotation: np.ndarray,
    table_z: float = 0.0,
    support_tolerance_m: float = 0.003,
) -> list[dict]:
    """Estimate support-polygon boundary edges from sampled object surface."""
    pts = np.asarray(surface_points_local, dtype=np.float64)
    p = _vec(object_position)
    R = _vec(object_rotation, (3, 3))
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 16:
        return []
    world = pts @ R.T + p
    zmin = float(world[:, 2].min())
    tol = max(float(support_tolerance_m), 0.0015)
    bottom = world[world[:, 2] <= zmin + tol]
    if len(bottom) < 3:
        k = max(3, int(math.ceil(0.02 * len(world))))
        bottom = world[np.argsort(world[:, 2])[:k]]
    hull = convex_hull_2d(bottom[:, :2])
    if len(hull) < 2:
        return []

    pairs = [(hull[i], hull[(i + 1) % len(hull)]) for i in range(len(hull))]
    if len(hull) == 2:
        pairs = [(hull[0], hull[1])]

    out = []
    for i, (a, b) in enumerate(pairs):
        d = b - a
        length = float(np.linalg.norm(d))
        if length < 0.004:
            continue
        axis = np.array([d[0] / length, d[1] / length, 0.0])
        pivot = np.array([(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, max(float(table_z), zmin)])
        out.append({
            "edge_id": int(i),
            "a_world": [float(a[0]), float(a[1]), float(table_z)],
            "b_world": [float(b[0]), float(b[1]), float(table_z)],
            "pivot_world": pivot.tolist(),
            "axis_world": axis.tolist(),
            "length_m": length,
            "support_points": int(len(bottom)),
        })
    return out


def _box_corners(lo, hi):
    lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    return np.asarray([
        [x, y, z]
        for x in (lo[0], hi[0])
        for y in (lo[1], hi[1])
        for z in (lo[2], hi[2])
    ], dtype=np.float64)


def gripper_sweep_clearance(
    tcp_world: np.ndarray,
    gripper_rotation_world: np.ndarray,
    table_z: float = 0.0,
    pregrasp_distance_m: float = 0.10,
    lift_height_m: float = 0.10,
) -> float:
    """Minimum table clearance over pregrasp, grasp and initial vertical lift.

    For each fixed-orientation straight segment, the minimum Z of each rigid
    corner occurs at an endpoint, so endpoint checks are sufficient for this
    half-space clearance test. This is a conservative box-proxy check, not a
    full mesh collision certificate.
    """
    tcp = _vec(tcp_world)
    R = _vec(gripper_rotation_world, (3, 3))
    approach = normalize(R[:, 2])
    poses = (
        tcp,
        tcp - approach * float(pregrasp_distance_m),
        tcp + np.array([0.0, 0.0, float(lift_height_m)]),
    )
    min_z = float("inf")
    for lo, hi in GRIPPER_BOXES:
        corners = _box_corners(lo, hi)
        local_world = corners @ R.T
        for origin in poses:
            min_z = min(min_z, float((local_world + origin[None, :])[:, 2].min()))
    return min_z - float(table_z)


def push_tool_rotation(direction_world: np.ndarray) -> np.ndarray:
    """Orient the closed SR5 gripper so its side face pushes along direction."""
    d = _vec(direction_world)
    d = normalize(np.array([d[0], d[1], 0.0]))
    z = np.array([0.0, 0.0, -1.0])  # calibrated home approach axis
    x = normalize(np.cross(d, z))
    y = normalize(np.cross(z, x))
    R = np.column_stack((x, y, z))
    if np.linalg.det(R) < 0.999:
        raise RuntimeError("Push tool frame is not right-handed")
    return R


def _select_contact(
    points_local: np.ndarray,
    normals_local: np.ndarray,
    object_position: np.ndarray,
    object_rotation: np.ndarray,
    pivot: np.ndarray,
    axis: np.ndarray,
    delta_R: np.ndarray,
    rotation_sign: float,
    robot_base: np.ndarray,
    table_z: float,
) -> dict | None:
    pts = np.asarray(points_local, dtype=np.float64)
    nrm = np.asarray(normals_local, dtype=np.float64)
    p0 = _vec(object_position)
    R0 = _vec(object_rotation, (3, 3))
    pivot = _vec(pivot)
    axis = normalize(_vec(axis))
    robot = _vec(robot_base)
    if pts.shape != nrm.shape or pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("Surface points/normals must have matching Nx3 shapes")

    pw = pts @ R0.T + p0
    nw = nrm @ R0.T
    nn = np.linalg.norm(nw, axis=1)
    valid = np.isfinite(pw).all(1) & np.isfinite(nw).all(1) & (nn > 1e-8)
    nw[valid] /= nn[valid, None]
    zmin, zmax = float(pw[:, 2].min()), float(pw[:, 2].max())
    height = max(zmax - zmin, 1e-6)
    best = None

    for i in np.where(valid)[0]:
        point = pw[i]
        normal = nw[i]
        height_fraction = (float(point[2]) - zmin) / height
        if point[2] < table_z + max(0.004, 0.12 * height):
            continue
        if height_fraction < 0.28 or height_fraction > 0.98:
            continue
        # A push-only contact must be on a side surface that faces the robot.
        if abs(float(normal[2])) > 0.55:
            continue
        to_robot = robot - point
        dist = float(np.linalg.norm(to_robot))
        if dist < 1e-6:
            continue
        facing = float(np.dot(normal, to_robot / dist))
        if facing < 0.15:
            continue
        direction = np.array([-normal[0], -normal[1], 0.0])
        dn = float(np.linalg.norm(direction))
        if dn < 0.65:
            continue
        direction /= dn

        torque_arm = float(rotation_sign * np.dot(axis, np.cross(point - pivot, direction)))
        if torque_arm <= 0.002:
            continue
        displacement = delta_R @ (point - pivot) + pivot - point
        stroke = float(np.dot(displacement, direction))
        if stroke <= 0.003:
            continue

        score = torque_arm * facing * (0.35 + 0.65 * height_fraction)
        if best is None or score > best["score"]:
            Rtool = push_tool_rotation(direction)
            # The gripper side proxy is at local y=+20 mm. Its vertical
            # contact span is local z in [-138.5, +16.5] mm.
            tcp_z = max(float(table_z) + 0.025, float(point[2]) - 0.061)
            z_local = float(np.clip(tcp_z - float(point[2]), -0.1385, 0.0165))
            side_offset = Rtool @ np.array([0.0, 0.020, z_local])
            tcp = point - side_offset
            stroke_cmd = float(np.clip(stroke + 0.012, 0.012, 0.085))
            best = {
                "surface_point_world": point.tolist(),
                "surface_normal_world": normal.tolist(),
                "push_direction_world": direction.tolist(),
                "tool_rotation_world": Rtool.tolist(),
                "push_tcp_world": tcp.tolist(),
                "precontact_tcp_world": (tcp - direction * 0.070).tolist(),
                "stroke_end_tcp_world": (tcp + direction * stroke_cmd).tolist(),
                "retreat_tcp_world": (tcp + direction * stroke_cmd + np.array([0.0, 0.0, 0.10])).tolist(),
                "stroke_m": stroke_cmd,
                "predicted_surface_displacement_m": stroke,
                "torque_arm_m_per_n": torque_arm,
                "surface_facing_score": facing,
                "contact_height_fraction": height_fraction,
                "score": score,
            }
    return best


def plan_reverse_motion(
    surface_points_local: np.ndarray,
    surface_normals_local: np.ndarray,
    grasp_tcp_local: np.ndarray,
    grasp_rotation_local: np.ndarray,
    object_position_world: np.ndarray,
    object_rotation_world: np.ndarray,
    robot_base_world: np.ndarray,
    table_z: float = 0.0,
    required_clearance_m: float = 0.004,
    min_tilt_deg: float = 5.0,
    max_tilt_deg: float = 75.0,
    tilt_step_deg: float = 5.0,
    pregrasp_distance_m: float = 0.10,
    lift_height_m: float = 0.10,
    support_tolerance_m: float = 0.003,
) -> dict:
    """Find a table-clear object tilt and a push-only contact that can induce it."""
    points = np.asarray(surface_points_local, dtype=np.float64)
    normals = np.asarray(surface_normals_local, dtype=np.float64)
    p0 = _vec(object_position_world)
    R0 = _vec(object_rotation_world, (3, 3))
    g_tcp = _vec(grasp_tcp_local)
    g_R = _vec(grasp_rotation_local, (3, 3))
    robot = _vec(robot_base_world)
    if points.shape != normals.shape or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("Expected matching surface point/normal arrays")

    initial_tcp = p0 + R0 @ g_tcp
    initial_gR = R0 @ g_R
    initial_clearance = gripper_sweep_clearance(
        initial_tcp, initial_gR, table_z, pregrasp_distance_m, lift_height_m
    )
    base = {
        "protocol": PROTOCOL,
        "initial_clearance_m": float(initial_clearance),
        "required_clearance_m": float(required_clearance_m),
        "support_edges": [],
        "candidates_tested": 0,
        "rejection_counts": {"table_penetration": 0, "insufficient_clearance": 0, "no_push_contact": 0},
        "proxy_note": "SR5 finger/palm box proxy; not full mesh collision or force feasibility certification.",
    }
    if initial_clearance >= required_clearance_m:
        return {**base, "status": "ALREADY_CLEAR"}

    edges = support_edges(points, p0, R0, table_z, support_tolerance_m)
    base["support_edges"] = edges
    if not edges:
        return {**base, "status": "NO_SUPPORT_EDGE"}

    candidates = []
    angles = np.arange(min_tilt_deg, max_tilt_deg + 0.5 * tilt_step_deg, tilt_step_deg)
    for edge in edges:
        pivot = np.asarray(edge["pivot_world"], dtype=np.float64)
        axis = normalize(np.asarray(edge["axis_world"], dtype=np.float64))
        for sign in (-1.0, 1.0):
            for deg in angles:
                angle = math.radians(float(deg)) * sign
                delta_R = rodrigues(axis, angle)
                p1 = pivot + delta_R @ (p0 - pivot)
                R1 = delta_R @ R0
                moved_points = points @ R1.T + p1
                if float(moved_points[:, 2].min()) < table_z - 0.002:
                    base["rejection_counts"]["table_penetration"] += 1
                    continue
                tcp1 = p1 + R1 @ g_tcp
                gR1 = R1 @ g_R
                clearance = gripper_sweep_clearance(
                    tcp1, gR1, table_z, pregrasp_distance_m, lift_height_m
                )
                base["candidates_tested"] += 1
                if clearance < required_clearance_m:
                    base["rejection_counts"]["insufficient_clearance"] += 1
                    continue
                contact = _select_contact(
                    points, normals, p0, R0, pivot, axis, delta_R, sign,
                    robot, table_z,
                )
                if contact is None:
                    base["rejection_counts"]["no_push_contact"] += 1
                    continue
                candidates.append({
                    "edge": edge,
                    "rotation_sign": int(sign),
                    "tilt_angle_deg": float(deg),
                    "target_object_position_world": p1.tolist(),
                    "target_object_rotation_world": R1.tolist(),
                    "predicted_grasp_tcp_world": tcp1.tolist(),
                    "predicted_grasp_rotation_world": gR1.tolist(),
                    "predicted_clearance_m": float(clearance),
                    "pivot_world": pivot.tolist(),
                    "pivot_axis_world": axis.tolist(),
                    "contact": contact,
                })
                # First feasible angle for this edge/sign is its minimum-motion solution.
                break

    if not candidates:
        return {**base, "status": "NO_GEOMETRIC_REVERSE_PLAN"}

    candidates.sort(key=lambda x: (
        x["tilt_angle_deg"],
        -float(x["contact"]["score"]),
        -x["predicted_clearance_m"],
    ))
    best = candidates[0]
    return {
        **base,
        "status": "PLAN_FOUND",
        "selected": best,
        "feasible_candidate_count": len(candidates),
        "ranking_note": "Minimum tilt first, then contact torque/facing score; no learned ranking.",
    }


def select_blocked_grasp(
    surface_points_local: np.ndarray,
    surface_normals_local: np.ndarray,
    grasp_bank: dict,
    self_collision_mask: np.ndarray,
    object_position_world: np.ndarray,
    object_rotation_world: np.ndarray,
    table_z: float = 0.0,
    min_down: float = 0.35,
    required_clearance_m: float = 0.004,
    pregrasp_distance_m: float = 0.10,
    lift_height_m: float = 0.10,
) -> dict | None:
    """Choose a high-quality mesh-antipodal grasp that is currently table-blocked."""
    p0 = _vec(object_position_world)
    R0 = _vec(object_rotation_world, (3, 3))
    keep = np.asarray(self_collision_mask, dtype=bool)
    count = len(grasp_bank["tcp"])
    if len(keep) != count:
        raise ValueError("Self-collision mask length mismatch")
    options = []
    for i in np.where(keep)[0]:
        local_R = np.asarray(grasp_bank["rotation"][i], dtype=np.float64)
        world_R = R0 @ local_R
        if float(world_R[2, 2]) > -float(min_down):
            continue
        local_tcp = np.asarray(grasp_bank["tcp"][i], dtype=np.float64)
        world_tcp = p0 + R0 @ local_tcp
        clearance = gripper_sweep_clearance(
            world_tcp, world_R, table_z, pregrasp_distance_m, lift_height_m
        )
        if clearance >= required_clearance_m:
            continue
        score = float(grasp_bank["score"][i])
        options.append({
            "bank_index": int(i),
            "score": score,
            "width_m": float(grasp_bank["width"][i]),
            "tcp_local": local_tcp.tolist(),
            "rotation_local": local_R.tolist(),
            "tcp_world": world_tcp.tolist(),
            "rotation_world": world_R.tolist(),
            "approach_world": world_R[:, 2].tolist(),
            "initial_clearance_m": float(clearance),
        })
    if not options:
        return None
    options.sort(key=lambda x: (x["score"], x["initial_clearance_m"]), reverse=True)
    return options[0]


def self_test() -> None:
    # Thin rigid cuboid resting on its broad face. A top-down grasp is blocked
    # by the table; pushing the near side toward +X should tip it about the far
    # support edge and lift the grasp sweep.
    xs = np.linspace(-0.05, 0.05, 15)
    ys = np.linspace(-0.03, 0.03, 11)
    zs = np.linspace(-0.01, 0.01, 7)
    points, normals = [], []
    for y in ys:
        for z in zs:
            points.extend(([ -0.05, y, z], [0.05, y, z]))
            normals.extend(([-1, 0, 0], [1, 0, 0]))
    for x in xs:
        for z in zs:
            points.extend(([x, -0.03, z], [x, 0.03, z]))
            normals.extend(([0, -1, 0], [0, 1, 0]))
    for x in xs:
        for y in ys:
            points.extend(([x, y, -0.01], [x, y, 0.01]))
            normals.extend(([0, 0, -1], [0, 0, 1]))
    points = np.asarray(points, dtype=np.float64)
    normals = np.asarray(normals, dtype=np.float64)
    obj_p = np.array([0.50, 0.0, 0.01])
    obj_R = np.eye(3)
    grasp_tcp = np.array([0.0, 0.0, 0.0])
    grasp_R = np.diag([1.0, -1.0, -1.0])
    initial = gripper_sweep_clearance(obj_p + obj_R @ grasp_tcp, obj_R @ grasp_R)
    assert initial < 0.004, initial
    plan = plan_reverse_motion(
        points, normals, grasp_tcp, grasp_R, obj_p, obj_R,
        robot_base_world=np.array([0.0, 0.0, 0.0]),
        required_clearance_m=0.004,
        min_tilt_deg=5.0,
        max_tilt_deg=60.0,
        tilt_step_deg=2.5,
    )
    assert plan["status"] == "PLAN_FOUND", plan
    chosen = plan["selected"]
    assert chosen["predicted_clearance_m"] >= 0.004
    assert chosen["rotation_sign"] == 1
    assert np.asarray(chosen["contact"]["push_direction_world"])[0] > 0.8
    assert chosen["contact"]["stroke_m"] > 0
    assert np.linalg.det(np.asarray(chosen["contact"]["tool_rotation_world"])) > 0.999
    print("CONSTRAINT_REVERSE_SELF_TEST_PASS", {
        "initial_clearance_m": round(plan["initial_clearance_m"], 5),
        "tilt_deg": chosen["tilt_angle_deg"],
        "predicted_clearance_m": round(chosen["predicted_clearance_m"], 5),
        "push_direction": chosen["contact"]["push_direction_world"],
        "stroke_m": round(chosen["contact"]["stroke_m"], 5),
    })


if __name__ == "__main__":
    self_test()
