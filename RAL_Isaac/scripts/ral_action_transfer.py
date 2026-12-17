"""Support-plane-aware transfer of a recorded object interaction.

The transfer preserves the action's coordinates in a tangent frame attached to
the object's support plane. It deliberately does not rotate a horizontal push
into the new object's vertical direction when the support face changes.
"""
import numpy as np


def _finite_vector(value, size, name):
    out = np.asarray(value, dtype=np.float64).reshape(size)
    if not np.isfinite(out).all():
        raise ValueError(f"{name} contains non-finite values")
    return out


def quat_wxyz_to_matrix(quaternion):
    q = _finite_vector(quaternion, 4, "quaternion")
    norm = float(np.linalg.norm(q))
    if norm < 1e-8:
        raise ValueError("quaternion is degenerate")
    w, x, y, z = q / norm
    return np.asarray([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ], dtype=np.float64)


def _support_tangent_basis(gravity_in_object, reference_axis):
    g = gravity_in_object / np.linalg.norm(gravity_in_object)
    u = reference_axis - float(np.dot(reference_axis, g)) * g
    norm = float(np.linalg.norm(u))
    if norm < 1e-8:
        raise ValueError("reference axis is parallel to the support normal")
    u = u / norm
    v = np.cross(g, u)
    v_norm = float(np.linalg.norm(v))
    if v_norm < 1e-8:
        raise ValueError("support tangent basis is degenerate")
    return u, v / v_norm, g


def transfer_support_tangent(
    template_pose,
    target_pose,
    start_tcp,
    end_tcp,
    support_normal=(0.0, 0.0, 1.0),
    max_source_vertical_fraction=0.10,
):
    """Transfer a horizontal TCP sweep between two stable poses of one object.

    Poses and TCP endpoints use environment-local XYZ and WXYZ quaternions.
    The support normal is expressed in the environment frame.
    """
    template_pose = _finite_vector(template_pose, 7, "template_pose")
    target_pose = _finite_vector(target_pose, 7, "target_pose")
    start_tcp = _finite_vector(start_tcp, 3, "start_tcp")
    end_tcp = _finite_vector(end_tcp, 3, "end_tcp")
    normal = _finite_vector(support_normal, 3, "support_normal")
    normal_norm = float(np.linalg.norm(normal))
    if normal_norm < 1e-8:
        raise ValueError("support_normal is degenerate")
    normal /= normal_norm

    delta = end_tcp - start_tcp
    distance = float(np.linalg.norm(delta))
    if distance < 0.05:
        raise ValueError("recorded TCP sweep is too short")
    source_vertical_fraction = abs(float(np.dot(delta / distance, normal)))
    if source_vertical_fraction > max_source_vertical_fraction:
        raise ValueError(
            "recorded action is not sufficiently tangent to the source support plane"
        )

    R_source = quat_wxyz_to_matrix(template_pose[3:7])
    R_target = quat_wxyz_to_matrix(target_pose[3:7])
    gravity_source = R_source.T @ normal
    gravity_target = R_target.T @ normal

    # Use one canonical object axis for both support frames. Maximize its
    # projection onto both tangent planes to avoid a near-singular basis.
    axes = np.eye(3, dtype=np.float64)
    scores = []
    for axis in axes:
        ps = axis - float(np.dot(axis, gravity_source)) * gravity_source
        pt = axis - float(np.dot(axis, gravity_target)) * gravity_target
        scores.append(min(float(np.linalg.norm(ps)), float(np.linalg.norm(pt))))
    reference_axis_index = int(np.argmax(scores))
    reference_axis = axes[reference_axis_index]
    if scores[reference_axis_index] < 0.25:
        raise ValueError("no stable shared object axis for support tangent frames")

    u_source, v_source, g_source = _support_tangent_basis(
        gravity_source, reference_axis
    )
    u_target, v_target, g_target = _support_tangent_basis(
        gravity_target, reference_axis
    )

    # Express the source sweep and start point in the source support frame.
    delta_object = R_source.T @ delta
    action_u = float(np.dot(delta_object, u_source))
    action_v = float(np.dot(delta_object, v_source))
    action_h = float(np.dot(delta_object, g_source))
    if abs(action_h) > max_source_vertical_fraction * distance:
        raise ValueError("source action has excessive support-normal motion")

    start_object = R_source.T @ (start_tcp - template_pose[:3])
    start_u = float(np.dot(start_object, u_source))
    start_v = float(np.dot(start_object, v_source))
    start_h = float(np.dot(start_object, g_source))

    target_delta_object = action_u * u_target + action_v * v_target
    target_delta = R_target @ target_delta_object
    target_delta = target_delta - float(np.dot(target_delta, normal)) * normal
    target_delta_norm = float(np.linalg.norm(target_delta))
    if target_delta_norm < 1e-8:
        raise ValueError("transferred support-tangent action is degenerate")
    target_delta *= distance / target_delta_norm

    target_start_object = (
        start_u * u_target + start_v * v_target + start_h * g_target
    )
    target_start = target_pose[:3] + R_target @ target_start_object
    target_end = target_start + target_delta
    target_direction = target_delta / distance
    target_vertical_fraction = abs(float(np.dot(target_direction, normal)))

    diagnostics = {
        "method": "support_tangent_object_frame_v1",
        "support_normal_environment": normal.tolist(),
        "source_gravity_object": g_source.tolist(),
        "target_gravity_object": g_target.tolist(),
        "reference_axis_object_index": reference_axis_index,
        "reference_axis_object": reference_axis.tolist(),
        "source_tangent_basis_object": [u_source.tolist(), v_source.tolist()],
        "target_tangent_basis_object": [u_target.tolist(), v_target.tolist()],
        "source_start_support_coordinates_m": [start_u, start_v, start_h],
        "target_start_support_coordinates_m": [start_u, start_v, start_h],
        "source_action_support_components_m": [action_u, action_v, action_h],
        "source_action_vertical_fraction": source_vertical_fraction,
        "target_action_vertical_fraction": target_vertical_fraction,
        "source_action_distance_m": distance,
        "target_action_distance_m": float(np.linalg.norm(target_end - target_start)),
        "source_start_height_above_object_origin_m": start_h,
        "target_start_height_above_object_origin_m": float(
            np.dot(target_start - target_pose[:3], normal)
        ),
    }
    return {
        "start": target_start.tolist(),
        "end": target_end.tolist(),
        "direction": target_direction.tolist(),
        "diagnostics": diagnostics,
    }


def assess_support_transfer(
    start_tcp,
    end_tcp,
    target_pose,
    object_corners,
    support_normal=(0.0, 0.0, 1.0),
    support_plane_offset=0.0,
    finger_clearance_m=None,
    min_start_standoff_m=0.005,
    max_start_standoff_m=0.22,
    max_cross_track_m=0.025,
    min_entry_depth_m=0.005,
    contact_height_margin_m=0.010,
):
    """Conservative geometric preflight using the asset's oriented-box corners.

    This is a support/contact corridor gate, not a mesh collision checker.
    """
    start = _finite_vector(start_tcp, 3, "start_tcp")
    end = _finite_vector(end_tcp, 3, "end_tcp")
    pose = _finite_vector(target_pose, 7, "target_pose")
    corners = np.asarray(object_corners, dtype=np.float64).reshape(-1, 3)
    if corners.shape[0] < 4 or not np.isfinite(corners).all():
        raise ValueError("object_corners must contain at least four finite points")
    normal = _finite_vector(support_normal, 3, "support_normal")
    normal_norm = float(np.linalg.norm(normal))
    if normal_norm < 1e-8:
        raise ValueError("support_normal is degenerate")
    normal /= normal_norm

    R = quat_wxyz_to_matrix(pose[3:7])
    vertices = pose[:3] + (R @ corners.T).T
    delta = end - start
    distance = float(np.linalg.norm(delta))
    reasons = []
    if distance < 1e-6:
        return {"accepted": False, "reasons": ["DEGENERATE_ACTION"], "metrics": {}}

    vertical_fraction = abs(float(np.dot(delta / distance, normal)))
    tangent = delta - float(np.dot(delta, normal)) * normal
    tangent_norm = float(np.linalg.norm(tangent))
    if tangent_norm < 1e-6:
        return {"accepted": False, "reasons": ["ACTION_NOT_TANGENT_TO_SUPPORT_PLANE"], "metrics": {}}
    direction = tangent / tangent_norm
    perpendicular = np.cross(normal, direction)
    perpendicular /= max(float(np.linalg.norm(perpendicular)), 1e-8)

    object_s = vertices @ direction
    object_t = vertices @ perpendicular
    start_s = float(np.dot(start, direction))
    end_s = float(np.dot(end, direction))
    start_t = float(np.dot(start, perpendicular))
    s_min, s_max = float(object_s.min()), float(object_s.max())
    t_min, t_max = float(object_t.min()), float(object_t.max())
    standoff = s_min - start_s
    cross_track_outside = max(t_min - start_t, start_t - t_max, 0.0)
    object_heights = vertices @ normal - support_plane_offset
    start_height = float(np.dot(start, normal) - support_plane_offset)
    support_gap = float(object_heights.min())
    object_height_max = float(object_heights.max())

    if vertical_fraction > 0.02:
        reasons.append("ACTION_NOT_TANGENT_TO_SUPPORT_PLANE")
    if support_gap < -0.020 or support_gap > 0.030:
        reasons.append("OBJECT_NOT_ON_SUPPORT_PLANE")
    if standoff < min_start_standoff_m:
        reasons.append("START_NOT_OUTSIDE_NEAR_OBJECT_BOUNDARY")
    if standoff > max_start_standoff_m:
        reasons.append("START_TOO_FAR_FROM_OBJECT")
    if cross_track_outside > max_cross_track_m:
        reasons.append("ACTION_MISSES_OBJECT_FOOTPRINT")
    if end_s - s_min < min_entry_depth_m:
        reasons.append("ACTION_DOES_NOT_REACH_OBJECT")
    if (
        start_height < float(object_heights.min()) + contact_height_margin_m
        or start_height > object_height_max - contact_height_margin_m
    ):
        reasons.append("CONTACT_HEIGHT_OUTSIDE_OBJECT_BOUNDS")
    if finger_clearance_m is not None and (not np.isfinite(float(finger_clearance_m)) or float(finger_clearance_m) < 0.002):
        reasons.append("FINGER_SUPPORT_CLEARANCE_LOW")

    metrics = {
        "action_distance_m": distance,
        "action_vertical_fraction": vertical_fraction,
        "object_support_gap_m": support_gap,
        "object_height_max_m": object_height_max,
        "start_height_above_support_m": start_height,
        "start_standoff_from_near_boundary_m": standoff,
        "start_cross_track_m": start_t,
        "object_cross_track_min_m": t_min,
        "object_cross_track_max_m": t_max,
        "cross_track_outside_m": cross_track_outside,
        "entry_depth_m": end_s - s_min,
        "finger_clearance_m": (
            None if finger_clearance_m is None else float(finger_clearance_m)
        ),
    }
    return {
        "accepted": not reasons,
        "reasons": reasons,
        "metrics": metrics,
        "geometry_proxy": "asset_oriented_box_support_corridor_not_mesh_collision",
    }
