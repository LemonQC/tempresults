#!/usr/bin/env python3
"""GOMP multi-object grasp-constraint reverse planning + SR5 physical pilot.

Default mode is geometry-only (--plan-only). Add --execute to physically push
with the calibrated SR5, wait for natural settling, re-check the planned grasp,
then call the existing RGB-D/GraspNet/physical lift-hold stage.

Run from RAL_Isaac with the validated leisaac/IsaacLab environment.
"""
import argparse
import json
import math
import os
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SCRIPTS = ROOT / "scripts"
RAL_MUJOCO = ROOT.parent.parent / "RAL_MuJoCo"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(ROOT))

from ral_isaac_manifest import read, write, sha
from planner import blocked_grasp_candidates, plan_reverse_motion

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--contract", type=Path, default=ROOT / "assets/sr5_contract.json")
p.add_argument("--manifest", type=Path, default=ROOT / "assets/gomp_manifest.json")
p.add_argument("--object-id", required=True, help="One official GOMP Seen object ID")
p.add_argument("--robot-urdf", type=Path, default=RAL_MUJOCO / "RobotSR5/source/assembled_portable.urdf")
p.add_argument("--robot-usd", type=Path)
p.add_argument("--out", type=Path, required=True)
p.add_argument("--seed", type=int, default=73025)
p.add_argument("--pose-attempts", type=int, default=4)
p.add_argument("--drop-mode", choices=["identity", "yaw", "so3"], default="so3")
p.add_argument("--drop-height", type=float, default=0.08)
p.add_argument("--surface-points", type=int, default=20000)
p.add_argument("--grasp-candidates", type=int, default=3000)
p.add_argument("--max-blocked-candidates", type=int, default=24)
p.add_argument("--pair-budget", type=int, default=240000)
p.add_argument("--min-down", type=float, default=0.35)
p.add_argument("--required-clearance", type=float, default=0.004)
p.add_argument("--min-tilt-deg", type=float, default=5.0)
p.add_argument("--max-tilt-deg", type=float, default=75.0)
p.add_argument("--tilt-step-deg", type=float, default=5.0)
p.add_argument("--jaw-effort", type=float, default=35.0)
p.add_argument("--width", type=int, default=640)
p.add_argument("--height", type=int, default=480)
p.add_argument("--reference-camera", choices=["wrist", "external"], default="wrist")
p.add_argument("--graspnet-python", type=Path, default=Path.home() / "miniconda3/envs/ral/bin/python")
p.add_argument("--graspnet-root", type=Path, default=RAL_MUJOCO / "third_party/graspnet-baseline")
p.add_argument("--graspnet-checkpoint", type=Path, default=RAL_MUJOCO / "third_party/graspnet-baseline/checkpoint-rs.tar")
p.add_argument("--grasp-budget", type=int, default=30)
p.add_argument("--candidate-policy", choices=["vertical", "score"], default="vertical")
p.add_argument("--rank-offset", type=int, default=0)
p.add_argument("--keep-rgbd", action="store_true")
p.add_argument("--observe-only", action="store_true", help="Observe after interaction without attempting the final grasp")
p.add_argument("--plan-only", action="store_true", help="Only compute and save the reverse plan; do not move SR5")
p.add_argument("--execute", action="store_true", help="Execute the generated physical push and verify a fresh GraspNet grasp")
p.add_argument("--skip-final-grasp", action="store_true", help="Execute push and settling only; do not launch GraspNet")
p.add_argument("--exit-on-complete", action="store_true")
AppLauncher.add_app_launcher_args(p)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)

def emit(tag, **data):
    print(tag, json.dumps(data, ensure_ascii=False, allow_nan=False), flush=True)

def random_quaternion(rng, mode):
    if mode == "identity":
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if mode == "yaw":
        theta = float(rng.uniform(-math.pi, math.pi))
        return np.array([math.cos(theta / 2), 0.0, 0.0, math.sin(theta / 2)], dtype=np.float64)
    u1, u2, u3 = rng.random(3)
    x = math.sqrt(1-u1) * math.sin(2*math.pi*u2)
    y = math.sqrt(1-u1) * math.cos(2*math.pi*u2)
    z = math.sqrt(u1) * math.sin(2*math.pi*u3)
    w = math.sqrt(u1) * math.cos(2*math.pi*u3)
    return np.array([w, x, y, z], dtype=np.float64)

def source_robot():
    # Explicit USD wins if supplied; otherwise use the calibrated URDF default.
    if a.robot_usd:
        return a.robot_usd.resolve()
    if a.robot_urdf:
        return a.robot_urdf.resolve()
    candidates = [
        RAL_MUJOCO / "RobotSR5/source/assembled_portable.urdf",
        RAL_MUJOCO / "assets/assembled_portable.urdf",
    ]
    existing = [x.resolve() for x in candidates if x.is_file()]
    if len(existing) != 1:
        raise RuntimeError("Specify --robot-urdf; candidates=" + str(existing))
    return existing[0]

def prepare_urdf(src):
    import hashlib
    import re
    import shutil
    import xml.etree.ElementTree as ET
    from urllib.parse import unquote, urlparse
    root = ET.parse(src)
    folder = (a.out / "sanitized_robot").resolve()
    meshes = folder / "meshes"
    meshes.mkdir(parents=True, exist_ok=True)
    records = []
    for mesh in root.iter("mesh"):
        raw = mesh.get("filename")
        if not raw:
            raise RuntimeError("URDF mesh has no filename")
        if raw.startswith("package://"):
            package, _, rel = raw[len("package://"):].partition("/")
            candidates = [parent / package / rel for parent in src.parents]
            candidates += [parent / rel for parent in src.parents if parent.name == package]
            found = sorted(set(x.resolve() for x in candidates if x.is_file()))
            if len(found) != 1:
                raise RuntimeError("Cannot uniquely resolve package mesh: " + raw)
            f = found[0]
        else:
            f = Path(unquote(urlparse(raw).path) if raw.startswith("file://") else raw)
            if not f.is_absolute():
                f = src.parent / f
            f = f.resolve()
        if not f.is_file():
            raise FileNotFoundError(f)
        if f.suffix.lower() != ".stl":
            raise RuntimeError("Non-STL mesh requires dependency-aware staging: " + str(f))
        token = hashlib.sha256(str(f).encode()).hexdigest()[:12]
        stem = re.sub(r"[^A-Za-z0-9_]", "_", f.stem)
        dest = meshes / ("mesh_" + token + "_" + stem + f.suffix.lower())
        shutil.copy2(f, dest)
        mesh.set("filename", str(dest))
        records.append(dict(original=raw, resolved=str(f), staged=str(dest), sha256=sha(dest)))
    dest = folder / "sr5_sanitized.urdf"
    root.write(dest, encoding="utf-8", xml_declaration=True)
    write(a.out / "urdf_sanitization.json", dict(source=str(src), staged=str(dest), meshes=records))
    return dest

try:
    source = source_robot()
    contract = read(a.contract)
    manifest = read(a.manifest)
    row = next(x for x in manifest["objects"] if x["object_id"] == a.object_id)
    if row["split"] != "train":
        raise ValueError("Development pilot must use GOMP Seen assets; Unseen is held out")
    if not source.is_file():
        raise FileNotFoundError(source)
    if not Path(row["usd_path"]).is_file():
        raise FileNotFoundError(row["usd_path"])
    if sha(Path(row["usd_path"])) != row["source_sha256"]:
        raise RuntimeError("GOMP USD hash mismatch")
    if contract["protocol"] != "ral_sr5_calibrated_contract_v1":
        raise RuntimeError("Unexpected SR5 contract")
    if a.plan_only and a.execute:
        raise ValueError("Use either --plan-only or --execute, not both")
    if not a.plan_only and not a.execute:
        raise ValueError("Choose --plan-only or --execute")
    if a.pose_attempts < 1 or a.surface_points < 1000 or a.grasp_candidates < 64:
        raise ValueError("Invalid geometry sampling budget")
    if not 0 < a.jaw_effort <= 140:
        raise ValueError("Invalid jaw effort")
    write(a.out / "startup.json", dict(
        protocol="ral_constraint_reverse_physical_pilot_v1",
        object_id=a.object_id, split=row["split"], usd_path=row["usd_path"],
        usd_sha256=row["source_sha256"], robot_source=str(source),
        plan_only=bool(a.plan_only), execute=bool(a.execute), seed=a.seed,
    ))
except Exception as e:
    write(a.out / "fatal.json", dict(error=repr(e)))
    raise

if source.suffix.lower() == ".urdf":
    source = prepare_urdf(source)

launcher = AppLauncher(a)
app = launcher.app

import numpy as np
import torch
from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema
import isaacsim.core.utils.prims as prim_utils
import isaacsim.core.utils.stage as stage_utils
import isaaclab.sim as su
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils.math import quat_from_matrix, matrix_from_quat
from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg

from ral_isaac_sr5_control import SR5BatchController, orientation_error
from ral_isaac_primitives import assemble
from ral_spatial_grasp import surface, antipodal, object_filter
from ral_isaac_grasp_stage import collect_and_grasp

DT = 1.0 / 80.0

def main():
    if not a.device.startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError("GPU Isaac Sim execution is required")
    if not a.enable_cameras:
        raise RuntimeError("Supply --enable_cameras for the final RGB-D/GraspNet grasp stage")

    sim = SimulationContext(su.SimulationCfg(dt=DT, device=a.device, use_fabric=True))
    light = su.DomeLightCfg(intensity=1800.0)
    light.func("/World/Light", light)
    stage = stage_utils.get_current_stage()
    n = 1
    origins = torch.zeros((1, 3), dtype=torch.float32, device=a.device)
    table = su.CuboidCfg(
        size=tuple(2*x for x in contract["table"]["half_size"]),
        collision_props=su.CollisionPropertiesCfg(),
    )
    prim_utils.create_prim("/World/envs/env_000000", "Xform", translation=(0.0, 0.0, 0.0))
    table.func("/World/envs/env_000000/Table", table, translation=tuple(contract["table"]["position"]))

    arm = [f"joint{i}" for i in range(1, 7)]
    jaws = ["ral_left_jaw", "ral_right_jaw"]
    joints = {j["name"]: j for j in contract["joints"]}

    if source.suffix.lower() == ".urdf":
        spawn = su.UrdfFileCfg(
            asset_path=str(source), fix_base=True, merge_fixed_joints=False,
            force_usd_conversion=True, collision_from_visuals=False,
            usd_dir=str((a.out / "converted_sr5").resolve()), usd_file_name="sr5.usd",
            joint_drive=su.UrdfFileCfg.JointDriveCfg(
                gains=su.UrdfFileCfg.JointDriveCfg.PDGainsCfg(stiffness=100.0, damping=20.0)
            ),
        )
        from isaaclab.sim.converters import UrdfConverter
        converted = UrdfConverter(spawn)
        spawn = su.UsdFileCfg(usd_path=converted.usd_path, activate_contact_sensors=True)
    else:
        spawn = su.UsdFileCfg(usd_path=str(source), activate_contact_sensors=True)

    robot_path = "/World/envs/env_000000/Robot"
    spawn.func(
        robot_path, spawn,
        translation=tuple(contract["base_position"]),
        orientation=tuple(contract["base_quaternion_wxyz"]),
    )
    robot_prim = stage.GetPrimAtPath(robot_path)
    robot_nodes = list(Usd.PrimRange(robot_prim, Usd.TraverseInstanceProxies()))
    roots = [str(x.GetPath()) for x in robot_nodes if x.HasAPI(UsdPhysics.ArticulationRootAPI)]
    bodies = [str(x.GetPath()) for x in robot_nodes if x.HasAPI(UsdPhysics.RigidBodyAPI)]
    joints_usd = [x for x in robot_nodes if x.IsA(UsdPhysics.Joint)]
    if len(roots) != 1 or len(bodies) < 8 or len(joints_usd) < 8:
        raise RuntimeError("SR5 USD articulation structure check failed")

    suffix = roots[0].split("/Robot", 1)[1]
    robot = Articulation(ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot" + suffix,
        spawn=None,
        init_state=ArticulationCfg.InitialStateCfg(
            pos=tuple(contract["base_position"]),
            rot=tuple(contract["base_quaternion_wxyz"]),
            joint_pos={k: joints[k]["home"] for k in arm + jaws},
        ),
        actuators={
            "arm": ImplicitActuatorCfg(
                joint_names_expr=arm, stiffness=1600.0, damping=100.0,
                effort_limit_sim={k: max(abs(x) for x in joints[k]["force_range"]) for k in arm},
            ),
            "jaw": ImplicitActuatorCfg(
                joint_names_expr=jaws, stiffness=1000.0, damping=35.0,
                effort_limit_sim=a.jaw_effort,
            ),
        },
    ))

    obj = RigidObject(RigidObjectCfg(
        prim_path="/World/envs/env_.*/Object",
        spawn=su.UsdFileCfg(
            usd_path=row["usd_path"], scale=tuple(row["scale"]),
            rigid_props=su.RigidBodyPropertiesCfg(
                rigid_body_enabled=True, kinematic_enabled=False,
                angular_damping=0.05, solver_position_iteration_count=16,
            ),
            mass_props=su.MassPropertiesCfg(density=1000.0),
            collision_props=su.CollisionPropertiesCfg(collision_enabled=True),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.56, 0.0, 0.35)),
    ))

    object_prim = stage.GetPrimAtPath("/World/envs/env_000000/Object")
    bbox = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(),
        [UsdGeom.Tokens.default_, UsdGeom.Tokens.render],
        useExtentsHint=False,
    ).ComputeWorldBound(object_prim).ComputeAlignedRange()
    lo = np.asarray(bbox.GetMin(), dtype=np.float64)
    hi = np.asarray(bbox.GetMax(), dtype=np.float64)
    if not np.isfinite([lo, hi]).all() or np.min(hi - lo) <= 0:
        raise RuntimeError("Invalid GOMP object USD bounds")

    # Same camera and target-filtered finger contact sensors as the existing
    # physical grasp gate. These sensors are used only for execution evidence.
    camera_spawn = su.PinholeCameraCfg(
        focal_length=18.0,
        horizontal_aperture=2*18.0*math.tan(math.radians(58.0)/2)*a.width/a.height,
        clipping_range=(0.03, 3.0),
    )
    z45 = 2**-0.5
    ext_R = torch.tensor([[0.0, z45, -z45], [1.0, 0.0, 0.0], [0.0, -z45, -z45]], device=a.device)
    ext_q = tuple(quat_from_matrix(ext_R).cpu().tolist())
    cameras = {}
    contacts = {}
    wrist = "/World/envs/env_000000/Robot/ral_optical"
    if not stage.GetPrimAtPath(wrist).IsValid():
        raise RuntimeError("Missing calibrated SR5 wrist camera link")
    for name, path, pos, rot, conv in [
        ("external", "/World/envs/env_000000/ExternalCamera", (1.26, 0.0, 0.7205), ext_q, "ros"),
        ("wrist", wrist + "/WristCamera", (0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), "opengl"),
    ]:
        cameras[0, name] = Camera(CameraCfg(
            prim_path=path, update_period=0.0, width=a.width, height=a.height,
            data_types=["rgb", "distance_to_image_plane", "instance_id_segmentation_fast"],
            colorize_instance_id_segmentation=False, update_latest_camera_pose=True,
            spawn=camera_spawn,
            offset=CameraCfg.OffsetCfg(pos=pos, rot=rot, convention=conv),
        ))

    rigid_bodies = [
        str(x.GetPath()) for x in Usd.PrimRange(object_prim, Usd.TraverseInstanceProxies())
        if x.HasAPI(UsdPhysics.RigidBodyAPI)
    ]
    if len(rigid_bodies) != 1:
        raise RuntimeError("Expected one GOMP object rigid body")
    for side in ("left", "right"):
        contacts[0, side] = ContactSensor(ContactSensorCfg(
            prim_path=f"/World/envs/env_000000/Robot/ral_{side}_finger",
            update_period=0.0, history_length=0,
            filter_prim_paths_expr=rigid_bodies,
        ))

    sim.set_camera_view(eye=[1.5, 1.5, 1.1], target=[0.56, 0.0, 0.12])
    sim.reset()
    if robot.num_instances != 1 or obj.num_instances != 1 or not robot.is_fixed_base:
        raise RuntimeError("Unexpected SR5/object tensor view")

    scenes = [PhysxSchema.PhysxSceneAPI(x) for x in stage.Traverse() if x.IsA(UsdPhysics.Scene)]
    jac = robot.root_physx_view.get_jacobians()
    gpu = jac.is_cuda and obj.data.root_pose_w.is_cuda and bool(scenes) and all(
        x.GetEnableGPUDynamicsAttr().Get() is True
        and str(x.GetBroadphaseTypeAttr().Get()).upper() == "GPU"
        for x in scenes
    )
    if not gpu:
        raise RuntimeError("GPU dynamics evidence failed")
    ctl = SR5BatchController(robot, contract)
    ctl.reset()

    contact_force_peaks = {"left": 0.0, "right": 0.0}
    track_contacts = False

    def step():
        robot.write_data_to_sim()
        sim.step(render=not a.headless)
        robot.update(DT)
        obj.update(DT)
        if track_contacts:
            for side in ("left", "right"):
                sensor = contacts[0, side]
                sensor.update(DT, force_recompute=True)
                fm = sensor.data.force_matrix_w
                if fm is not None and fm.numel() > 0:
                    contact_force_peaks[side] = max(
                        contact_force_peaks[side], float(fm.norm(dim=-1).max())
                    )

    def world_pose():
        return obj.data.root_pose_w.clone()[0]

    def wait_settled(max_steps=2400, stable_window=120):
        prev = None
        stable = 0
        last = None
        for k in range(max_steps):
            step()
            pose = world_pose()
            vel = obj.data.root_vel_w[0]
            good = (
                torch.isfinite(pose).all() and torch.isfinite(vel).all()
                and float(vel[:3].norm()) < 0.01
                and float(vel[3:].norm()) < 0.08
            )
            if good and prev is not None:
                drift = float((pose[:3] - prev[:3]).norm())
                angle = float(orientation_error(prev[3:7][None], pose[3:7][None]).norm())
                if drift < 0.0005 and angle < 0.005:
                    stable += 1
                else:
                    stable = 0
            else:
                stable = 0
            prev = pose.clone()
            last = dict(step=k+1, stable_frames=stable, linear_speed=float(vel[:3].norm()),
                        angular_speed=float(vel[3:].norm()))
            if stable >= stable_window:
                return True, last
        return False, last

    # Validate the calibrated Jacobian against finite differences before any
    # physical interaction. No object pose writes occur after initial reset.
    qhome = robot.data.default_joint_pos.clone()
    def measure_at(qstate):
        robot.write_joint_state_to_sim(qstate, torch.zeros_like(qstate))
        robot.set_joint_position_target(qstate)
        robot.write_data_to_sim()
        sim.forward()
        robot.update(DT)
        pp, qq, off = ctl.tcp_pose()
        return pp.clone(), qq.clone(), ctl.jacobian(off).clone()

    _, _, analytic = measure_at(qhome)
    cols = []
    eps = 0.002
    for jid in ctl.arm_ids:
        plus, minus = qhome.clone(), qhome.clone()
        plus[:, jid] += eps
        minus[:, jid] -= eps
        pp, qp, _ = measure_at(plus)
        pm, qm, _ = measure_at(minus)
        cols.append(torch.cat(((pp-pm)/(2*eps), orientation_error(qp, qm)/(2*eps)), dim=-1))
    numeric = torch.stack(cols, dim=-1)
    rel = (analytic-numeric).norm(dim=(1, 2)) / numeric.norm(dim=(1, 2)).clamp_min(1e-6)
    write(a.out / "jacobian_check.json", dict(relative_error=rel.cpu().tolist(), epsilon_rad=eps))
    if not bool(torch.isfinite(rel).all() and (rel < 0.15).all()):
        raise RuntimeError("SR5 Jacobian finite-difference check failed")
    ctl.reset()

    # Extract the exact GOMP USD surface once in metric object-root coordinates.
    surface_points, surface_normals, surface_meta = surface(
        stage, "/World/envs/env_000000/Object", seed=a.seed, count=a.surface_points
    )
    # USD triangle winding can differ between assets. Use the signed surface
    # orientation integral to correct a globally inward normal convention.
    normal_orientation_score = float(np.mean(np.sum(
        surface_normals * (surface_points - surface_points.mean(axis=0)), axis=1
    )))
    normals_flipped_global = normal_orientation_score < 0.0
    if normals_flipped_global:
        surface_normals = -surface_normals
    bank = antipodal(
        surface_points, surface_normals, seed=a.seed,
        limit=a.grasp_candidates, pair_budget=a.pair_budget,
    )
    if len(bank["tcp"]) == 0:
        raise RuntimeError("No mesh-antipodal candidates generated")
    self_mask = object_filter(bank, surface_points, "cpu")
    write(a.out / "mesh_grasp_inventory.json", dict(
        surface=surface_meta, sampled_points=int(len(surface_points)),
        normal_orientation_score=normal_orientation_score,
        normals_flipped_global=bool(normals_flipped_global),
        antipodal_candidates=int(len(bank["tcp"])),
        self_collision_free=int(self_mask.sum()),
    ))

    rng = np.random.default_rng(a.seed)
    table_z = float(contract["table"]["position"][2] + contract["table"]["half_size"][2])
    chosen = None
    plan = None
    initial_pose = None
    attempt_records = []
    for attempt in range(a.pose_attempts):
        q = random_quaternion(rng, a.drop_mode)
        R = matrix_from_quat(torch.tensor(q, dtype=torch.float32, device=a.device)).cpu().numpy()
        local_world = surface_points @ R.T
        root_z = table_z + a.drop_height - float(local_world[:, 2].min())
        pose = obj.data.root_pose_w.clone()
        pose[0, :3] = torch.tensor([0.56, 0.0, root_z], dtype=torch.float32, device=a.device)
        pose[0, 3:7] = torch.tensor(q, dtype=torch.float32, device=a.device)
        obj.write_root_pose_to_sim(pose)
        obj.write_root_velocity_to_sim(torch.zeros_like(obj.data.root_vel_w))
        obj.reset()
        obj.write_data_to_sim()
        settled, settle_diag = wait_settled()
        if not settled:
            attempt_records.append(dict(attempt=attempt, settled=False, reason="INITIAL_SETTLING_TIMEOUT", diagnostic=settle_diag))
            continue

        pose_now = world_pose().detach().cpu().numpy()
        p_now = pose_now[:3]
        R_now = matrix_from_quat(torch.tensor(pose_now[3:7], dtype=torch.float32, device=a.device)).cpu().numpy()
        blocked_pool = blocked_grasp_candidates(
            surface_points, surface_normals, bank, self_mask,
            p_now, R_now, table_z=table_z, min_down=a.min_down,
            required_clearance_m=a.required_clearance,
            limit=a.max_blocked_candidates,
        )
        if not blocked_pool:
            attempt_records.append(dict(attempt=attempt, settled=True, reason="NO_BLOCKED_GRASP_CANDIDATE"))
            continue

        candidate_plans = []
        plan_status_counts = {}
        for blocked in blocked_pool:
            candidate_plan = plan_reverse_motion(
                surface_points, surface_normals,
                blocked["tcp_local"], blocked["rotation_local"],
                p_now, R_now, np.asarray(contract["base_position"], dtype=np.float64),
                table_z=table_z, required_clearance_m=a.required_clearance,
                min_tilt_deg=a.min_tilt_deg, max_tilt_deg=a.max_tilt_deg,
                tilt_step_deg=a.tilt_step_deg,
            )
            status = candidate_plan["status"]
            plan_status_counts[status] = plan_status_counts.get(status, 0) + 1
            if status == "PLAN_FOUND":
                contact_score = float(candidate_plan["selected"]["contact"]["score"])
                candidate_plans.append((
                    float(candidate_plan["selected"]["tilt_angle_deg"]),
                    -float(blocked["score"]),
                    -contact_score,
                    blocked,
                    candidate_plan,
                ))

        if not candidate_plans:
            attempt_records.append(dict(
                attempt=attempt, settled=True, reason="NO_GEOMETRIC_REVERSE_PLAN",
                blocked_candidate_count=len(blocked_pool),
                plan_status_counts=plan_status_counts,
            ))
            continue

        candidate_plans.sort(key=lambda x: (x[0], x[1], x[2]))
        _, _, _, blocked, candidate_plan = candidate_plans[0]
        attempt_records.append(dict(
            attempt=attempt, settled=True, blocked_grasp=blocked,
            blocked_candidate_count=len(blocked_pool),
            feasible_reverse_plans=len(candidate_plans),
            plan_status_counts=plan_status_counts,
            plan_status=candidate_plan["status"],
            initial_clearance_m=candidate_plan["initial_clearance_m"],
            candidates_tested=candidate_plan["candidates_tested"],
        ))
        chosen, plan, initial_pose = blocked, candidate_plan, pose_now
        break

    write(a.out / "pose_attempts.json", dict(attempts=attempt_records))
    if plan is None:
        report = dict(
            protocol="ral_constraint_reverse_physical_pilot_v1",
            status="NO_REVERSE_PLAN_FOUND",
            object_id=a.object_id, split=row["split"], seed=a.seed,
            pose_attempts=a.pose_attempts, attempts=attempt_records,
            note="No candidate under the current finite mesh-grasp/support-edge/tilt search. This is not an ungraspability label.",
            formal_ready=False,
        )
        write(a.out / "reverse_summary.json", report)
        emit("RAL_CONSTRAINT_REVERSE", status=report["status"], object_id=a.object_id)
        return 0

    selected = plan["selected"]
    write(a.out / "reverse_plan.json", dict(
        object_id=a.object_id, seed=a.seed, initial_object_pose=initial_pose.tolist(),
        blocked_grasp=chosen, plan=plan,
    ))
    emit("RAL_REVERSE_PLAN", object_id=a.object_id,
         initial_clearance_m=plan["initial_clearance_m"],
         tilt_deg=selected["tilt_angle_deg"],
         predicted_clearance_m=selected["predicted_clearance_m"],
         push_direction=selected["contact"]["push_direction_world"],
         stroke_m=selected["contact"]["stroke_m"])

    if a.plan_only:
        write(a.out / "reverse_summary.json", dict(
            protocol="ral_constraint_reverse_physical_pilot_v1",
            status="PLAN_ONLY_COMPLETE", object_id=a.object_id,
            plan_status=plan["status"], initial_clearance_m=plan["initial_clearance_m"],
            predicted_clearance_m=selected["predicted_clearance_m"],
            tilt_deg=selected["tilt_angle_deg"], physical_execution=False,
            formal_ready=False,
        ))
        return 0

    # Physical execution: no pose teleport, external forces or object attachment.
    device = a.device
    tcp0, q0, _ = ctl.tcp_pose()
    tool_R = torch.tensor(selected["contact"]["tool_rotation_world"], dtype=torch.float32, device=device)
    tool_q = quat_from_matrix(tool_R)
    push_tcp = torch.tensor(selected["contact"]["push_tcp_world"], dtype=torch.float32, device=device).reshape(1, 3)
    pre_tcp = torch.tensor(selected["contact"]["precontact_tcp_world"], dtype=torch.float32, device=device).reshape(1, 3)
    end_tcp = torch.tensor(selected["contact"]["stroke_end_tcp_world"], dtype=torch.float32, device=device).reshape(1, 3)
    retreat_tcp = torch.tensor(selected["contact"]["retreat_tcp_world"], dtype=torch.float32, device=device).reshape(1, 3)
    home_p = torch.tensor(contract["tcp"]["home_world_position"], dtype=torch.float32, device=device).reshape(1, 3)
    home_R = torch.tensor(contract["tcp"]["home_world_rotation"], dtype=torch.float32, device=device)
    home_q = quat_from_matrix(home_R).reshape(1, 4)
    tool_q = tool_q.reshape(1, 4)
    targets = robot.data.joint_pos[:, ctl.arm_ids].clone()
    phase_records = []

    def phase(name, target_p, target_q, waypoints=100):
        nonlocal targets
        start_p, start_q, _ = ctl.tcp_pose()
        trajectory = assemble([(start_p.clone(), start_q.clone()), (target_p, target_q)], [waypoints])
        idx = 0
        age = 0
        peak = 0.0
        done = False
        failed = False
        for k in range(waypoints * 18 + 400):
            now, rot, offset = ctl.tcp_pose()
            goal = trajectory[0, idx]
            ep = goal[:3] - now[0]
            er = orientation_error(goal[3:].reshape(1, 4), rot)[0]
            pe = float(ep.norm())
            ae = float(er.norm())
            j = ctl.jacobian(offset)
            jt = j.transpose(1, 2)
            err = torch.cat((ep.reshape(1, 3)*0.20, er.reshape(1, 3)*0.15), dim=-1)
            dq = (jt @ torch.linalg.solve(
                j @ jt + 0.05**2 * ctl.eye, err.unsqueeze(-1)
            )).squeeze(-1)
            current = robot.data.joint_pos[:, ctl.arm_ids]
            limits = robot.data.soft_joint_pos_limits[:, ctl.arm_ids]
            ok = bool(torch.isfinite(dq).all() and math.isfinite(pe) and math.isfinite(ae))
            if not ok or age > 400 or pe > 0.10:
                failed = True
                break
            proposal = targets + torch.nan_to_num(dq, nan=0.0, posinf=0.0, neginf=0.0).clamp(-0.008, 0.008)
            proposal = torch.maximum(torch.minimum(proposal, current + 0.08), current - 0.08)
            proposal = torch.maximum(torch.minimum(proposal, limits[..., 1]), limits[..., 0])
            targets = proposal
            robot.set_joint_position_target(targets, joint_ids=ctl.arm_ids)
            peak = max(peak, pe)
            reached = pe < 0.006 and ae < 0.05
            if reached and idx == waypoints - 1:
                done = True
                step()
                break
            if reached and idx < waypoints - 1:
                idx += 1
                age = 0
            else:
                age += 1
            step()
        result = dict(stage=name, ok=bool(done and not failed), steps=k+1,
                      peak_position_error_m=peak, final_waypoint=int(idx),
                      failed=bool(failed))
        phase_records.append(result)
        write(a.out / "push_tracking.json", dict(phases=phase_records))
        emit("RAL_REVERSE_PHASE", **result)
        return bool(done and not failed)

    track_contacts = True
    ctl.command_jaws(torch.tensor([[joints["ral_left_jaw"]["home"], joints["ral_right_jaw"]["home"]]], dtype=torch.float32, device=device))
    for _ in range(80):
        step()

    up = torch.tensor([[0.0, 0.0, 0.10]], dtype=torch.float32, device=device)
    high_tcp = pre_tcp + up
    ok = phase("push_high", high_tcp, tool_q, 120)
    if ok:
        ok = phase("push_precontact", pre_tcp, tool_q, 100)
    if ok:
        ok = phase("push_contact", push_tcp, tool_q, 80)
    if ok:
        ok = phase("push_stroke", end_tcp, tool_q, 120)
    # Always attempt a conservative retreat after contact has started.
    if any(x["stage"] in ("push_contact", "push_stroke") and x["ok"] for x in phase_records):
        phase("push_retreat", retreat_tcp, tool_q, 100)
    phase("return_home", home_p, home_q, 120)

    track_contacts = False
    contact_forces = {"peak_contact_forces_n": contact_force_peaks}
    for side in ("left", "right"):
        sensor = contacts[0, side]
        sensor.update(DT, force_recompute=True)
        fm = sensor.data.force_matrix_w
        contact_forces[side] = None if fm is None or fm.numel() == 0 else float(fm.norm(dim=-1).max())

    settled, settle_diag = wait_settled()
    post = world_pose().detach().cpu().numpy()
    before = np.asarray(initial_pose, dtype=np.float64)
    shift = float(np.linalg.norm(post[:3] - before[:3]))
    dot = float(np.clip(abs(np.dot(post[3:7], before[3:7])), 0.0, 1.0))
    rotation_rad = float(2.0 * math.acos(dot))
    actual_R = matrix_from_quat(torch.tensor(post[3:7], dtype=torch.float32, device=device)).cpu().numpy()
    actual_clearance = gripper_sweep_clearance(
        post[:3] + actual_R @ np.asarray(chosen["tcp_local"]),
        actual_R @ np.asarray(chosen["rotation_local"]),
        table_z=table_z,
    )
    push_record = dict(
        status="PUSH_AND_SETTLE_COMPLETE" if settled else "SETTLING_UNRESOLVED",
        phases=phase_records, contact_forces_n=contact_forces,
        before_pose=before.tolist(), after_pose=post.tolist(),
        translation_m=shift, rotation_rad=rotation_rad,
        settled=bool(settled), settling_diagnostic=settle_diag,
        planned_grasp_clearance_before_m=plan["initial_clearance_m"],
        planned_grasp_clearance_after_m=float(actual_clearance),
        planned_grasp_clearance_released=bool(actual_clearance >= a.required_clearance),
        no_object_pose_teleport_after_initial_reset=True,
    )
    write(a.out / "interaction_summary.json", push_record)
    emit("RAL_REVERSE_PUSH_RESULT", status=push_record["status"],
         shift_m=shift, rotation_rad=rotation_rad,
         planned_clearance_after_m=actual_clearance,
         settled=settled)

    if not settled or actual_clearance < a.required_clearance or a.skip_final_grasp:
        final = dict(
            protocol="ral_constraint_reverse_physical_pilot_v1",
            status=("PUSH_COMPLETE_CLEARANCE_NOT_RELEASED" if settled and actual_clearance < a.required_clearance
                    else "PUSH_COMPLETE_GRASP_SKIPPED" if settled else "SETTLING_UNRESOLVED"),
            object_id=a.object_id, plan=plan, interaction=push_record,
            final_grasp_attempted=False, formal_ready=False,
        )
        write(a.out / "reverse_summary.json", final)
        return 0

    # Reuse the existing calibrated RGB-D -> GraspNet -> pregrasp/approach ->
    # bilateral contact -> lift/hold gate. Pass the post-push pose as the new
    # baseline so the grasp stage does not mistake the intentional push for drift.
    post_t = torch.tensor(post, dtype=torch.float32, device=device).reshape(1, 7)
    grasp_rc = collect_and_grasp(
        a, sim, robot, obj, ctl, step, cameras, contacts,
        torch.tensor([0], dtype=torch.long, device=device),
        torch.tensor([0], dtype=torch.long, device=device),
        origins, post_t, lo, hi, row, DT,
    )
    try:
        grasp_summary = read(a.out / "summary.json")
    except Exception:
        grasp_summary = dict(status="GRASP_SUMMARY_MISSING", return_code=grasp_rc)
    grasp_summary["reverse_plan_status"] = plan["status"]
    grasp_summary["reverse_interaction"] = push_record
    grasp_summary["planned_grasp_clearance_before_m"] = plan["initial_clearance_m"]
    grasp_summary["planned_grasp_clearance_after_m"] = float(actual_clearance)
    grasp_summary["formal_ready"] = False
    write(a.out / "summary.json", grasp_summary)
    write(a.out / "reverse_summary.json", dict(
        protocol="ral_constraint_reverse_physical_pilot_v1",
        status="COMPLETE",
        object_id=a.object_id, plan=plan, interaction=push_record,
        grasp=grasp_summary, formal_ready=False,
        note="The post-push GraspNet candidate may differ from the mesh-antipodal candidate used for reverse planning; both are logged separately.",
    ))
    return int(grasp_rc)

try:
    rc = main()
except Exception as e:
    write(a.out / "fatal.json", dict(error=repr(e), traceback=traceback.format_exc()))
    emit("RAL_CONSTRAINT_REVERSE_FATAL", error=repr(e))
    rc = 2

if a.exit_on_complete and a.headless:
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
app.close()
raise SystemExit(rc)
