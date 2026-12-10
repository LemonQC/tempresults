#!/usr/bin/env python3
"""Isaac Lab 5.0 native GPU physics and asset audit (no PPO).
Run using the existing Isaac Lab environment, not the MuJoCo interpreter.
Directly load official USDs at official scales; every object gets a distinct
physical environment and a recorded status, including failed composition.
"""
import argparse
import json
from pathlib import Path
import time
from ral_isaac_manifest import read,write,sha
from isaaclab.app import AppLauncher

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--mode",choices=("smoke","assets","robot"),default="smoke")
p.add_argument("--manifest",type=Path)
p.add_argument("--out",type=Path,required=True)
p.add_argument("--ids",nargs="+",help="Explicit object IDs for an audit shard")
p.add_argument("--num-envs",type=int,default=16)
p.add_argument("--steps",type=int,default=240)
p.add_argument("--spacing",type=float,default=2.5)
p.add_argument("--drop-quat",nargs=4,type=float,default=[1.,0.,0.,0.],help="Initial object orientation wxyz; diagnostic alternate pose")
p.add_argument("--settle-window",type=float,default=0.,help="Require every step in final N seconds below existing speed thresholds; 0 preserves original audit")
p.add_argument("--robot-urdf",type=Path)
p.add_argument("--robot-usd",type=Path)
p.add_argument("--arm-joints",nargs=6,default=[f"joint{i}" for i in range(1,7)])
p.add_argument("--jaw-joints",nargs=2,default=["ral_left_jaw","ral_right_jaw"])
p.add_argument("--home",nargs=6,type=float,help="Verified SR5 home joint angles in radians")
p.add_argument("--robot-probe-motion",action="store_true",help="Small joint-1 motion in simulation only")
AppLauncher.add_app_launcher_args(p)
a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
write(a.out/"startup.json",dict(status="LAUNCHING",mode=a.mode,device=a.device))
launcher=AppLauncher(a)
app=launcher.app

import numpy as np
import torch
from pxr import Usd,UsdGeom,UsdPhysics
import isaacsim.core.utils.prims as prim_utils
import isaacsim.core.utils.stage as stage_utils
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject,RigidObjectCfg,Articulation,ArticulationCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sim import SimulationContext

DT=1./80.
def status(name,**kw):
    print(name,json.dumps(kw,allow_nan=False),flush=True)

def sim_new():
    if not str(a.device).startswith("cuda"):raise RuntimeError("Use GPU PhysX (--device cuda:0)")
    if not torch.cuda.is_available():raise RuntimeError("Torch CUDA unavailable")
    s=SimulationContext(sim_utils.SimulationCfg(dt=DT,device=a.device,use_fabric=True))
    light=sim_utils.DomeLightCfg(intensity=1800.,color=(.8,.8,.8))
    light.func("/World/Light",light)
    status("RAL_ISAAC_GPU",gpu=torch.cuda.get_device_name(torch.device(a.device)),device=str(s.device))
    return s

def origin(i):
    w=max(1,int(np.ceil(np.sqrt(a.num_envs))))
    return (float(i%w)*a.spacing,float(i//w)*a.spacing,0.)

def table(path):
    cfg=sim_utils.CuboidCfg(size=(1.5,1.5,.08),collision_props=sim_utils.CollisionPropertiesCfg(),
                           visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.35,.38,.42)))
    cfg.func(path,cfg,translation=(0.,0.,-.04))

def rigid_props():
    return sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=True,kinematic_enabled=False,disable_gravity=False,
           linear_damping=0.,angular_damping=.05,max_depenetration_velocity=3.,
           enable_gyroscopic_forces=True,solver_position_iteration_count=16,solver_velocity_iteration_count=1,
           sleep_threshold=.005,stabilization_threshold=.001)

def describe_prim(stage,path):
    prim=stage.GetPrimAtPath(path)
    if not prim:raise RuntimeError("Missing spawned USD prim "+path)
    descendants=list(Usd.PrimRange(prim,Usd.TraverseInstanceProxies()))
    visible=[]
    for q in descendants:
        if not q.IsA(UsdGeom.Mesh):continue
        im=UsdGeom.Imageable(q)
        if im.ComputeVisibility()==UsdGeom.Tokens.invisible or im.ComputePurpose() not in (UsdGeom.Tokens.default_,UsdGeom.Tokens.render):continue
        pts=UsdGeom.Mesh(q).GetPointsAttr().Get()
        if pts is not None and len(pts)>0:visible.append(str(q.GetPath()))
    bodies=[str(q.GetPath()) for q in descendants if q.HasAPI(UsdPhysics.RigidBodyAPI)]
    colliders=[str(q.GetPath()) for q in descendants if q.HasAPI(UsdPhysics.CollisionAPI)]
    cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render],useExtentsHint=False)
    bb=cache.ComputeWorldBound(prim).ComputeAlignedRange()
    lo=np.asarray(bb.GetMin(),float);hi=np.asarray(bb.GetMax(),float);size=hi-lo
    return dict(mesh_paths=visible,rigid_body_paths=bodies,collision_paths=colliders,
                bbox_min=lo.tolist(),bbox_max=hi.tolist(),dimensions_m=size.tolist())

def asset_rows():
    if a.mode=="smoke":return [dict(object_id=f"smoke_{i:03d}",source="synthetic_smoke_only") for i in range(a.num_envs)]
    if not a.manifest:raise RuntimeError("--manifest required")
    m=read(a.manifest)
    if m["protocol"]!="ral_isaac_native_assets_v1":raise RuntimeError("Invalid native manifest")
    rows=m["objects"]
    if a.ids:
        wanted=set(a.ids);rows=[x for x in rows if x["object_id"] in wanted]
        if {x["object_id"] for x in rows}!=wanted:raise RuntimeError("Requested ID not in manifest")
    if not rows:raise RuntimeError("Empty audit shard")
    if len(rows)>a.num_envs:raise RuntimeError("Use smaller shard or increase --num-envs")
    return rows

def audit_assets():
    rows=asset_rows();sim=sim_new();stage=stage_utils.get_current_stage()
    q=np.asarray(a.drop_quat,float)
    if not np.isfinite(q).all() or np.linalg.norm(q)<1e-9:raise ValueError("Invalid drop quaternion")
    q=tuple((q/np.linalg.norm(q)).tolist())
    window=int(np.ceil(a.settle_window/DT))
    if a.settle_window<0 or window>=a.steps:raise ValueError("Invalid settle window")
    objects=[];results={};positions=[]
    for i,row in enumerate(rows):
        oid=row["object_id"];env=f"/World/envs/env_{i}";path=env+"/Object";o=origin(i)
        rec=dict(object_id=oid,source=row["source"],environment=i,status="SPAWNING")
        results[oid]=rec;write(a.out/"asset_audit.json",list(results.values()))
        prim_utils.create_prim(env,"Xform",translation=o)
        table(env+"/Table")
        try:
            if a.mode=="smoke":
                spawn=sim_utils.CuboidCfg(size=(.06,.08,.10),rigid_props=rigid_props(),
                    collision_props=sim_utils.CollisionPropertiesCfg(),mass_props=sim_utils.MassPropertiesCfg(mass=.1))
            else:
                pathfile=Path(row["usd_path"])
                if not pathfile.is_file() or sha(pathfile)!=row["source_sha256"]:raise RuntimeError("USD file missing/changed")
                spawn=sim_utils.UsdFileCfg(usd_path=str(pathfile),scale=tuple(row["scale"]),
                    rigid_props=rigid_props(),mass_props=sim_utils.MassPropertiesCfg(density=1000.),
                    collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True))
            # The same native UsdFileCfg and physics properties as GOMP; unlike
            # its training runner this gate does not use SE(3)-DiF or grasp cache.
            obj=RigidObject(RigidObjectCfg(prim_path=path,spawn=spawn,
                     init_state=RigidObjectCfg.InitialStateCfg(pos=(0.,0.,.35),rot=q)))
            desc=describe_prim(stage,path);rec.update(desc)
            size=np.asarray(desc["dimensions_m"])
            if not np.isfinite(size).all() or min(size)<=1e-5 or max(size)>1.:raise RuntimeError("Invalid object bounds")
            if a.mode!="smoke" and not desc["mesh_paths"]:raise RuntimeError("Native USD contains no composed visible mesh")
            if len(desc["rigid_body_paths"])!=1:raise RuntimeError("Expected one rigid body per object")
            if not desc["collision_paths"]:raise RuntimeError("No composed collision geometry")
            # Keep the exact authored asset; adjust only root height for drop.
            # Position read after init is corrected using the world bbox.
            objects.append((obj,rec));positions.append(float(desc["bbox_min"][2]))
            rec["status"]="SPAWNED"
        except Exception as e:
            rec.update(status="SPAWN_FAILED",error=repr(e))
            # Failed native asset must not participate in physics. Delete only
            # this newly created stage prim, never a local source file.
            if stage.GetPrimAtPath(path):stage.RemovePrim(path)
            status("RAL_ISAAC_ASSET_FAILED",object_id=oid,error=repr(e))
        write(a.out/"asset_audit.json",list(results.values()))
    if not objects:raise RuntimeError("No valid spawned assets")
    sim.set_camera_view(eye=[2.2,1.8,1.8],target=[0.,0.,.1])
    sim.reset()
    first=[]
    for (obj,rec),bottom in zip(objects,positions):
        if not obj.is_initialized or obj.num_instances!=1:raise RuntimeError("Invalid PhysX view "+rec["object_id"])
        pose=obj.data.root_pose_w.clone()
        pose[:,2]+=.12-bottom
        obj.write_root_pose_to_sim(pose)
        obj.write_root_velocity_to_sim(torch.zeros_like(obj.data.root_vel_w))
        obj.reset();obj.write_data_to_sim()
        first.append(pose[0].detach().cpu().numpy())
    start=time.time()
    samples={rec["object_id"]:[] for _,rec in objects}
    for j in range(a.steps):
        if not app.is_running():raise RuntimeError("Isaac application closed")
        sim.step(render=not a.headless)
        for obj,rec in objects:
            obj.update(DT)
            if window and j>=a.steps-window:
                samples[rec["object_id"]].append((obj.data.root_pose_w[0].detach().cpu().numpy().copy(),obj.data.root_vel_w[0].detach().cpu().numpy().copy()))
        if j%80==79:status("RAL_ISAAC_PHYSICS_STEP",step=j+1,total=a.steps)
    for (obj,rec),initial in zip(objects,first):
        pose=obj.data.root_pose_w[0].detach().cpu().numpy()
        vel=obj.data.root_vel_w[0].detach().cpu().numpy()
        if not np.isfinite(pose).all() or not np.isfinite(vel).all():
            rec.update(status="PHYSICS_FAILED",error="Nonfinite state");continue
        dz=float(initial[2]-pose[2]);lin=float(np.linalg.norm(vel[:3]));ang=float(np.linalg.norm(vel[3:]))
        # Root origin is not necessarily at the object center; compute final
        # world-space mesh bounds from authored stage only for initial geometry.
        # Use displacement/workspace and velocity gates for dynamic check.
        xy=float(np.linalg.norm(pose[:2]-initial[:2]))
        ok=.025<dz<.8 and xy<.55 and lin<.03 and ang<.2
        seq=samples[rec["object_id"]]
        if window:
            pp=np.stack([x[0] for x in seq]);vv=np.stack([x[1] for x in seq])
            if not np.isfinite(pp).all() or not np.isfinite(vv).all():
                rec.update(status="PHYSICS_FAILED",error="Nonfinite state during final stability window")
                continue
            l=np.linalg.norm(vv[:,:3],axis=1);w=np.linalg.norm(vv[:,3:],axis=1)
            pos_drift=float(np.linalg.norm(pp[:,:3]-pp[0,:3],axis=1).max())
            quats=pp[:,3:7]/np.linalg.norm(pp[:,3:7],axis=1,keepdims=True)
            rot_drift=float(np.degrees(2*np.arccos(np.clip(np.abs(quats@quats[0]),0,1))).max())
            win_ok=bool((l<.03).all() and (w<.2).all() and pos_drift<.003 and rot_drift<3.)
            rec["stability_window"]=dict(seconds=window*DT,samples=len(seq),
                max_linear_speed=float(l.max()),max_angular_speed=float(w.max()),
                rms_angular_speed=float(np.sqrt(np.mean(w*w))),position_drift_m=pos_drift,
                rotation_drift_deg=rot_drift,passed=win_ok)
            ok=ok and win_ok
        rec["drop_quat_wxyz"]=list(q)
        rec.update(status="PHYSICS_PASS" if ok else "PHYSICS_NOT_SETTLED_OR_FALL",
                   initial_pose=initial.tolist(),final_pose=pose.tolist(),final_velocity=vel.tolist(),
                   drop_m=dz,xy_displacement_m=xy,linear_speed=lin,angular_speed=ang)
        status("RAL_ISAAC_ASSET",**rec)
    values=list(results.values())
    report=dict(mode=a.mode,drop_quat_wxyz=list(q),settle_window_s=a.settle_window,expected=len(rows),passed=sum(r["status"]=="PHYSICS_PASS" for r in values),
                failed=sum(r["status"]!="PHYSICS_PASS" for r in values),elapsed_s=time.time()-start,objects=values,
                note="Drop/settle GPU audit only; not graspability or training success. One distinct RigidObject view per audit scene.")
    write(a.out/"asset_audit.json",values);write(a.out/"summary.json",report)
    status("RAL_ISAAC_AUDIT_COMPLETE",expected=report["expected"],passed=report["passed"],failed=report["failed"])
    return 0 if report["failed"]==0 else 2

def robot_probe():
    if bool(a.robot_urdf)==bool(a.robot_usd):raise RuntimeError("Provide exactly one assembled SR5 URDF or USD")
    if a.home is None:raise RuntimeError("Supply verified six-joint home pose; do not guess robot home")
    sim=sim_new()
    prim_utils.create_prim("/World/envs/env_0","Xform")
    table("/World/envs/env_0/Table")
    if a.robot_urdf:
        source=a.robot_urdf.resolve()
        if not source.is_file():raise FileNotFoundError(source)
        spawn=sim_utils.UrdfFileCfg(asset_path=str(source),fix_base=True,merge_fixed_joints=False,
                    force_usd_conversion=False,collision_from_visuals=False,
                    usd_dir=str((a.out/"converted_sr5").resolve()),usd_file_name="sr5.usd",
                    joint_drive=sim_utils.UrdfFileCfg.JointDriveCfg(gains=sim_utils.UrdfFileCfg.JointDriveCfg.PDGainsCfg(stiffness=100.,damping=20.)))
    else:
        source=a.robot_usd.resolve()
        if not source.is_file():raise FileNotFoundError(source)
        spawn=sim_utils.UsdFileCfg(usd_path=str(source))
    # Conservative simulation-only drive values for an import/motion probe,
    # NOT calibrated SR5 tracking or actual robot commands.
    cfg=ArticulationCfg(prim_path="/World/envs/env_0/Robot",spawn=spawn,
         init_state=ArticulationCfg.InitialStateCfg(joint_pos=dict(zip(a.arm_joints,a.home))),
         actuators={"arm":ImplicitActuatorCfg(joint_names_expr=a.arm_joints,stiffness=100.,damping=20.,effort_limit_sim=40.),
                    "jaw":ImplicitActuatorCfg(joint_names_expr=a.jaw_joints,stiffness=300.,damping=20.,effort_limit_sim=8.)})
    robot=Articulation(cfg);sim.reset()
    names=list(robot.joint_names);bodies=list(robot.body_names)
    missing=[n for n in a.arm_joints+a.jaw_joints if n not in names]
    write(a.out/"robot_inventory.json",dict(source=str(source),source_sha256=sha(source),joint_names=names,body_names=bodies,missing=missing))
    if missing:raise RuntimeError("Assembled SR5 arm/jaw joint names do not match: "+str(missing))
    arm=[names.index(n) for n in a.arm_joints]
    q=robot.data.default_joint_pos.clone();v=torch.zeros_like(q)
    lim=robot.data.soft_joint_pos_limits
    if bool(((q<lim[...,0])|(q>lim[...,1])).any()):raise RuntimeError("Home is outside imported joint limits")
    robot.write_joint_state_to_sim(q,v);robot.reset()
    target=q.clone()
    if a.robot_probe_motion:
        target[:,arm[0]]=torch.clamp(q[:,arm[0]]+.05,lim[:,arm[0],0],lim[:,arm[0],1])
    for _ in range(a.steps):
        robot.set_joint_position_target(target);robot.write_data_to_sim();sim.step(render=not a.headless);robot.update(DT)
    final=robot.data.joint_pos.detach().cpu().numpy()
    err=float((robot.data.joint_pos[:,arm]-target[:,arm]).abs().max())
    report=dict(status="ROBOT_PROBE_PASS" if np.isfinite(final).all() and err<.08 else "ROBOT_PROBE_FAILED",
                initial=q.detach().cpu().numpy().tolist(),target=target.detach().cpu().numpy().tolist(),
                final=final.tolist(),max_arm_error_rad=err,source=str(source),
                note="Import/hold or small single-joint simulation probe only; jaw/TCP/camera/grasp control not calibrated.")
    write(a.out/"summary.json",report);status("RAL_ISAAC_ROBOT",**report)
    return 0 if report["status"]=="ROBOT_PROBE_PASS" else 2

try:
    write(a.out/"startup.json",dict(status="APP_READY",mode=a.mode,device=a.device))
    rc=robot_probe() if a.mode=="robot" else audit_assets()
except Exception as e:
    write(a.out/"fatal.json",dict(status="ERROR",error=repr(e)))
    raise
finally:app.close()
raise SystemExit(rc)
