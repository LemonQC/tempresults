#!/usr/bin/env python3
"""Simulation-only SR5 batch integration gate. No training labels."""
import argparse, json, math, os, sys
from pathlib import Path
from ral_isaac_manifest import read, write, sha
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--contract",type=Path,default=Path("assets/sr5_contract.json"))
p.add_argument("--manifest",type=Path,default=(Path(__file__).resolve().parent.parent/"assets"/"gomp_manifest.json"))
p.add_argument("--object-id",default="gomp_seen_000")
p.add_argument("--robot-urdf",type=Path)
p.add_argument("--robot-usd",type=Path)
p.add_argument("--num-envs",type=int,default=16)
p.add_argument("--out",type=Path,required=True)
p.add_argument("--exit-on-complete",action="store_true")
AppLauncher.add_app_launcher_args(p)
a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
def emit(k,**v):
    print(k,json.dumps(v,allow_nan=False),flush=True)
def source_robot():
    if a.robot_urdf and a.robot_usd:
        raise ValueError("Choose one robot source")
    if a.robot_urdf or a.robot_usd:
        return (a.robot_urdf or a.robot_usd).resolve()
    roots=[Path("assets"),Path("../RAL_MuJoCo/assets")]
    candidates=[]
    for root in roots:
        if root.exists():
            for f in root.rglob("*.urdf"):
                if "assembled" in f.name.lower() or "sr5" in f.name.lower():
                    s=f.read_text(errors="replace")
                    if all(n in s for n in ("ral_left_jaw","ral_right_jaw","ral_tcp")):
                        candidates.append(f.resolve())
    candidates=sorted(set(candidates))
    if len(candidates)!=1:
        raise RuntimeError("Specify --robot-urdf or --robot-usd; assembled candidates: "+str(candidates))
    return candidates[0]
try:
    source=source_robot()
    c=read(a.contract)
    if not source.is_file(): raise FileNotFoundError(source)
    if not 1<=a.num_envs<=128: raise ValueError("Use 1..128 environments")
    if c["protocol"]!="ral_sr5_calibrated_contract_v1": raise ValueError("Wrong contract")
    row=next(x for x in read(a.manifest)["objects"] if x["object_id"]==a.object_id)
    if row["split"]!="train": raise ValueError("Use seen assets for development")
    if sha(Path(row["usd_path"]))!=row["source_sha256"]: raise RuntimeError("Asset hash mismatch")
    write(a.out/"startup.json",dict(status="LAUNCHING",source=str(source),object_id=a.object_id))
except Exception as e:
    write(a.out/"fatal.json",dict(error=repr(e)));raise
def prepare_urdf(src):
    """Copy local meshes under USD-safe names; preserve URDF geometry and transforms."""
    import re, shutil, hashlib
    import xml.etree.ElementTree as ET
    from urllib.parse import unquote, urlparse
    root=ET.parse(src)
    folder=(a.out/"sanitized_robot").resolve()
    meshes=folder/"meshes"; meshes.mkdir(parents=True,exist_ok=True)
    records=[]
    for mesh in root.iter("mesh"):
        raw=mesh.get("filename")
        if not raw: raise RuntimeError("URDF mesh has no filename")
        if raw.startswith("package://"):
            package,_,rel=raw[len("package://"):].partition("/")
            candidates=[parent/package/rel for parent in src.parents]+[parent/rel for parent in src.parents if parent.name==package]
            existing=sorted(set(x.resolve() for x in candidates if x.is_file()))
            if len(existing)!=1: raise RuntimeError("Cannot uniquely resolve package mesh: "+raw)
            f=existing[0]
        else:
            f=Path(unquote(urlparse(raw).path) if raw.startswith("file://") else raw)
            if not f.is_absolute(): f=src.parent/f
            f=f.resolve()
        if not f.is_file(): raise FileNotFoundError(f)
        stem=re.sub(r"[^A-Za-z0-9_]","_",f.stem)
        token=hashlib.sha256(str(f).encode()).hexdigest()[:12]
        dest=meshes/("mesh_"+token+"_"+stem+f.suffix.lower())
        if f.suffix.lower()!=".stl":
            raise RuntimeError("Non-STL mesh requires dependency-aware staging: "+str(f))
        shutil.copy2(f,dest)
        mesh.set("filename",str(dest))
        records.append(dict(original=raw,resolved=str(f),staged=str(dest),sha256=sha(dest)))
    dest=folder/"sr5_sanitized.urdf"
    root.write(dest,encoding="utf-8",xml_declaration=True)
    write(a.out/"urdf_sanitization.json",dict(source=str(src),staged=str(dest),meshes=records))
    return dest
try:
    if source.suffix.lower()==".urdf":
        source=prepare_urdf(source)
except Exception as e:
    import traceback
    write(a.out/"fatal.json",dict(error=repr(e),traceback=traceback.format_exc()));raise
launcher=AppLauncher(a); app=launcher.app
import torch
import numpy as np
from pxr import UsdGeom, Usd, UsdPhysics, PhysxSchema
import isaacsim.core.utils.prims as prim_utils
import isaacsim.core.utils.stage as stage_utils
import isaaclab.sim as su
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils.math import quat_from_matrix
from ral_isaac_sr5_control import SR5BatchController, orientation_error, quat_apply, quat_inv
from ral_isaac_primitives import assemble
DT=1/80
def main():
    if not a.device.startswith("cuda") or not torch.cuda.is_available(): raise RuntimeError("GPU required")
    sim=SimulationContext(su.SimulationCfg(dt=DT,device=a.device,use_fabric=True))
    light=su.DomeLightCfg(intensity=1800.);light.func("/World/Light",light)
    stage=stage_utils.get_current_stage()
    n=a.num_envs; w=math.ceil(math.sqrt(n))
    origins=torch.tensor([[(i%w)*2.5,(i//w)*2.5,0.] for i in range(n)],device=a.device)
    table=su.CuboidCfg(size=tuple(2*x for x in c["table"]["half_size"]),collision_props=su.CollisionPropertiesCfg())
    for i,o in enumerate(origins.cpu().tolist()):
        env=f"/World/envs/env_{i:06d}"
        prim_utils.create_prim(env,"Xform",translation=o)
        table.func(env+"/Table",table,translation=tuple(c["table"]["position"]))
    if source.suffix.lower()==".urdf":
        spawn=su.UrdfFileCfg(asset_path=str(source),fix_base=True,merge_fixed_joints=False,
            force_usd_conversion=True,collision_from_visuals=False,
            usd_dir=str((a.out/"converted_sr5").resolve()),usd_file_name="sr5.usd",
            joint_drive=su.UrdfFileCfg.JointDriveCfg(gains=su.UrdfFileCfg.JointDriveCfg.PDGainsCfg(stiffness=100.,damping=20.)))
    else: spawn=su.UsdFileCfg(usd_path=str(source))
    arm=[f"joint{i}" for i in range(1,7)]
    jaws=["ral_left_jaw","ral_right_jaw"]
    joints={j["name"]:j for j in c["joints"]}
    # Convert once: repeated forced conversion invalidates existing references.
    if source.suffix.lower()==".urdf":
        from isaaclab.sim.converters import UrdfConverter
        converted=UrdfConverter(spawn)
        spawn=su.UsdFileCfg(usd_path=converted.usd_path)
    import traceback
    diagnostics=[]
    for i in range(n):
        path=f"/World/envs/env_{i:06d}/Robot"
        spawn.func(path,spawn,translation=tuple(c["base_position"]),orientation=tuple(c["base_quaternion_wxyz"]))
        prim=stage.GetPrimAtPath(path)
        nodes=list(Usd.PrimRange(prim,Usd.TraverseInstanceProxies())) if prim.IsValid() else []
        roots=[str(x.GetPath()) for x in nodes if x.HasAPI(UsdPhysics.ArticulationRootAPI)]
        bodies=[str(x.GetPath()) for x in nodes if x.HasAPI(UsdPhysics.RigidBodyAPI)]
        js=[dict(path=str(x.GetPath()),type=str(x.GetTypeName()),body0=[str(y) for y in UsdPhysics.Joint(x).GetBody0Rel().GetTargets()],body1=[str(y) for y in UsdPhysics.Joint(x).GetBody1Rel().GetTargets()]) for x in nodes if x.IsA(UsdPhysics.Joint)]
        diagnostics.append(dict(path=path,valid=prim.IsValid(),roots=roots,bodies=bodies,joints=js,children=[str(x.GetPath()) for x in prim.GetChildren()] if prim.IsValid() else []))
        write(a.out/"robot_usd_diagnostics.json",dict(source=str(source),worlds=diagnostics))
        if len(roots)!=1 or len(bodies)<8 or len(js)<8:
            raise RuntimeError("Invalid composed robot USD; inspect robot_usd_diagnostics.json. No artificial articulation root added.")
    suffixes={d["roots"][0].split("/Robot",1)[1] for d in diagnostics}
    if len(suffixes)!=1: raise RuntimeError("Inconsistent articulation root suffixes")
    robot=Articulation(ArticulationCfg(prim_path="/World/envs/env_.*/Robot"+suffixes.pop(),spawn=None,
        init_state=ArticulationCfg.InitialStateCfg(pos=tuple(c["base_position"]),rot=tuple(c["base_quaternion_wxyz"]),joint_pos={k:joints[k]["home"] for k in arm+jaws}),
        actuators={"arm":ImplicitActuatorCfg(joint_names_expr=arm,stiffness=1600.,damping=100.,effort_limit_sim={k:max(abs(x) for x in joints[k]["force_range"]) for k in arm}),
                   "jaw":ImplicitActuatorCfg(joint_names_expr=jaws,stiffness=300.,damping=20.,effort_limit_sim=8.)}))
    obj=RigidObject(RigidObjectCfg(prim_path="/World/envs/env_.*/Object",
        spawn=su.UsdFileCfg(usd_path=row["usd_path"],scale=tuple(row["scale"]),
            rigid_props=su.RigidBodyPropertiesCfg(rigid_body_enabled=True,kinematic_enabled=False,angular_damping=.05,solver_position_iteration_count=16),
            mass_props=su.MassPropertiesCfg(density=1000.),collision_props=su.CollisionPropertiesCfg(collision_enabled=True)),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(.56,0.,.35))))
    prim=stage.GetPrimAtPath("/World/envs/env_000000/Object")
    bb=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render],useExtentsHint=False).ComputeWorldBound(prim).ComputeAlignedRange()
    lo=np.asarray(bb.GetMin(),float);hi=np.asarray(bb.GetMax(),float)
    if not np.isfinite([lo,hi]).all() or np.min(hi-lo)<=0: raise RuntimeError("Bad bounds")
    sim.set_camera_view(eye=[1.5,1.5,1.1],target=[.5,0.,.15])
    sim.reset()
    write(a.out/"inventory.json",dict(joints=list(robot.joint_names),bodies=list(robot.body_names),source=str(source),bbox=[lo.tolist(),hi.tolist()]))
    if robot.num_instances!=n or obj.num_instances!=n or not robot.is_fixed_base: raise RuntimeError("Wrong tensor view or base")
    raw=robot.root_physx_view.get_jacobians()
    scenes=[PhysxSchema.PhysxSceneAPI(x) for x in stage.Traverse() if x.IsA(UsdPhysics.Scene)]
    gpu=raw.is_cuda and obj.data.root_pose_w.is_cuda and bool(scenes) and all(x.GetEnableGPUDynamicsAttr().Get() is True and str(x.GetBroadphaseTypeAttr().Get()).upper()=="GPU" for x in scenes)
    if not gpu: raise RuntimeError("GPU evidence failed")
    ctl=SR5BatchController(robot,c)
    # Match robot and object view ordering independently by world position.
    def mapping(pos):
        d=torch.cdist(pos[:,:2],origins[:,:2])
        idx=d.argmin(1)
        if idx.unique().numel()!=n or float(d.min(1).values.max())>.9: raise RuntimeError("View mapping failed")
        return idx
    ri=mapping(robot.data.root_pos_w); oi=mapping(obj.data.root_pos_w)
    order=oi.argsort()[ri]
    o=origins[ri]
    qhome=robot.data.default_joint_pos.clone()
    lim=robot.data.soft_joint_pos_limits
    if bool(((qhome<lim[...,0])|(qhome>lim[...,1])).any()): raise RuntimeError("Home outside joint limits")
    ctl.reset()
    def step():
        robot.write_data_to_sim();sim.step(render=not a.headless);robot.update(DT);obj.update(DT)
    # Numerical Jacobian check at home, before object reset or interaction.
    # Perturb joint state only during calibration; never during physical actions.
    def measure_at(qstate):
        robot.write_joint_state_to_sim(qstate,torch.zeros_like(qstate))
        robot.set_joint_position_target(qstate)
        robot.write_data_to_sim()
        sim.forward()
        robot.update(DT)
        pp,qq,off=ctl.tcp_pose()
        return pp.clone(),qq.clone(),ctl.jacobian(off).clone()
    p0,r0,j0=measure_at(qhome)
    cols=[]
    eps=.002
    for jid in ctl.arm_ids:
        plus=qhome.clone();minus=qhome.clone()
        plus[:,jid]+=eps;minus[:,jid]-=eps
        pp,qp,_=measure_at(plus);pm,qm,_=measure_at(minus)
        cols.append(torch.cat(((pp-pm)/(2*eps),orientation_error(qp,qm)/(2*eps)),dim=-1))
    jfd=torch.stack(cols,dim=-1)
    denom=jfd.norm(dim=(1,2)).clamp_min(1e-6)
    rel=(j0-jfd).norm(dim=(1,2))/denom
    write(a.out/"jacobian_check.json",dict(relative_error=rel.cpu().tolist(),analytic=j0[0].cpu().tolist(),numerical=jfd[0].cpu().tolist(),epsilon_rad=eps))
    if not bool(torch.isfinite(rel).all() and (rel<.15).all()):
        raise RuntimeError("Jacobian finite difference check failed; inspect jacobian_check.json")
    ctl.reset()
    # Reset asset once, before interaction; no pose writes during execution.
    pose=obj.data.root_pose_w.clone();pose[:,2]+=.08-lo[2]
    obj.write_root_pose_to_sim(pose);obj.write_root_velocity_to_sim(torch.zeros_like(obj.data.root_vel_w));obj.reset();obj.write_data_to_sim()
    # Observe initial and settled joint/TCP states; do not relax calibration gates.
    history=[]
    for k in range(320):
        step()
        if k in (0,1,9,39,79,159,239,319):
            hp,hq,_=ctl.tcp_pose()
            history.append(dict(step=k+1,tcp_local=(hp-o).cpu().tolist(),tcp_quat=hq.cpu().tolist(),
                joints=robot.data.joint_pos.cpu().tolist(),joint_target=qhome.cpu().tolist(),
                joint_velocity=robot.data.joint_vel.cpu().tolist()))
    write(a.out/"hold_diagnostics.json",dict(samples=history,arm_stiffness=1600.,arm_damping=100.))
    tcp,q,_=ctl.tcp_pose()
    ref=o+torch.tensor(c["tcp"]["home_world_position"],device=a.device)
    rq=quat_from_matrix(torch.tensor(c["tcp"]["home_world_rotation"],dtype=torch.float32,device=a.device).expand(n,-1,-1))
    pe=(tcp-ref).norm(dim=-1);re=orientation_error(rq,q).norm(dim=-1)
    je=(robot.data.joint_pos[:,ctl.arm_ids]-qhome[:,ctl.arm_ids]).abs().amax(1)
    pre=obj.data.root_pose_w[order].clone();vel=obj.data.root_vel_w[order].clone()
    valid=torch.isfinite(pre).all(1)&(pe<.025)&(re<.15)&(je<.06)&(vel[:,:3].norm(dim=-1)<.03)&(vel[:,3:].norm(dim=-1)<.2)
    write(a.out/"calibration.json",dict(gpu=bool(gpu),tcp=tcp.cpu().tolist(),expected=ref.cpu().tolist(),position_error=pe.cpu().tolist(),rotation_error=re.cpu().tolist(),joint_error=je.cpu().tolist(),valid=valid.cpu().tolist(),object_before=pre.cpu().tolist(),object_velocity=vel.cpu().tolist(),joint_pos=robot.data.joint_pos.cpu().tolist(),joint_target=qhome.cpu().tolist()))
    if not bool(valid.all()): raise RuntimeError("Calibration/settle gate failed; see calibration.json")
    # Closed-jaw lateral push candidate, conservative envelope of asset.
    # Convert initial world AABB to local corners; transform by settled pose.
    local=torch.tensor([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])],dtype=torch.float32,device=a.device)
    initial=obj.data.default_root_state[order]
    # Initial asset orientation is identity; root offset may differ from mesh.
    local=local[None]-torch.tensor([.56,0.,.35],device=a.device)
    corners=quat_apply(pre[:,None,3:7].expand(-1,8,-1),local.expand(n,-1,-1))+pre[:,None,:3]
    mn=corners.amin(1);mx=corners.amax(1)
    if bool(((mn[:,2]<-.04)|(mx[:,2]>.35)).any()): raise RuntimeError("Object envelope outside diagnostic range")
    start=tcp.clone(); target_q=rq
    close=torch.zeros((n,2),device=a.device)
    ctl.command_jaws(close)
    for _ in range(80): step()
    start,q,_=ctl.tcp_pose()
    # Push along +Y, starting outside conservative object envelope.
    near=(mn+mx)*.5;near[:,1]=mn[:,1]-.07
    near[:,2]=torch.maximum(near[:,2],torch.full_like(near[:,2],.075))
    high=near.clone();high[:,2]=torch.maximum(mx[:,2]+.10,torch.full_like(mx[:,2],.25))
    end=near.clone();end[:,1]=mx[:,1]+.03
    retreat=end.clone();retreat[:,2]=high[:,2]
    tr=assemble([(start,q),(high,target_q),(near,target_q),(end,target_q),(retreat,target_q)],[100,100,180,100])
    peak=torch.zeros(n,device=a.device);failed=torch.zeros(n,dtype=torch.bool,device=a.device)
    max_shift=torch.zeros(n,device=a.device)
    # Per-world waypoint progression gated by measured tracking. Bounded target
    # integration compensates persistent PD lag without teleporting the robot.
    idx=torch.zeros(n,dtype=torch.long,device=a.device)
    age=torch.zeros_like(idx)
    first_fail=torch.full_like(idx,-1)
    targets=robot.data.joint_pos[:,ctl.arm_ids].clone()
    rows_idx=torch.arange(n,device=a.device)
    trace=[]
    for k in range(tr.shape[1]*12):
        pnow,qnow,off=ctl.tcp_pose()
        goal=tr[rows_idx,idx]
        ep=goal[:,:3]-pnow;er=orientation_error(goal[:,3:],qnow)
        pe=ep.norm(dim=-1);ae=er.norm(dim=-1)
        j=ctl.jacobian(off);jt=j.transpose(1,2)
        err=torch.cat((ep*.20,er*.15),dim=-1)
        dq=(jt@torch.linalg.solve(j@jt+.05**2*ctl.eye,err.unsqueeze(-1))).squeeze(-1)
        cur=robot.data.joint_pos[:,ctl.arm_ids]
        limits=robot.data.soft_joint_pos_limits[:,ctl.arm_ids]
        ok=torch.isfinite(dq).all(1)&torch.isfinite(pe)&torch.isfinite(ae)
        newfail=(~ok)|(age>400)|(pe>.10)
        first_fail=torch.where(newfail&~failed,torch.full_like(idx,k),first_fail)
        failed|=newfail
        proposal=targets+torch.nan_to_num(dq,nan=0.,posinf=0.,neginf=0.).clamp(-.008,.008)
        proposal=torch.maximum(torch.minimum(proposal,cur+.08),cur-.08)
        proposal=torch.maximum(torch.minimum(proposal,limits[...,1]),limits[...,0])
        targets=torch.where((~failed)[:,None],proposal,cur)
        robot.set_joint_position_target(targets,joint_ids=ctl.arm_ids)
        peak=torch.maximum(peak,pe)
        advance=(pe<.006)&(ae<.05)&~failed&(idx<tr.shape[1]-1)
        idx+=advance.long()
        age=torch.where(advance,torch.zeros_like(age),age+1)
        step()
        current=obj.data.root_pose_w[order]
        max_shift=torch.maximum(max_shift,(current[:,:2]-pre[:,:2]).norm(dim=-1))
        if k%40==0 or bool((failed|(idx==tr.shape[1]-1)).all()):
            trace.append(dict(step=k,waypoint=idx.cpu().tolist(),position_error=pe.cpu().tolist(),
                rotation_error=ae.cpu().tolist(),tcp_local=(pnow-o).cpu().tolist(),goal_local=(goal[:,:3]-o).cpu().tolist(),
                joint_pos=cur.cpu().tolist(),joint_target=targets.cpu().tolist(),failed=failed.cpu().tolist()))
            write(a.out/"tracking_trace.json",dict(samples=trace,first_failure_step=first_fail.cpu().tolist()))
        done=(idx==tr.shape[1]-1)&(pe<.006)&(ae<.05)
        if bool((failed|done).all()): break
    failed|=~done
    write(a.out/"tracking_completion.json",dict(waypoint=idx.cpu().tolist(),total_waypoints=tr.shape[1],failed=failed.cpu().tolist(),first_failure_step=first_fail.cpu().tolist()))
    for _ in range(120): step()
    post=obj.data.root_pose_w[order].clone();v=obj.data.root_vel_w[order]
    shift=(post[:,:2]-pre[:,:2]).norm(dim=-1)
    angle=2*torch.acos((post[:,3:7]*pre[:,3:7]).sum(-1).abs().clamp(0,1))
    finite=torch.isfinite(post).all(1)&torch.isfinite(v).all(1)
    moved=finite&~failed&(shift>.015)&(v[:,:3].norm(dim=-1)<.03)&(v[:,3:].norm(dim=-1)<.2)&((post[:,:2]-o[:,:2]).norm(dim=-1)<1.)
    records=[dict(env=int(ri[i]),object_id=a.object_id,before=pre[i].cpu().tolist(),after=post[i].cpu().tolist(),shift_m=float(shift[i]),rotation_rad=float(angle[i]),peak_tracking_error_m=float(peak[i]),peak_shift_m=float(max_shift[i]),tracking_failed=bool(failed[i]),motion_gate=bool(moved[i])) for i in range(n)]
    report=dict(status="PUSH_MOTION_OBSERVED" if bool(moved.any()) else "PUSH_REVIEW",worlds=n,gpu=bool(gpu),motion_gate_count=int(moved.sum()),records=records,formal_ready=False,note="Development diagnostic only; object motion is not verified tool contact or grasp success; no cameras or training.")
    write(a.out/"summary.json",report);emit("RAL_SR5_COMPLETE",status=report["status"],worlds=n,motion_gate_count=report["motion_gate_count"])
    return 0 if bool(moved.any()) else 2
try:
    rc=main()
except Exception as e:
    import traceback
    write(a.out/"fatal.json",dict(error=repr(e),traceback=traceback.format_exc()));emit("RAL_SR5_FATAL",error=repr(e));rc=2
if a.exit_on_complete and a.headless:
    sys.stdout.flush();sys.stderr.flush();os._exit(rc)
app.close()
raise SystemExit(rc)
