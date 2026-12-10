#!/usr/bin/env python3
"""Heterogeneous native USD GPU tensor-view benchmark, for existing leisaac.
Requires passed native asset audit. No training or invented grasp labels.
Every selected object gets at least one world; all resets are batched.
"""
import argparse,json,time,math,os,sys
from pathlib import Path
from ral_isaac_manifest import read,write,sha
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--manifest",type=Path,required=True)
p.add_argument("--audit",type=Path,required=True,help="Full audit results.json")
p.add_argument("--out",type=Path,required=True)
p.add_argument("--split",choices=("train","unseen","all"),default="all")
p.add_argument("--num-envs",type=int,default=128)
p.add_argument("--rounds",type=int,default=3)
p.add_argument("--steps",type=int,default=320)
p.add_argument("--seed",type=int,default=421031)
p.add_argument("--spacing",type=float,default=2.)
p.add_argument("--exit-on-complete",action="store_true",help="Headless diagnostic only: exit after atomic final report to avoid known Kit shutdown hang")
p.add_argument("--diagnostic-include-unsettled",action="store_true",help="Include all physically loaded but unsettled objects in benchmark only; never certify formal readiness")
AppLauncher.add_app_launcher_args(p)
a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
write(a.out/"startup.json",dict(status="LAUNCHING",device=a.device))
launcher=AppLauncher(a);app=launcher.app
import torch
import numpy as np
from pxr import Usd,UsdGeom,UsdPhysics,PhysxSchema
import isaacsim.core.utils.prims as prim_utils
import isaacsim.core.utils.stage as stage_utils
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObject,RigidObjectCfg
from isaaclab.sim import SimulationContext

DT=1/80
def emit(k,**v):print(k,json.dumps(v,allow_nan=False),flush=True)
def qrot(q,v):
    w=q[...,0:1];u=q[...,1:]
    return v+2*torch.cross(u,torch.cross(u,v,dim=-1)+w*v,dim=-1)
def main():
    if not str(a.device).startswith("cuda") or not torch.cuda.is_available():raise RuntimeError("GPU required")
    if min(a.num_envs,a.rounds,a.steps)<1 or a.spacing<1.6:raise RuntimeError("Invalid benchmark budget")
    m=read(a.manifest)
    if m["protocol"]!="ral_isaac_native_assets_v1":raise RuntimeError("Invalid manifest")
    audit=read(a.audit)
    if read(a.audit.parent/"audit_config.json")["manifest_sha256"]!=sha(a.manifest):raise RuntimeError("Audit manifest differs")
    rows=[x for x in m["objects"] if a.split=="all" or x["split"]==a.split]
    missing=[x["object_id"] for x in rows if audit.get(x["object_id"],{}).get("status")!="PHYSICS_PASS"]
    diagnostic=[i for i in missing if audit.get(i,{}).get("status")=="PHYSICS_NOT_SETTLED_OR_FALL"]
    if missing and (not a.diagnostic_include_unsettled or set(missing)!=set(diagnostic)):
        raise RuntimeError("Native audit not passed: "+str(missing))
    if diagnostic:emit("RAL_ISAAC_VECTOR_DIAGNOSTIC_ONLY",unsettled_ids=diagnostic)
    if not rows or a.num_envs<len(rows):raise RuntimeError("Every selected object needs at least one environment")
    for row in rows:
        f=Path(row["usd_path"])
        if not f.is_file() or sha(f)!=row["source_sha256"]:raise RuntimeError("Source missing/changed: "+row["object_id"])
    sim=SimulationContext(sim_utils.SimulationCfg(dt=DT,device=a.device,use_fabric=True))
    light=sim_utils.DomeLightCfg(intensity=1800.);light.func("/World/Light",light)
    stage=stage_utils.get_current_stage()
    origins=[];assigned=[];bounds=[];expected_paths=[]
    w=int(math.ceil(math.sqrt(a.num_envs)))
    table_cfg=sim_utils.CuboidCfg(size=(1.5,1.5,.08),collision_props=sim_utils.CollisionPropertiesCfg())
    for i in range(a.num_envs):
        row=rows[i%len(rows)];oid=row["object_id"]
        env=f"/World/envs/env_{i:06d}";path=env+"/Object"
        o=[(i%w)*a.spacing,(i//w)*a.spacing,0.]
        prim_utils.create_prim(env,"Xform",translation=o)
        table_cfg.func(env+"/Table",table_cfg,translation=(0.,0.,-.04))
        spawn=sim_utils.UsdFileCfg(usd_path=row["usd_path"],scale=tuple(row["scale"]),
          rigid_props=sim_utils.RigidBodyPropertiesCfg(rigid_body_enabled=True,kinematic_enabled=False,
                disable_gravity=False,angular_damping=.05,max_depenetration_velocity=3.,
                solver_position_iteration_count=16,solver_velocity_iteration_count=1),
          mass_props=sim_utils.MassPropertiesCfg(density=1000.),
          collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=True))
        spawn.func(path,spawn,translation=(0.,0.,.35))
        prim=stage.GetPrimAtPath(path)
        nodes=list(Usd.PrimRange(prim,Usd.TraverseInstanceProxies()))
        bodies=[q for q in nodes if q.HasAPI(UsdPhysics.RigidBodyAPI)]
        colliders=[q for q in nodes if q.HasAPI(UsdPhysics.CollisionAPI)]
        meshes=[q for q in nodes if q.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(q).ComputeVisibility()!=UsdGeom.Tokens.invisible
                and UsdGeom.Imageable(q).ComputePurpose() in (UsdGeom.Tokens.default_,UsdGeom.Tokens.render)]
        if len(bodies)!=1 or not colliders or not meshes:raise RuntimeError(f"Invalid composed USD {oid}: rigid={len(bodies)} collision={len(colliders)} mesh={len(meshes)}")
        expected_paths.append(str(bodies[0].GetPath()))
        cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render],useExtentsHint=False)
        bb=cache.ComputeWorldBound(prim).ComputeAlignedRange()
        lo=np.asarray(bb.GetMin(),float);hi=np.asarray(bb.GetMax(),float);size=hi-lo
        if not np.isfinite(size).all() or min(size)<=1e-5 or max(size)>1.:raise RuntimeError("Bad bounds "+oid)
        bounds.append([lo.tolist(),hi.tolist()]);origins.append(o);assigned.append(oid)
        if i%32==31:emit("RAL_ISAAC_VECTOR_SPAWN",n=i+1,total=a.num_envs)
    suffixes={p.split("/Object",1)[1] for p in expected_paths}
    if len(suffixes)!=1:raise RuntimeError("Mixed rigid-root suffixes; need separate tensor views: "+str(suffixes))
    obj=RigidObject(RigidObjectCfg(prim_path="/World/envs/env_.*/Object",spawn=None,
                     init_state=RigidObjectCfg.InitialStateCfg(pos=(0.,0.,.35))))
    sim.reset()
    if not obj.is_initialized or obj.num_instances!=a.num_envs:raise RuntimeError("Shared tensor view count mismatch")
    device=obj.device
    root=obj.data.root_pose_w.clone()
    raw=obj.root_physx_view.get_transforms()
    raw_vel=obj.root_physx_view.get_velocities()
    scenes=[]
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            api=PhysxSchema.PhysxSceneAPI(prim)
            scenes.append(dict(path=str(prim.GetPath()),gpu_dynamics=api.GetEnableGPUDynamicsAttr().Get(),
                               broadphase=str(api.GetBroadphaseTypeAttr().Get())))
    proof=dict(sim_device=str(sim.device),object_device=str(device),root_pose_device=str(root.device),
               physx_transform_device=str(raw.device),physx_velocity_device=str(raw_vel.device),
               raw_transform_shape=list(raw.shape),physics_scenes=scenes,
               gpu=torch.cuda.get_device_name(root.device) if root.is_cuda else None,
               cuda_memory_allocated_mib=round(torch.cuda.memory_allocated(root.device)/2**20,2) if root.is_cuda else None)
    write(a.out/"gpu_evidence.json",proof);emit("RAL_ISAAC_GPU_EVIDENCE",**proof)
    if not (root.is_cuda and raw.is_cuda and raw_vel.is_cuda and scenes and
            all(x["gpu_dynamics"] is True and x["broadphase"].upper()=="GPU" for x in scenes)):
        raise RuntimeError("GPU PhysX configuration or CUDA tensor evidence failed; inspect gpu_evidence.json")
    del raw,raw_vel
    expected=torch.tensor(origins,dtype=torch.float32,device=device)
    delta=torch.cdist(root[:,:2],expected[:,:2])
    near=delta.argmin(1);idx=near.detach().cpu().numpy()
    if len(set(idx.tolist()))!=a.num_envs or float(delta.min(1).values.max())>.6:raise RuntimeError("Cannot verify view-to-environment identity")
    b=np.asarray(bounds)[idx]
    corners=np.stack([np.stack([b[:,i,0],b[:,j,1],b[:,k,2]],1) for i in (0,1) for j in (0,1) for k in (0,1)],1)
    # World AABB corners are a conservative support envelope, not grasp geometry.
    corners=torch.tensor(corners,dtype=torch.float32,device=device)-root[:,None,:3]
    inv=root[:,3:7].clone();inv[:,1:]*=-1
    corners=qrot(inv[:,None,:].expand(-1,8,-1),corners)
    origin=expected[near]
    identities=[assigned[i] for i in idx]
    write(a.out/"world_mapping.json",dict(objects=identities,env_indices=idx.tolist(),manifest_sha256=sha(a.manifest)))
    rng=torch.Generator(device=device);rng.manual_seed(a.seed)
    runs=[];stats={x["object_id"]:dict(attempts=0,settled=0) for x in rows}
    for r in range(a.rounds):
        q=torch.randn((a.num_envs,4),generator=rng,device=device)
        q=q/q.norm(dim=-1,keepdim=True)
        if r==0:q=root[:,3:7].clone()
        v=qrot(q[:,None,:].expand(-1,8,-1),corners)
        pos=origin.clone()
        pos[:,:2]+=(torch.rand((a.num_envs,2),generator=rng,device=device)-.5)*.1
        pos[:,2]=.12-v[:,:,2].min(1).values
        pose=torch.cat((pos,q),dim=-1)
        obj.write_root_pose_to_sim(pose)
        obj.write_root_velocity_to_sim(torch.zeros((a.num_envs,6),device=device))
        obj.reset();obj.write_data_to_sim()
        torch.cuda.synchronize(root.device);t=time.perf_counter()
        for j in range(a.steps):
            sim.step(render=not a.headless);obj.update(DT)
        end=obj.data.root_pose_w.clone();vel=obj.data.root_vel_w.clone()
        torch.cuda.synchronize(root.device);elapsed=time.perf_counter()-t
        finite=torch.isfinite(end).all(1)&torch.isfinite(vel).all(1)
        xy=(end[:,:2]-origin[:,:2]).norm(dim=-1)
        drop=pose[:,2]-end[:,2]
        settled=finite&(xy<.55)&(drop>.015)&(drop<.9)&(vel[:,:3].norm(dim=-1)<.03)&(vel[:,3:].norm(dim=-1)<.2)
        for i,s in zip(identities,settled.cpu().tolist()):
            stats[i]["attempts"]+=1;stats[i]["settled"]+=int(s)
        row=dict(round=r+1,worlds=a.num_envs,settled=int(settled.sum()),nonfinite=int((~finite).sum()),
                 seconds=elapsed,physics_world_steps_per_second=a.steps*a.num_envs/max(elapsed,1e-9))
        runs.append(row);emit("RAL_ISAAC_VECTOR_ROUND",**row)
        write(a.out/"summary.json",dict(status="RUNNING",runs=runs,objects=stats))
    report=dict(status=("VECTOR_DIAGNOSTIC_ONLY" if diagnostic else "VECTOR_PASS") if all(x["settled"]>0 for x in stats.values()) and not any(r["nonfinite"] for r in runs) else "VECTOR_REVIEW",
                unresolved_native_audit_ids=diagnostic,formal_ready=False,gpu_evidence=proof,
                distinct_objects=len(stats),worlds=a.num_envs,runs=runs,objects=stats,
                note="Random-orientation physics reset benchmark; conservative AABB support envelope; no grasp success, no PPO.")
    write(a.out/"summary.json",report);emit("RAL_ISAAC_VECTOR_COMPLETE",status=report["status"],distinct_objects=len(stats),worlds=a.num_envs)
    return 0 if report["status"] in ("VECTOR_PASS","VECTOR_DIAGNOSTIC_ONLY") else 2
try:rc=main()
except Exception as e:
    write(a.out/"fatal.json",dict(error=repr(e)))
    app.close()
    raise
if a.exit_on_complete and a.headless:
    emit("RAL_ISAAC_EXIT_AFTER_COMMITTED_REPORT",returncode=rc)
    sys.stdout.flush();sys.stderr.flush()
    os._exit(rc)
app.close()
raise SystemExit(rc)
