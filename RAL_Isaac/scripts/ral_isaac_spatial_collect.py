"""Stable-state dataset, not an interaction rollout or a graspability field."""
import collections, hashlib, os, time
from pathlib import Path
import numpy as np
import torch
from isaaclab.utils.math import matrix_from_quat, quat_from_matrix
from ral_spatial_grasp import surface,antipodal,object_filter,world_candidates,diverse

LABELS=("GRASPABLE","SAMPLED_GEOMETRY_BLOCKED","CANDIDATE_COVERAGE_INSUFFICIENT","EXECUTION_UNRESOLVED","PHYSICAL_FAILURE_UNRESOLVED","OBSERVATION_INVALID")
def run(a,sim,robot,obj,ctl,joint_ik,o,order,envs,rows,dt,physics,drop,snapshot,wait_settled,restore,evaluate,progress,context,case,done_dir,write,t,cpu):
    import omni.usd
    from ral_isaac_tensor_executor import TensorExecutor
    stage=omni.usd.get_context().get_stage()
    dev=robot.device;n=len(envs);banks=[];counts={x["object_id"]:collections.Counter() for x in rows};anchors={}
    cache=Path(os.environ.get("RAL_SPATIAL_LIBRARY",str(a.out/"candidate_library")));cache.mkdir(parents=True,exist_ok=True)
    anchor_path=Path(os.environ.get("RAL_SPATIAL_ANCHORS",str(a.out/"positive_anchors.json")))
    from ral_isaac_manifest import read
    if anchor_path.is_file():anchors.update(read(anchor_path))
    library_contract="mesh_antipodal_sampled_v1:"+str(a.spatial_points)+":"+str(a.spatial_candidates)
    for i,e in enumerate(envs):
        row=rows[i];oid=row["object_id"]
        # Seed candidate library by object identity, not the current visit.
        seed=int(hashlib.sha256((oid+row["source_sha256"]).encode()).hexdigest()[:8],16)
        progress("mesh_library",object_id=oid,object_index=i+1,objects=n)
        try:
            npz=cache/(oid+".npz");meta_path=cache/(oid+".json")
            old=read(meta_path) if meta_path.is_file() else {}
            if npz.is_file() and old.get("contract")==library_contract and old.get("source_sha256")==row["source_sha256"] and old.get("scale")==row["scale"] and not old.get("error"):
                with np.load(npz,allow_pickle=False) as z:
                    bank={k:z[k] for k in ("tcp","rotation","width","score","contacts")};mask=z["object_clear"]
                info=old
            else:
                pts,norm,meta=surface(stage,f"/World/envs/env_{e:06d}/Object",seed,a.spatial_points)
                bank=antipodal(pts,norm,seed,a.spatial_candidates)
                mask=object_filter(bank,pts,dev)
                tmp=npz.with_suffix(".tmp.npz");np.savez_compressed(tmp,**bank,object_clear=mask,surface_points=pts,surface_normals=norm);tmp.replace(npz)
                info=dict(**meta,object_id=oid,source_sha256=row["source_sha256"],scale=row["scale"],contract=library_contract,sampled=len(bank["tcp"]),object_clear=int(mask.sum()),seed=seed,error=None)
            # A large proposal count alone is not sufficient coverage; count distinct approach directions among object-clear proposals.
            dirs=bank["rotation"][mask,:,2]
            info["object_clear_direction_bins"]=int(len(np.unique(np.rint(dirs/.5).astype(int),axis=0)))
            banks.append((bank,mask,info))
        except (ValueError,RuntimeError,TypeError,AttributeError) as exc:
            info=dict(object_id=oid,sampled=0,object_clear=0,error=str(exc));banks.append((None,None,info))
        write(cache/(oid+".json"),info)
    write(a.out/"mesh_library_summary.json",dict(objects=[b[2] for b in banks],graspnet_calls=0,approximate=True))
    exe=TensorExecutor(robot,ctl,joint_ik,o,physics,dt)
    status="COLLECTION_COMPLETE";start=time.time()
    def summary(r):
        sums=collections.Counter()
        for c in counts.values():sums.update(c)
        result=dict(protocol="ral_spatial_state_v1",status=status,rounds_completed=r,planned_rounds=a.rounds,training=False,graspnet_calls=0,interaction_attempts=0,ppo_updates=0,totals=dict(sums),by_object={k:dict(v) for k,v in counts.items()},positive_objects=sum(c["GRASPABLE"]>0 for c in counts.values()),elapsed_seconds=time.time()-start,formal_ready=False)
        write(a.out/"summary.json",result)
    completed=0
    for r in range(a.rounds):
        deadline=float(os.environ.get("RAL_COLLECT_DEADLINE","0"))
        stop=os.environ.get("RAL_COLLECT_STOP_FILE","")
        if (deadline and time.time()>=deadline) or (stop and Path(stop).exists()):
            status="COLLECTION_PAUSED";break
        import shutil
        if shutil.disk_usage(a.out).free<5*1024**3:status="DISK_RESERVE";break
        context.update(round=r,batch=f"r{r:07d}_spatial")
        rng=np.random.default_rng(a.seed+10007*r)
        wall=time.monotonic();progress("random_stable_pose")
        refs=[anchors.get(x["object_id"]) for x in rows]
        refs=[x if isinstance(x,dict) and "pose_local" in x else None for x in refs]
        parent=[x["state_id"] if x else None for x in refs]
        valid,settle=drop(rng,r,reference_poses=[x["pose_local"] if x else None for x in refs]);snap=snapshot()
        folder=a.out/"batches"/context["batch"];folder.mkdir(parents=True,exist_ok=True)
        if case.enabled and r<a.case_rounds:case.start(folder.name,torch.where(valid)[0].cpu().tolist())
        pose=snap["pose"];rot=matrix_from_quat(pose[:,3:7]);pools=[];audits=[]
        for i,e in enumerate(envs):
            oid=rows[i]["object_id"];c=counts[oid];c["requested"]+=1
            bank,mask,info=banks[i]
            audit=dict(object_id=oid,env=e,stable=bool(valid[i]),sampled=info["sampled"],object_clear=info["object_clear"],geometry_count=0,top=0,side=0,oblique=0,upward=0,endpoint_checked=0,endpoint_passed=0,mesh_error=info["error"],object_clear_direction_bins=info.get("object_clear_direction_bins",0))
            pool=[]
            if bool(valid[i]):
                c["stable"]+=1
                if bank is not None and len(bank["tcp"]):
                    pp,rr,ok,z=world_candidates(bank,mask,pose[i,:3],rot[i],float(o[i,2]),dev)
                    d=rr[:,:,2][:,2]
                    audit.update(geometry_count=int(ok.sum()),top=int((ok&(d<=-.707)).sum()),side=int((ok&(d.abs()<.35)).sum()),upward=int((ok&(d>=.707)).sum()),oblique=int((ok&(d.abs()>=.35)&(d.abs()<.707)).sum()))
                    # Save exact candidate IDs, independent of execution.
                    np.savez_compressed(folder/f"env_{e:06d}_geometry.npz",candidate_ids=torch.where(ok)[0].cpu().numpy(),pose_local=np.r_[cpu(pose[i,:3]-o[i]),cpu(pose[i,3:7])])
                    pool=diverse(bank,pp,rr,ok,z,a.spatial_preflight)
            pools.append(pool);audits.append(audit)
        # Search endpoint feasibility on the batched solver, before any physical attempt.
        # Only checked subset is reported; no assertion that all other candidates fail.
        selected=[[] for _ in envs]
        for k in range(max(map(len,pools),default=0)):
            active=torch.tensor([bool(valid[i]) and k<len(pools[i]) and len(selected[i])<a.top_k for i in range(n)],device=dev)
            if not bool(active.any()):break
            gp,gq,_=ctl.tcp_pose();gp=gp.clone();gq=gq.clone();direction=torch.zeros_like(gp);direction[:,2]=-1
            ix=torch.where(active)[0].cpu().tolist()
            for i in ix:
                b=pools[i][k];gp[i]=t(b["tcp"]);gq[i]=quat_from_matrix(t(b["rotation"]));direction[i]=t(b["approach"])
            q,ok,flip=exe.choose_grasp_orientation(gp,gq,direction,active)
            for i in ix:
                audits[i]["endpoint_checked"]+=1
                if bool(ok[i]):
                    audits[i]["endpoint_passed"]+=1
                    selected[i].append(dict(pools[i][k],rotation=cpu(matrix_from_quat(q[i])),preflight_symmetry_flipped=bool(flip[i])))
        write(folder/"geometry_audit.json",dict(records=audits,preflight_budget=a.spatial_preflight,physical_budget=a.top_k))
        progress("physical_grasp_validation",stable=int(valid.sum()),geometry_worlds=sum(b["geometry_count"]>0 for b in audits),endpoint_worlds=sum(bool(x) for x in selected))
        states,_=evaluate(folder,valid,"spatial_random_stable",parent,a.seed+10007*r,settle,manual_candidates=selected)
        by={b["env"]:b for b in states}
        for i,e in enumerate(envs):
            if e not in by:continue
            b=by[e];audit=audits[i];oid=b["object_id"];c=counts[oid]
            statuses=[x["status"] for x in b["trials"]]
            if b["physical_success"]:label="GRASPABLE"
            elif audit["sampled"]<256 or audit["mesh_error"] or audit["object_clear"]<32 or audit["object_clear_direction_bins"]<4:label="CANDIDATE_COVERAGE_INSUFFICIENT"
            elif audit["geometry_count"]==0:label="SAMPLED_GEOMETRY_BLOCKED"
            elif not selected[i] or any(x.startswith(("RESET_","PLAN_","TRACKING_")) for x in statuses):label="EXECUTION_UNRESOLVED"
            else:label="PHYSICAL_FAILURE_UNRESOLVED"
            views={name:str((folder/"rgbd"/f"env_{e:06d}_{name}.npz").relative_to(a.out)) for name in ("wrist","external")}
            visibility={v["camera"]:bool(v["points"]>=128 and v["alignment"] is not None and v["alignment"]>=.95) for v in b["observation"]}
            b.update(label=label,source="spatial_anchor_reset" if parent[i] else "spatial_seed_search",release_pose_local=settle["release_pose_local"][i],geometry=audit,geometry_file=str((folder/f"env_{e:06d}_geometry.npz").relative_to(a.out)) if (folder/f"env_{e:06d}_geometry.npz").is_file() else None,views=views,visual_valid=visibility,reference_positive_state_id=parent[i],physical_transition=False,graspnet_calls=0)
            if label=="GRASPABLE" and not refs[i]:anchors[oid]=dict(state_id=b["state_id"],pose_local=b["pose_local"],asset_sha256=b["asset_sha256"])
            b["object_has_verified_positive"]=oid in anchors
            c["anchor_resets"]+=int(parent[i] is not None)
            c[label]+=1;c["visual_valid"]+=int(all(visibility.get(name,False) for name in ("wrist","external")))
            c["geometry_count"]+=audit["geometry_count"];c["top"]+=audit["top"];c["side"]+=audit["side"];c["oblique"]+=audit["oblique"];c["upward"]+=audit["upward"];c["endpoint_checked"]+=audit["endpoint_checked"];c["endpoint_passed"]+=audit["endpoint_passed"]
            c["physical_attempts"]+=len(statuses)
            for x in statuses:c["trial_"+x]+=1
        case.close(states)
        write(folder/"states.json",dict(protocol="ral_spatial_state_v1",states=states,training=False))
        write(done_dir/f"round_{r:07d}.json",dict(round=r,states=states,transitions=[],random_requested=n,stable_random=int(valid.sum()),wall_seconds=time.monotonic()-wall))
        write(anchor_path,anchors)
        completed=r+1;status="COLLECTING";summary(completed)
        progress("round_committed",positive=sum(b["physical_success"] for b in states),seconds=time.monotonic()-wall)
    if status=="COLLECTING":status="COLLECTION_COMPLETE"
    summary(completed);return 0
