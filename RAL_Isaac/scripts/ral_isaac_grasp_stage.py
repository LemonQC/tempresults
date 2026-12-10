"""M3 observation and physical grasp gate; no proxy-positive labels."""
import json, os, subprocess, time
from pathlib import Path
import numpy as np
import torch
from isaaclab.utils.math import matrix_from_quat, quat_from_matrix
from ral_isaac_manifest import write
from ral_isaac_sr5_control import orientation_error, quat_apply, quat_inv
from ral_isaac_primitives import assemble

def collect_and_grasp(a,sim,robot,obj,ctl,step,cameras,contacts,ri,order,o,pre,lo,hi,row,dt):
    n=len(ri);device=robot.device
    folder=a.out/"clouds";folder.mkdir(exist_ok=True)
    rgbd=a.out/"rgbd";rgbd.mkdir(exist_ok=True)
    # Cameras are sampled only at the settled pre-action state.
    for _ in range(6): sim.render()
    views=[];refs={};eligible={}
    for i in range(n):
        env=int(ri[i]);prefix=f"/World/envs/env_{env:06d}/Object"
        # Reconstruct target world envelope for calibration diagnostic only.
        local=torch.tensor([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])],dtype=torch.float32,device=device)-torch.tensor([.56,0.,.35],device=device)
        corners=quat_apply(pre[i,3:7].expand(8,-1),local)+pre[i,:3]
        bmin=corners.amin(0).cpu().numpy()-.025;bmax=corners.amax(0).cpu().numpy()+.025
        targets=[];scenes=[];ref=None
        for name in ("external","wrist"):
            cam=cameras[env,name];cam.update(dt,force_recompute=True);d=cam.data
            rgb=d.output["rgb"][0].cpu().numpy()
            depth=d.output["distance_to_image_plane"][0].cpu().numpy().squeeze()
            seg=d.output["instance_id_segmentation_fast"][0].cpu().numpy().squeeze()
            info=d.info
            if isinstance(info,list):info=info[0]
            info=info["instance_id_segmentation_fast"]
            labels=info.get("idToLabels",{})
            if isinstance(labels,str):labels=json.loads(labels)
            if seg.ndim!=2:raise RuntimeError("Expected non-colorized instance IDs")
            ids=[int(k) for k,v in labels.items() if prefix in str(v)]
            K=d.intrinsic_matrices[0].cpu().numpy()
            pos=d.pos_w[0].cpu().numpy()
            R=matrix_from_quat(d.quat_w_ros[0]).cpu().numpy()
            h,w=depth.shape;u,v=np.meshgrid(np.arange(w),np.arange(h))
            valid=np.isfinite(depth)&(depth>.03)&(depth<3.)
            xyz=np.stack(((u-K[0,2])*depth/K[0,0],(v-K[1,2])*depth/K[1,1],depth),axis=-1)
            world=xyz@R.T+pos
            mask=valid&np.isin(seg,ids)
            pc=world[mask]
            alignment=float(((pc>=bmin)&(pc<=bmax)).all(1).mean()) if len(pc) else None
            if len(pc) and alignment>=.95:
                targets.append(pc)
                if ref is None:ref=(pos,R)
            local_world=world-o[i].cpu().numpy()
            crop=valid&(local_world[:,:,0]>.10)&(local_world[:,:,0]<1.20)&(np.abs(local_world[:,:,1])<.46)&(local_world[:,:,2]>-.02)&(local_world[:,:,2]<.5)
            scenes.append(world[crop][::2])
            rec=dict(env=env,camera=name,points=len(pc),alignment=alignment,target_ids=ids,intrinsics=K.tolist(),position=pos.tolist(),rotation_ros=R.tolist(),label_count=len(labels))
            views.append(rec)
            write(a.out/"observation.json",dict(views=views))
            np.savez_compressed(rgbd/f"env_{env:06d}_{name}.npz",rgb=rgb,depth_m=depth,segmentation=seg,target_mask=mask,intrinsics=K,camera_position_world=pos,camera_to_world_R=R)
            if env==0:
                try:
                    from PIL import Image
                    Image.fromarray(rgb[:,:,:3].astype(np.uint8)).save(a.out/f"preview_{name}.png")
                    Image.fromarray((mask*255).astype(np.uint8)).save(a.out/f"mask_{name}.png")
                except ImportError:pass
        eligible[env]=False
        if ref is not None and sum(map(len,targets))>=128 and sum(map(len,scenes))>=128:
            pos,R=ref;refs[env]=ref;eligible[env]=True
            np.savez_compressed(folder/f"env_{env:06d}.npz",target_camera=((np.concatenate(targets)-pos)@R).astype(np.float32),scene_camera=((np.concatenate(scenes)-pos)@R).astype(np.float32),camera_position_world=pos,camera_to_world_R=R)
    obs=dict(worlds=n,eligible=sum(eligible.values()),views=views,segmentation="privileged simulator instance IDs; not deployment observation")
    write(a.out/"observation.json",obs)
    print("RAL_M3_OBSERVATION",json.dumps(dict(worlds=n,eligible=obs["eligible"])),flush=True)
    if a.observe_only or not any(eligible.values()):
        status="OBSERVATION_READY" if any(eligible.values()) else "OBSERVATION_REVIEW"
        write(a.out/"summary.json",dict(status=status,worlds=n,observation_ready=obs["eligible"],physical_success=0,formal_ready=False))
        return 0 if status=="OBSERVATION_READY" else 2
    # Use original installed GraspNet in isolated interpreter, not Isaac's
    # incompatible Torch environment. No geometric fallback.
    worker=Path(__file__).with_name("ral_isaac_graspnet_worker.py").resolve()
    env=os.environ.copy()
    for k in ("PYTHONPATH","PYTHONHOME","LD_LIBRARY_PATH","LD_PRELOAD"):env.pop(k,None)
    env["PATH"]=str(a.graspnet_python.resolve().parent)+":"+env.get("PATH","")
    out=a.out/"graspnet_candidates.json"
    cmd=[str(a.graspnet_python.absolute()),str(worker),"--input",str(folder.resolve()),"--output",str(out.resolve()),"--graspnet-root",str(a.graspnet_root.resolve()),"--graspnet-checkpoint",str(a.graspnet_checkpoint.resolve()),"--graspnet-device",a.device]
    with (a.out/"graspnet_worker.log").open("w") as log:
        rc=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=900).returncode
    if rc or not out.exists():raise RuntimeError("GraspNet worker failed; inspect graspnet_worker.log")
    result=json.loads(out.read_text());by_env={x["env"]:x for x in result["results"]}
    p,q,_=ctl.tcp_pose();p=p.clone();q=q.clone()
    gp=p.clone();gq=q.clone();approach=torch.zeros_like(p);approach[:,2]=-1.
    active=torch.zeros(n,dtype=torch.bool,device=device);selected={}
    # Use previous MuJoCo calibrated TCP conversion: GraspNet x approach,
    # y closing; TCP local closing=-x, height=-y, approach=+z.
    for i in range(n):
        env_id=int(ri[i]);entry=by_env.get(env_id,{})
        candidates=entry.get("candidates",[])
        if env_id not in refs:continue
        origin,Rcam=refs[env_id]
        for rank,g in enumerate(candidates[a.rank_offset:],a.rank_offset):
            g=np.asarray(g);G=Rcam@g[4:13].reshape(3,3);d=G[:,0]
            R=G[:,[1,2,0]]@np.diag([-1.,-1.,1.])
            trans=origin+Rcam@g[13:16]
            tcp=trans+(g[3]-.0165)*d
            if not np.isfinite(tcp).all() or abs(np.linalg.det(R)-1)>.01:continue
            # Conservative diagnostic feasibility: approach downward, finger
            # plane clear of tabletop. No assertion that rejected grasps are impossible.
            tip=tcp+.0165*d
            if d[2]>-.25 or tip[2]<.012 or tcp[2]>.28:continue
            gp[i]=torch.tensor(tcp,device=device);gq[i]=quat_from_matrix(torch.tensor(R,dtype=torch.float32,device=device))
            approach[i]=torch.tensor(d,device=device);active[i]=True
            selected[env_id]=dict(rank=rank+1,score=float(g[0]),width_m=float(g[1]),tcp=tcp.tolist(),rotation=R.tolist(),approach=d.tolist());break
    write(a.out/"selected_grasps.json",selected)
    failed=~active.clone();initial=pre.clone()
    targets=robot.data.joint_pos[:,ctl.arm_ids].clone()
    traces=[]
    def phase(name,target_p,target_q,waypoints=100):
        nonlocal targets,failed
        start_p,start_q,_=ctl.tcp_pose()
        tr=assemble([(start_p.clone(),start_q.clone()),(target_p,target_q)],[waypoints])
        idx=torch.zeros(n,dtype=torch.long,device=device);age=torch.zeros_like(idx);rows=torch.arange(n,device=device)
        done=torch.zeros(n,dtype=torch.bool,device=device)
        peak=torch.zeros(n,device=device)
        for k in range(waypoints*18+400):
            now,rot,off=ctl.tcp_pose();goal=tr[rows,idx]
            ep=goal[:,:3]-now;er=orientation_error(goal[:,3:],rot);pe=ep.norm(dim=-1);ae=er.norm(dim=-1)
            j=ctl.jacobian(off);jt=j.transpose(1,2)
            dq=(jt@torch.linalg.solve(j@jt+.05**2*ctl.eye,torch.cat((ep*.20,er*.15),dim=-1).unsqueeze(-1))).squeeze(-1)
            cur=robot.data.joint_pos[:,ctl.arm_ids];lim=robot.data.soft_joint_pos_limits[:,ctl.arm_ids]
            ok=torch.isfinite(dq).all(1)&torch.isfinite(pe)&torch.isfinite(ae)
            failed|=((~ok)|(age>400)|(pe>.10))&~done
            proposed=targets+torch.nan_to_num(dq,nan=0.,posinf=0.,neginf=0.).clamp(-.008,.008)
            proposed=torch.maximum(torch.minimum(proposed,cur+.08),cur-.08)
            proposed=torch.maximum(torch.minimum(proposed,lim[...,1]),lim[...,0])
            targets=torch.where(failed[:,None],cur,proposed)
            robot.set_joint_position_target(targets,joint_ids=ctl.arm_ids)
            peak=torch.maximum(peak,pe)
            reached=(pe<.006)&(ae<.05)&~failed
            done|=reached&(idx==waypoints-1)
            advance=reached&(idx<waypoints-1);idx+=advance.long();age=torch.where(advance,torch.zeros_like(age),age+1)
            step()
            if bool((failed|done).all()):break
        failed|=~done
        traces.append(dict(stage=name,steps=k+1,done=done.cpu().tolist(),failed=failed.cpu().tolist(),peak_error=peak.cpu().tolist()))
        write(a.out/"grasp_tracking.json",dict(phases=traces))
        print("RAL_M3_PHASE",name,"done",int((~failed).sum()),flush=True)
    def forces():
        vals=[]
        for i in range(n):
            env_id=int(ri[i]);f=[]
            for side in ("left","right"):
                sensor=contacts[env_id,side];sensor.update(dt,force_recompute=True)
                mat=sensor.data.force_matrix_w
                if mat is None or mat.numel()==0:raise RuntimeError("Missing target-filtered contact forces")
                f.append(mat.norm(dim=-1).max())
            vals.append(torch.stack(f))
        return torch.stack(vals)
    if bool(active.any()):
        # Motion only; no object reset after observation, no attachment or forces.
        phase("pregrasp",gp-.10*approach,gq,120)
        phase("approach",gp,gq,100)
        # Reject gross displacement during approach to avoid counting an accidental push.
        moved=(obj.data.root_pose_w[order,:3]-initial[:,:3]).norm(dim=-1)
        failed|=moved>.025
        ctl.command_jaws(torch.where(failed[:,None],torch.full((n,2),.04,device=device),torch.zeros((n,2),device=device)))
        for _ in range(100):step()
        f=forces();write(a.out/"close_contacts.json",dict(forces_n=f.cpu().tolist(),failed=failed.cpu().tolist()))
        failed|=~(f>.1).all(1)
        lift=gp.clone();lift[:,2]+=.10
        phase("lift",lift,gq,100)
        hold_run=torch.zeros(n,dtype=torch.long,device=device);max_run=hold_run.clone()
        rel0=None
        for k in range(100):
            step()
            now,rot,_=ctl.tcp_pose();pose=obj.data.root_pose_w[order]
            rel=quat_apply(quat_inv(rot),pose[:,:3]-now)
            if rel0 is None:rel0=rel.clone()
            drift=(rel-rel0).norm(dim=-1);dz=pose[:,2]-initial[:,2]
            f=forces();ok=(dz>=.06)&(drift<.012)&(f>.1).all(1)&~failed
            hold_run=torch.where(ok,hold_run+1,torch.zeros_like(hold_run))
            max_run=torch.maximum(max_run,hold_run)
    else:
        hold_run=torch.zeros(n,dtype=torch.long,device=device);max_run=hold_run.clone()
    final=obj.data.root_pose_w[order].clone()
    success=(hold_run>=int(.5/dt))&~failed&active
    records=[]
    for i in range(n):
        e=int(ri[i]);records.append(dict(env=e,object_id=row["object_id"],before=initial[i].cpu().tolist(),after=final[i].cpu().tolist(),candidate=selected.get(e),lift_m=float(final[i,2]-initial[i,2]),hold_steps=int(hold_run[i]),max_hold_steps=int(max_run[i]),physical_success=bool(success[i]),status="PHYSICAL_GRASP_PILOT_PASS" if bool(success[i]) else "UNKNOWN_OR_FAILED" if bool(active[i]) else "NO_ELIGIBLE_CANDIDATE"))
    # Keep this diagnostic separate from formal bank. Collision audit and
    # repeatability still required before these states become training positives.
    report=dict(status="GRASP_PILOT_PASS" if bool(success.any()) else "GRASP_PILOT_REVIEW",worlds=n,observation_ready=sum(eligible.values()),attempted=int(active.sum()),physical_success=int(success.sum()),formal_ready=False,records=records,provider=result["provider"],note="One selected candidate per environment; no negative labels; no full arm/table collision audit yet.")
    write(a.out/"summary.json",report)
    print("RAL_M3_COMPLETE",json.dumps({k:report[k] for k in ("status","worlds","attempted","physical_success")}),flush=True)
    return 0 if bool(success.any()) else 2
