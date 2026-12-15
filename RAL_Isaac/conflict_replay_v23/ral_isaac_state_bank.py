"""Persistent GPU collection of positive, bounded-hard and transition banks.

A parent link documents a physical generation path, NEVER a mandatory learning
goal. Each candidate attempt starts from a checked reset of the observed
state. No object state writes between the start and end of any physical action.
"""
import json, os, subprocess, time, math
from pathlib import Path
import numpy as np
import torch
from isaaclab.utils.math import matrix_from_quat, quat_from_matrix
from ral_isaac_manifest import write as atomic_write, read, sha

def write(path,data):
    # Preserve diagnostic failures explicitly as null, never fake finite data.
    def clean(x):
        if isinstance(x,float) and not math.isfinite(x):return None
        if isinstance(x,list):return [clean(v) for v in x]
        if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
        return x
    atomic_write(path,clean(data))
from ral_isaac_sr5_control import orientation_error, quat_apply
from ral_isaac_primitives import assemble

@torch.no_grad()
def collect(a,sim,robot,obj,ctl,step,cameras,contacts,ri,order,o,corners,rows,dt,manifest_hash,contract_hash,joint_ik=None):
    device=robot.device;n=len(ri)
    envs=ri.cpu().tolist()
    def t(x):return torch.as_tensor(x,dtype=torch.float32,device=device)
    def cpu(x):return x.detach().cpu().tolist()
    allmask=torch.ones(n,dtype=torch.bool,device=device)
    qhome=robot.data.default_joint_pos.clone()
    down=quat_from_matrix(t([[0.,-1.,0.],[-1.,0.,0.],[0.,0.,-1.]]).expand(n,-1,-1))
    targets=qhome[:,ctl.arm_ids].clone()
    lim=robot.data.soft_joint_pos_limits[:,ctl.arm_ids]
    finger=t([[x,y,z] for x in (-.052,.052) for y in (-.012,.012) for z in (-.0385,.0165)])
    home_p=o+t([.56,0.,.30])
    stats=dict(physics_steps=0,candidate_attempts=0)
    upgrade=bool(a.online and a.grasp_local_v5);local_upgrade=upgrade;previous_candidates={}
    audit_baseline,audit_variant=("v4","v5") if a.grasp_local_v5 else ("v3","v4")
    audit_protocol="matched_v4_vs_local_geometry_v5" if a.grasp_local_v5 else "matched_v3_vs_wrist_geometry_v4"
    reliability_rounds=[]
    progress_context=dict(round=None,batch=None)
    def progress(stage,**kw):
        data=dict(**progress_context,stage=stage,physics_world_steps=stats["physics_steps"],candidate_attempts=stats["candidate_attempts"],wall_time=time.time(),**kw)
        write(a.out/"live_progress.json",data)
        print("RAL_LIVE",json.dumps(data),flush=True)
    from ral_isaac_case_video import CaseVideo
    case=CaseVideo(a,sim,cameras,envs,rows,dt)
    def physics():
        step();stats["physics_steps"]+=n
        case.step()
    def world_pose():return obj.data.root_pose_w[order].clone()
    def local_pose():
        x=world_pose();x[:,:3]-=o;return x
    def bounds(pose):
        v=quat_apply(pose[:,None,3:7].expand(-1,8,-1),corners)+pose[:,None,:3]
        return v.amin(1),v.amax(1)
    def clearance(p,q):
        x=quat_apply(q[:,None].expand(-1,8,-1),finger[None].expand(n,-1,-1))+p[:,None]
        return x[:,:,2].amin(1)
    def stable():
        p=local_pose();v=obj.data.root_vel_w[order]
        lo,hi=bounds(p)
        return torch.isfinite(p).all(1)&torch.isfinite(v).all(1)&(p[:,0]>.17)&(p[:,0]<1.12)&(p[:,1].abs()<.34)&(lo[:,2]>-.04)&(hi[:,2]<.40)&(v[:,:3].norm(dim=1)<=a.settle_linear_mps)&(v[:,3:].norm(dim=1)<=a.settle_angular_radps)
    def wait_settled(requested):
        """Require a continuous stationary window ending at the current state.

        Never freeze an object that settles early. All requested worlds remain
        under gravity and dynamics while waiting for the slower worlds.
        Any velocity or pose-drift violation restarts that world's window.
        """
        case.mark("wait for continuous stability")
        required=int(math.ceil(a.settle_window_s/dt))
        budget=int(math.ceil(a.settle_timeout_s/dt))
        streak=torch.zeros(n,dtype=torch.long,device=device)
        anchor=world_pose()
        peak_v=torch.zeros(n,device=device);peak_w=peak_v.clone()
        peak_dp=peak_v.clone();peak_dr=peak_v.clone()
        elapsed=0
        gate_names=("object_workspace_or_bounds","object_linear_velocity","object_angular_velocity","tcp_home_position","tcp_home_orientation","arm_velocity","jaw_opening","window_position_drift","window_rotation_drift")
        violations=torch.zeros((n,len(gate_names)),dtype=torch.long,device=device)
        max_streak=torch.zeros_like(streak)
        last_metrics={}
        for k in range(budget if bool(requested.any()) else 0):
            physics();elapsed=k+1
            p=world_pose();vel=obj.data.root_vel_w[order]
            v=vel[:,:3].norm(dim=1);w=vel[:,3:].norm(dim=1)
            tcp,tcp_q,_=ctl.tcp_pose()
            arm_vel=robot.data.joint_vel[:,ctl.arm_ids].abs().amax(1)
            jaw_pos=robot.data.joint_pos[:,ctl.jaw_ids]
            home_pe=(tcp-home_p).norm(dim=1);home_ae=orientation_error(down,tcp_q).norm(dim=1)
            jaw_err=(jaw_pos-.04).abs().amax(1)
            home_ok=(home_pe<.025)&(home_ae<.15)&(arm_vel<.05)&(jaw_err<.006)
            fresh=streak==0
            anchor=torch.where(fresh[:,None],p,anchor)
            dp=(p[:,:3]-anchor[:,:3]).norm(dim=1)
            dr=orientation_error(p[:,3:7],anchor[:,3:7]).norm(dim=1)
            stable_ok=stable()
            good=requested&stable_ok&home_ok&(dp<=a.settle_position_m)&(dr<=math.radians(a.settle_angle_deg))
            workspace_bad=~stable_ok&(v<=a.settle_linear_mps)&(w<=a.settle_angular_radps)
            failures=torch.stack((workspace_bad,~(v<=a.settle_linear_mps),~(w<=a.settle_angular_radps),~(home_pe<.025),~(home_ae<.15),~(arm_vel<.05),~(jaw_err<.006),~(dp<=a.settle_position_m),~(dr<=math.radians(a.settle_angle_deg))),dim=1)
            violations+=(failures&requested[:,None]).long()
            last_metrics=dict(object_linear_mps=v,object_angular_radps=w,tcp_home_position_error_m=home_pe,tcp_home_rotation_error_rad=home_ae,arm_velocity_radps=arm_vel,jaw_open_error_m=jaw_err,window_position_drift_m=dp,window_rotation_drift_rad=dr)
            def peak(prev,x):
                return torch.where(good,torch.where(fresh,x,torch.maximum(prev,x)),torch.zeros_like(prev))
            peak_v=peak(peak_v,v);peak_w=peak(peak_w,w)
            peak_dp=peak(peak_dp,dp);peak_dr=peak(peak_dr,dr)
            streak=torch.where(good,streak+1,torch.zeros_like(streak))
            max_streak=torch.maximum(max_streak,streak)
            # Device-to-host synchronization only occasionally; the gate itself
            # is evaluated on EVERY physical step for EVERY world.
            if (k+1)%8==0 and bool(((streak>=required)|~requested).all()):break
        accepted=requested&(streak>=required)
        report=dict(requested=cpu(requested),accepted=cpu(accepted),elapsed_physics_steps=elapsed,
            elapsed_sim_seconds=elapsed*dt,required_steps=required,continuous_steps=cpu(streak),
            peak_linear_mps=cpu(peak_v),peak_angular_radps=cpu(peak_w),
            peak_position_drift_m=cpu(peak_dp),peak_rotation_drift_rad=cpu(peak_dr),
            window_s=a.settle_window_s,timeout_s=a.settle_timeout_s,env_ids=envs,
            maximum_continuous_steps=cpu(max_streak),gate_violation_steps={name:cpu(violations[:,i]) for i,name in enumerate(gate_names)},
            final_gate_metrics={k:cpu(v) for k,v in last_metrics.items()},gate_note="Overlapping violation counts; original acceptance criteria unchanged.")
        return accepted,report
    def jaw(x,mask=None):
        if mask is None:cmd=torch.full((n,2),x,device=device)
        else:cmd=torch.where(mask[:,None],torch.full((n,2),x,device=device),torch.full((n,2),.04,device=device))
        ctl.command_jaws(cmd)
    def snapshot():
        return dict(pose=world_pose(),joints=robot.data.joint_pos.clone(),vel=obj.data.root_vel_w[order].clone(),jvel=robot.data.joint_vel.clone())
    def reset(pose,joints=None,settle=160):
        # Explicit branch/episode reset, never a manipulation action.
        nonlocal targets
        case.mark("episode reset (not a physical action)")
        joints=qhome.clone() if joints is None else joints.clone()
        x=obj.data.root_pose_w.clone();x[order]=pose
        robot.reset();obj.reset()
        robot.write_joint_state_to_sim(joints,torch.zeros_like(joints))
        robot.set_joint_position_target(qhome)
        obj.write_root_pose_to_sim(x);obj.write_root_velocity_to_sim(torch.zeros_like(obj.data.root_vel_w))
        robot.write_data_to_sim();obj.write_data_to_sim()
        for ss in contacts.values():ss.reset()
        targets=qhome[:,ctl.arm_ids].clone()
        sim.forward();robot.update(dt);obj.update(dt)
        for _ in range(settle):physics()
    def restore(snap,requested):
        # The continuous 2 s stability gate already includes physical settling.
        # Avoid a redundant fixed 80-step warm-up for every candidate replay.
        reset(snap["pose"],snap["joints"],0)
        settled,report=wait_settled(requested)
        p=world_pose()
        dp=(p[:,:3]-snap["pose"][:,:3]).norm(dim=1)
        dr=orientation_error(p[:,3:7],snap["pose"][:,3:7]).norm(dim=1)
        dq=(robot.data.joint_pos-snap["joints"]).abs().amax(1)
        return settled&(dp<=.003)&(dr<=math.radians(3))&(dq<=.04),dp,dr,report
    def discovery_quats(rng,r):
        # Cover six signed principal-axis support directions, with randomized
        # yaw; every fourth sweep includes unrestricted SO(3) samples.
        # These are proposed drop orientations, never assumed stable or hard.
        from ral_isaac_sr5_control import quat_mul
        h=math.sqrt(.5)
        base=t([[1,0,0,0],[0,1,0,0],[h,h,0,0],[h,-h,0,0],[h,0,h,0],[h,0,-h,0]])
        replicas={};ix=[]
        for b in rows:
            oid=b["object_id"];j=replicas.get(oid,0);replicas[oid]=j+1;ix.append((j,r))
        face=[(j+r*replicas[b["object_id"]])%6 for (j,r),b in zip(ix,rows)]
        th=t(rng.uniform(-math.pi,math.pi,n))
        yaw=torch.stack((torch.cos(th/2),torch.zeros_like(th),torch.zeros_like(th),torch.sin(th/2)),1)
        q=quat_mul(yaw,base[torch.tensor(face,device=device)])
        if r%4==3:
            q=t(rng.normal(size=(n,4)));q=q/q.norm(dim=1,keepdim=True)
        return q
    def drop(rng,r,requested=None,reference_poses=None):
        if a.drop_mode=="so3":
            q=t(rng.normal(size=(n,4)));q=q/q.norm(dim=1,keepdim=True)
        else:q=discovery_quats(rng,r)
        p=o.clone();p[:,0]+=.56;p[:,:2]+=t(rng.uniform(-.045,.045,(n,2)))
        if reference_poses is not None:
            from ral_isaac_sr5_control import quat_mul
            for i,ref in enumerate(reference_poses):
                if ref is None:continue
                prior=t(ref);p[i,:2]=o[i,:2]+prior[:2]+t(rng.uniform(-.025,.025,2))
                p[i,0]=p[i,0].clamp(o[i,0]+.515,o[i,0]+.605);p[i,1]=p[i,1].clamp(o[i,1]-.045,o[i,1]+.045)
                # Mixture of relative tilts and globally sampled support poses.
                # No attempt to force a formerly positive pose into a negative one.
                if r%4 in (1,2):
                    angle=float(rng.uniform(-math.pi,math.pi));az=float(rng.uniform(-math.pi,math.pi));yaw=float(rng.uniform(-math.pi,math.pi))
                    delta=t([math.cos(angle/2),math.cos(az)*math.sin(angle/2),math.sin(az)*math.sin(angle/2),0.])
                    spin=t([math.cos(yaw/2),0.,0.,math.sin(yaw/2)])
                    q[i]=quat_mul(spin[None],quat_mul(delta[None],prior[None,3:7]))[0]
                elif r%4==3:q[i]=quat_mul(q[i:i+1],prior[None,3:7])[0]
        x=quat_apply(q[:,None].expand(-1,8,-1),corners)
        # Low release retains proposed support faces more often; every fourth
        # support sweep still uses a high unrestricted SO(3) release.
        release=.008 if a.drop_mode=="support" and r%4!=3 else .08
        p[:,2]=release-x[:,:,2].amin(1)
        reset(torch.cat((p,q),1),settle=80)
        accepted,report=wait_settled(allmask if requested is None else requested)
        if reference_poses is not None:
            report.update(release_pose_local=cpu(torch.cat((p-o,q),1)),reference_pose_local=reference_poses,physical_transition=False)
        return accepted,report
    def phase(name,gp,gq,active,waypoints=80,trace=None):
        nonlocal targets
        case.mark(name)
        progress(name,active=int(active.sum()))
        phase_start=time.monotonic();last_report=phase_start
        p,q,_=ctl.tcp_pose();tr=assemble([(p.clone(),q.clone()),(gp,gq)],[waypoints])
        idx=torch.zeros(n,dtype=torch.long,device=device);age=torch.zeros_like(idx);ids=torch.arange(n,device=device)
        bad=~active.clone();done=torch.zeros_like(bad)
        peak=torch.zeros(n,device=device);min_z=torch.full_like(peak,1e3);peak_contact=torch.zeros(n,device=device)
        for k in range(waypoints*18+400):
            now,rot,off=ctl.tcp_pose();goal=tr[ids,idx]
            ep=goal[:,:3]-now;er=orientation_error(goal[:,3:],rot)
            pe=ep.norm(dim=1);ae=er.norm(dim=1);z=clearance(now,rot)
            j=ctl.jacobian(off);jt=j.transpose(1,2)
            solved,info=torch.linalg.solve_ex(j@jt+.05**2*ctl.eye,torch.cat((ep*.20,er*.15),1).unsqueeze(-1))
            dq=(jt@solved).squeeze(-1)
            ok=torch.isfinite(dq).all(1)&torch.isfinite(pe)&torch.isfinite(ae)&(info==0)
            bad|=(~ok|(age>400)|(pe>.10)|(z<-.003))&~done
            cur=robot.data.joint_pos[:,ctl.arm_ids]
            prop=targets+torch.nan_to_num(dq,nan=0.,posinf=0.,neginf=0.).clamp(-.008,.008)
            prop=torch.maximum(torch.minimum(prop,cur+.08),cur-.08)
            prop=torch.maximum(torch.minimum(prop,lim[...,1]),lim[...,0])
            targets=torch.where(bad[:,None],cur,prop)
            robot.set_joint_position_target(targets,joint_ids=ctl.arm_ids)
            peak=torch.maximum(peak,torch.nan_to_num(pe,nan=1e3));min_z=torch.minimum(min_z,torch.nan_to_num(z,nan=-1e3))
            reached=(pe<.006)&(ae<.05)&~bad
            done|=reached&(idx==waypoints-1)
            advance=reached&(idx<waypoints-1)
            idx+=advance.long();age=torch.where(advance,torch.zeros_like(age),age+1)
            physics()
            if name in ("perturb_precontact","perturb_sweep") and k%8==0 and bool((~bad).any()):
                peak_contact=torch.maximum(peak_contact,forces(~bad).amax(1))
            if trace is not None and k%32==0:
                trace.append(dict(phase=name,step=k,tcp_local=cpu(now-o),tcp_quat=cpu(rot),object_pose_local=cpu(local_pose()),goal_local=cpu(goal[:,:3]-o),valid=cpu(~bad)))
            if k%32==0 and time.monotonic()-last_report>=15:
                progress(name,phase_steps=k+1,active=int((~bad&~done).sum()),phase_seconds=round(time.monotonic()-phase_start,2))
                last_report=time.monotonic()
            if (k%8==7 or k==0) and bool((bad|done).all()):break
        # Check actual pose at phase end, not just an earlier completion latch.
        pp,qq,_=ctl.tcp_pose()
        result=done&~bad&((pp-gp).norm(dim=1)<.012)&(orientation_error(gq,qq).norm(dim=1)<.10)
        diag=dict(phase=name,steps=k+1,success=cpu(result),peak_error_m=cpu(peak),min_finger_z_m=cpu(min_z),peak_sampled_target_contact_n=cpu(peak_contact))
        return result,diag
    def fast_grasp_phase(name,gp,gq,active,waypoints=80,trace=None):
        """Sparse closed-loop path; every physical tick still checks clearance.

        No state writes, no force application, same endpoint tolerance as
        legacy. Stall/timeouts remain tracking failures, never hard labels.
        """
        nonlocal targets
        case.mark(name)
        stride=a.grasp_control_stride
        budget={"pregrasp":960,"approach":480,"lift":1200}[name]
        p,q,_=ctl.tcp_pose()
        # Intermediate spacing is ~15 mm / 0.10 rad, capped to the old
        # waypoint count. Advancing still requires actual tracking.
        length=(gp-p).norm(dim=1)
        angle=orientation_error(gq,q).norm(dim=1)
        count=torch.maximum(torch.ceil(length/.015),torch.ceil(angle/.10)).long().clamp(2,waypoints-1)
        idx=torch.ones(n,dtype=torch.long,device=device)
        age=torch.zeros_like(idx);stalled=torch.zeros_like(idx)
        bad=~active.clone();done=torch.zeros_like(bad)
        best=torch.full((n,),float("inf"),device=device)
        ever_reached=torch.zeros_like(bad)
        reacquire_count=torch.zeros_like(idx)
        peak=torch.zeros(n,device=device);min_z=torch.full_like(peak,1e3)
        start=time.monotonic()
        progress(name,active=int(active.sum()),controller="fast",stride=stride,budget=budget)
        if not bool(active.any()):
            return active,dict(phase=name,steps=0,success=cpu(active),controller="fast",peak_error_m=cpu(peak),min_finger_z_m=cpu(clearance(p,q)),peak_sampled_target_contact_n=cpu(peak),wall_seconds=0.)
        q1=torch.where((q*gq).sum(1,keepdim=True)<0,-gq,gq)
        for k in range(budget):
            now,rot,off=ctl.tcp_pose();z=clearance(now,rot)
            min_z=torch.minimum(min_z,torch.nan_to_num(z,nan=-1e3))
            bad|=(~torch.isfinite(now).all(1)|~torch.isfinite(rot).all(1)|(z<-.003))
            if k%stride==0:
                f=(idx.float()/count.float())[:,None]
                goal=p+f*(gp-p);qr=q+f*(q1-q);qr=qr/qr.norm(dim=1,keepdim=True).clamp_min(1e-8)
                ep=goal-now;er=orientation_error(qr,rot);pe=ep.norm(dim=1);ae=er.norm(dim=1)
                peak=torch.maximum(peak,torch.nan_to_num(pe,nan=1e3))
                err=pe+.10*ae
                # Completion is a live condition, not a latched exemption from
                # control. A world at its endpoint continues Cartesian feedback
                # while other worlds move, and must reacquire if it drifts.
                at_endpoint=idx>=count
                within=(pe<.006)&(ae<.05)&~bad
                reacquire=done&~within&~bad
                reacquire_count+=reacquire.long()
                done=at_endpoint&within
                ever_reached|=done
                improved=(err<best-.0003)|reacquire
                best=torch.where(improved,err,best)
                stalled=torch.where(improved|done,torch.zeros_like(stalled),stalled+stride)
                age=torch.where(reacquire|done,torch.zeros_like(age),age)
                bad|=((stalled>=160)|(age>=240)|(pe>.10)|~torch.isfinite(err))&~done
                reached=within&~bad
                advance=reached&(idx<count)
                idx+=advance.long()
                age=torch.where(advance|done,torch.zeros_like(age),age+stride)
                best=torch.where(advance|done,torch.full_like(best,float("inf")),best)
                stalled=torch.where(advance|done,torch.zeros_like(stalled),stalled)
                f=(idx.float()/count.float())[:,None]
                goal=p+f*(gp-p);qr=q+f*(q1-q);qr=qr/qr.norm(dim=1,keepdim=True).clamp_min(1e-8)
                ep=goal-now;er=orientation_error(qr,rot)
                j=ctl.jacobian(off);jt=j.transpose(1,2)
                sol,info=torch.linalg.solve_ex(j@jt+.05**2*ctl.eye,torch.cat((ep*.35,er*.25),1).unsqueeze(-1))
                dq=(jt@sol).squeeze(-1)
                bad|=(info!=0)|~torch.isfinite(dq).all(1)
                cur=robot.data.joint_pos[:,ctl.arm_ids]
                prop=targets+torch.nan_to_num(dq,nan=0.,posinf=0.,neginf=0.).clamp(-.008*stride,.008*stride)
                prop=torch.maximum(torch.minimum(prop,cur+.08),cur-.08)
                prop=torch.maximum(torch.minimum(prop,lim[...,1]),lim[...,0])
                targets=torch.where(bad[:,None],cur,prop)
                if bool((bad|done).all()):
                    robot.set_joint_position_target(targets,joint_ids=ctl.arm_ids)
                    break
            # Hold immediately when clearance becomes invalid between IK updates.
            cur=robot.data.joint_pos[:,ctl.arm_ids]
            targets=torch.where(bad[:,None],cur,targets)
            robot.set_joint_position_target(targets,joint_ids=ctl.arm_ids)
            physics()
        pp,qq,_=ctl.tcp_pose()
        result=done&~bad&((pp-gp).norm(dim=1)<.012)&(orientation_error(gq,qq).norm(dim=1)<.10)&(clearance(pp,qq)>=-.003)
        diag=dict(phase=name,steps=k+1,success=cpu(result),controller="fast",peak_error_m=cpu(peak),min_finger_z_m=cpu(min_z),
                  peak_sampled_target_contact_n=cpu(torch.zeros_like(peak)),wall_seconds=round(time.monotonic()-start,3),
                  waypoint_count=cpu(count),last_waypoint=cpu(idx),stalled_steps=cpu(stalled),
                  bad=cpu(bad),done=cpu(done),ever_reached_endpoint=cpu(ever_reached),endpoint_reacquisitions=cpu(reacquire_count),final_position_error_m=cpu((pp-gp).norm(dim=1)),
                  final_rotation_error_rad=cpu(orientation_error(gq,qq).norm(dim=1)),
                  final_joint_pos=cpu(robot.data.joint_pos[:,ctl.arm_ids]),
                  joint_limit_margin_rad=cpu(torch.minimum(robot.data.joint_pos[:,ctl.arm_ids]-lim[...,0],lim[...,1]-robot.data.joint_pos[:,ctl.arm_ids]).amin(1)),
                  target_local=cpu(gp-o),target_quaternion=cpu(gq),actual_local=cpu(pp-o),actual_quaternion=cpu(qq))
        return result,diag
    def direct_grasp_phase(name,gp,gq,active):
        """Experimental simulated endpoint IK, no intermediate waypoint gating.
        Physics/contact response remains enabled; geometric clearance is checked
        at the endpoint only. This is not a collision-free motion planner.
        """
        nonlocal targets
        case.mark(name+" | direct IK")
        stride=a.grasp_control_stride
        budget={"pregrasp":360,"approach":240,"lift":400}[name]
        bad=~active.clone()
        streak=torch.zeros(n,dtype=torch.long,device=device)
        peak=torch.zeros(n,device=device)
        steps=0;start=time.monotonic()
        progress(name,controller="direct",active=int(active.sum()),budget=budget,stride=stride)
        if bool(active.any()):
            for k in range(budget):
                if k%stride==0:
                    p,q,off=ctl.tcp_pose()
                    ep=gp-p;er=orientation_error(gq,q)
                    pe=ep.norm(dim=1);ae=er.norm(dim=1)
                    finite=torch.isfinite(pe)&torch.isfinite(ae)
                    j=ctl.jacobian(off);jt=j.transpose(1,2)
                    sol,info=torch.linalg.solve_ex(j@jt+.05**2*ctl.eye,torch.cat((ep*.55,er*.40),1).unsqueeze(-1))
                    dq=(jt@sol).squeeze(-1)
                    bad|=~finite|(info!=0)|~torch.isfinite(dq).all(1)
                    peak=torch.maximum(peak,torch.nan_to_num(pe,nan=1e3))
                    cur=robot.data.joint_pos[:,ctl.arm_ids]
                    # Bound joint-command increments, not Cartesian waypoint count.
                    prop=targets+torch.nan_to_num(dq,nan=0.,posinf=0.,neginf=0.).clamp(-.016*stride,.016*stride)
                    prop=torch.maximum(torch.minimum(prop,cur+.12),cur-.12)
                    prop=torch.maximum(torch.minimum(prop,lim[...,1]),lim[...,0])
                    targets=torch.where(bad[:,None],cur,prop)
                    within=(pe<.006)&(ae<.05)&~bad
                    streak=torch.where(within,streak+1,torch.zeros_like(streak))
                    robot.set_joint_position_target(targets,joint_ids=ctl.arm_ids)
                    if bool((bad|(streak>=3)).all()):break
                physics();steps+=1
        pp,qq,_=ctl.tcp_pose()
        pe=(pp-gp).norm(dim=1);ae=orientation_error(gq,qq).norm(dim=1)
        endpoint_z=clearance(pp,qq)
        result=active&~bad&(streak>=3)&(pe<.012)&(ae<.10)&(endpoint_z>=-.003)
        diag=dict(phase=name,controller="direct",steps=steps,success=cpu(result),
            wall_seconds=round(time.monotonic()-start,3),peak_error_m=cpu(peak),
            clearance_checks="endpoint_only",endpoint_finger_z_m=cpu(endpoint_z),min_finger_z_m=None,
            final_position_error_m=cpu(pe),final_rotation_error_rad=cpu(ae),done=cpu(streak>=3),bad=cpu(bad),
            target_local=cpu(gp-o),actual_local=cpu(pp-o),target_quaternion=cpu(gq),actual_quaternion=cpu(qq),
            joint_limit_margin_rad=cpu(torch.minimum(robot.data.joint_pos[:,ctl.arm_ids]-lim[...,0],lim[...,1]-robot.data.joint_pos[:,ctl.arm_ids]).amin(1)))
        return result,diag
    def cartesian_joint_phase(name,gp,gq,active,trace=None):
        """Preplan continuous Cartesian segments before moving. Finger clearance
        is sampled; this is not a full-arm collision checker."""
        nonlocal targets
        case.mark(name+" | Cartesian planned")
        start=time.monotonic()
        p0,q0,_=ctl.tcp_pose();current=robot.data.joint_pos[:,ctl.arm_ids].clone()
        qg=torch.where((q0*gq).sum(1,keepdim=True)<0,-gq,gq)
        distance=(gp-p0).norm(dim=1);angle=orientation_error(qg,q0).norm(dim=1)
        needed=torch.maximum((distance/.025).ceil(),(angle/.15).ceil())
        segments=max(1,min(48,int(needed[active].max().item()))) if bool(active.any()) else 1
        ids=torch.arange(n,device=device);planned=active.clone();prev=current.clone()
        goals=[];plan_records=[];p_prev=p0.clone()
        for j in range(1,segments+1):
            f=j/segments
            pp=p0+f*(gp-p0);qq=(1-f)*q0+f*qg;qq=qq/qq.norm(dim=1,keepdim=True).clamp_min(1e-9)
            goal,ok,pe,ae,it=joint_ik.solve_near(pp-o,qq,prev,planned)
            wrapped=goal+torch.round((prev-goal)/(2*math.pi))*(2*math.pi)
            within=(wrapped>=lim[...,0])&(wrapped<=lim[...,1])
            goal=torch.where(within,wrapped,goal)
            branch=(goal-prev).abs().amax(1)
            clear=torch.full((n,),float("inf"),device=device)
            line_error=torch.zeros(n,device=device)
            for u in (.2,.4,.6,.8,1.):
                qp=prev+u*(goal-prev)
                fp,fq,_=joint_ik.fk(qp,ids)
                clear=torch.minimum(clear,clearance(fp+o,fq))
                line_error=torch.maximum(line_error,((fp+o)-(p_prev+u*(pp-p_prev))).norm(dim=1))
            good=planned&ok&(branch<.45)&(clear>=.002)&(line_error<.012)
            plan_records.append(dict(segment=j,ik_solved=cpu(ok),joint_step_rad=cpu(branch),planned_min_finger_z_m=cpu(clear),planned_line_error_m=cpu(line_error),ik_position_error_m=cpu(pe),ik_rotation_error_rad=cpu(ae),accepted=cpu(good)))
            planned=good
            goals.append((goal.clone(),pp.clone(),qq.clone()))
            prev=torch.where(planned[:,None],goal,prev);p_prev=pp
            if not bool(planned.any()):break
        progress(name,controller="cartesian_joint",active=int(active.sum()),planned=int(planned.sum()),segments=segments)
        live=planned.clone();min_z=torch.full((n,),float("inf"),device=device)
        peak_contact=torch.zeros(n,device=device);samples=[];steps=0
        for j,(goal,pp,qq) in enumerate(goals):
            if not bool(live.any()):break
            cur=robot.data.joint_pos[:,ctl.arm_ids].clone();delta=goal-cur
            seg_start,_,_=ctl.tcp_pose();seg_start=seg_start.clone()
            seg_vector=pp-seg_start;seg_sq=seg_vector.square().sum(1).clamp_min(1e-10)
            peak_path_error=torch.zeros(n,device=device)
            dur=(delta.abs().amax(1)*1.5/(.7*dt)).ceil().long().clamp(8,180)
            dur=torch.where(live,dur,torch.zeros_like(dur))
            streak=torch.zeros(n,dtype=torch.long,device=device)
            for k in range(int(dur.max())+80):
                now,rot,_=ctl.tcp_pose();z=clearance(now,rot);min_z=torch.minimum(min_z,z)
                along=((now-seg_start)*seg_vector).sum(1)/seg_sq
                nearest=seg_start+along.clamp(0.,1.)[:,None]*seg_vector
                path_error=(now-nearest).norm(dim=1);peak_path_error=torch.maximum(peak_path_error,path_error)
                live&=torch.isfinite(now).all(1)&torch.isfinite(rot).all(1)&(z>=-.001)&(path_error<.012)
                f=((k+1)/dur.clamp_min(1)).clamp(0.,1.)[:,None];f=f*f*(3-2*f)
                ref=cur+f*delta
                targets=torch.where(live[:,None],ref,robot.data.joint_pos[:,ctl.arm_ids])
                robot.set_joint_position_target(targets,joint_ids=ctl.arm_ids);physics();steps+=1
                now,rot,_=ctl.tcp_pose()
                pe=(now-pp).norm(dim=1);ae=orientation_error(qq,rot).norm(dim=1)
                hit=live&(k+1>=dur)&(pe<.004)&(ae<.04)
                streak=torch.where(hit,streak+1,torch.zeros_like(streak))
                if trace is not None and k%4==0:
                    peak_contact=torch.maximum(peak_contact,forces(live).amax(1))
                    trace.append(dict(phase=name,step=steps,tcp_local=cpu(now-o),tcp_quat=cpu(rot),object_pose_local=cpu(local_pose()),valid=cpu(live)))
                if k%16==0:samples.append(dict(segment=j+1,step=steps,position_error_m=cpu(pe),rotation_error_rad=cpu(ae),path_error_m=cpu(peak_path_error),reference=cpu(ref),actual=cpu(robot.data.joint_pos[:,ctl.arm_ids])))
                if bool((~live|(streak>=3)).all()):break
            live&=streak>=3
            samples.append(dict(segment=j+1,step=steps,segment_complete=True,success=cpu(live),peak_path_error_m=cpu(peak_path_error)))
        pp,qq,_=ctl.tcp_pose();pe=(pp-gp).norm(dim=1);ae=orientation_error(gq,qq).norm(dim=1)
        result=live&(pe<.006)&(ae<.05)&(clearance(pp,qq)>=-.001)
        return result,dict(phase=name,controller="cartesian_joint",steps=steps,success=cpu(result),plan_success=cpu(planned),
            planned_segments=segments,plan_records=plan_records,tracking_samples=samples,min_finger_z_m=cpu(min_z),
            final_position_error_m=cpu(pe),final_rotation_error_rad=cpu(ae),target_local=cpu(gp-o),actual_local=cpu(pp-o),
            peak_sampled_target_contact_n=cpu(peak_contact),wall_seconds=time.monotonic()-start)
    def joint_grasp_phase(name,gp,gq,active,trace=None):
        if a.tensor_executor:
            from ral_isaac_tensor_executor import TensorExecutor
            executor=TensorExecutor(robot,ctl,joint_ik,o,physics,dt)
            case.mark(name+" | tensor motion")
            result,diag=executor.move(name,gp,gq,active,linear=name not in ("pregrasp","ppo_high","ppo_home"))
            progress(name,controller=diag["controller"],active=int(active.sum()),completed=int(result.sum()))
            return result,diag
        if a.cartesian_plan:return cartesian_joint_phase(name,gp,gq,active,trace)
        nonlocal targets
        case.mark(name+" | joint IK")
        start=time.monotonic()
        current=robot.data.joint_pos[:,ctl.arm_ids].clone()
        if bool(active.any()):
            goal,solved,ik_pe,ik_ae,iterations=joint_ik.solve(gp-o,gq,current,active)
        else:
            goal=current.clone();solved=active.clone();ik_pe=torch.zeros(n,device=device);ik_ae=ik_pe.clone();iterations=0
        progress(name,controller="joint",active=int(active.sum()),ik_solved=int(solved.sum()),ik_iterations=iterations)
        qdelta=goal-current
        # Smooth joint-space command, then bounded static tracking correction.
        # No simulator state write, no object teleportation, no clearance bypass.
        duration=(qdelta.abs().amax(1)*1.5/(.9*dt)).ceil().long().clamp(24,480)
        duration=torch.where(solved,duration,torch.zeros_like(duration))
        steps=0;tracking_samples=[]
        peak_contact=torch.zeros(n,device=device)
        integral=torch.zeros_like(current)
        bad=~solved.clone();streak=torch.zeros(n,dtype=torch.long,device=device)
        min_z=torch.full((n,),float("inf"),device=device)
        if bool(solved.any()):
            for k in range(int(duration.max())+160):
                p,q,_=ctl.tcp_pose();cur=robot.data.joint_pos[:,ctl.arm_ids]
                z=clearance(p,q);min_z=torch.minimum(min_z,z)
                bad|=~torch.isfinite(cur).all(1)|~torch.isfinite(z)|(z<-.003)
                f=((k+1)/duration.clamp_min(1)).clamp(0.,1.)[:,None];f=f*f*(3-2*f)
                ref=current+f*qdelta
                err=ref-cur
                # With the GOMP-inspired passive dynamics profile, use plain
                # joint PD: avoid integral windup against physical constraints.
                if a.robot_dynamics=="original":integral=(integral+.025*err).clamp(-.15,.15)
                prop=(ref+integral).clamp(min=lim[...,0],max=lim[...,1])
                targets=torch.where(bad[:,None],cur,prop)
                robot.set_joint_position_target(targets,joint_ids=ctl.arm_ids)
                physics();steps+=1
                if trace is not None and k%4==0:
                    peak_contact=torch.maximum(peak_contact,forces(~bad).amax(1))
                    pp0,qq0,_=ctl.tcp_pose()
                    trace.append(dict(phase=name,step=k,tcp_local=cpu(pp0-o),tcp_quat=cpu(qq0),object_pose_local=cpu(local_pose()),valid=cpu(~bad)))
                pp,qq,_=ctl.tcp_pose()
                pe=(pp-gp).norm(dim=1);ae=orientation_error(gq,qq).norm(dim=1)
                reached=(k+1>=duration)&(pe<.006)&(ae<.05)&~bad
                streak=torch.where(reached,streak+1,torch.zeros_like(streak))
                if k%16==0 or k+1==int(duration.max())+160:
                    tracking_samples.append(dict(step=k+1,reference=cpu(ref),command=cpu(targets),actual=cpu(robot.data.joint_pos[:,ctl.arm_ids]),velocity_radps=cpu(robot.data.joint_vel[:,ctl.arm_ids]),gravity_feedforward_nm=cpu(robot.data.joint_effort_target[:,ctl.arm_ids]),estimated_computed_effort_nm=cpu(robot.data.computed_torque[:,ctl.arm_ids]),estimated_applied_effort_nm=cpu(robot.data.applied_torque[:,ctl.arm_ids]),integral_offset=cpu(integral),position_error_m=cpu(pe),rotation_error_rad=cpu(ae)))
                if k%4==3 and bool((bad|(streak>=4)).all()):break
        pp,qq,_=ctl.tcp_pose();pe=(pp-gp).norm(dim=1);ae=orientation_error(gq,qq).norm(dim=1)
        result=solved&~bad&(streak>=4)&(pe<.012)&(ae<.10)&(clearance(pp,qq)>=-.003)
        return result,dict(phase=name,controller="joint",steps=steps,success=cpu(result),
            wall_seconds=time.monotonic()-start,gravity_compensation=a.joint_gravity_comp,robot_dynamics=a.robot_dynamics,tracking_samples=tracking_samples,peak_sampled_target_contact_n=cpu(peak_contact),
            final_joint_error_rad=cpu(goal-robot.data.joint_pos[:,ctl.arm_ids]),final_joint_velocity_radps=cpu(robot.data.joint_vel[:,ctl.arm_ids]),
            effort_note="Implicit-actuator computed/applied effort estimates, not measured motor torques",ik_solved=cpu(solved),ik_iterations=iterations,
            ik_position_error_m=cpu(ik_pe),ik_rotation_error_rad=cpu(ik_ae),goal_joint_pos=cpu(goal),
            final_joint_pos=cpu(robot.data.joint_pos[:,ctl.arm_ids]),min_finger_z_m=cpu(min_z),
            final_position_error_m=cpu(pe),final_rotation_error_rad=cpu(ae),bad=cpu(bad),
            target_local=cpu(gp-o),actual_local=cpu(pp-o),target_quaternion=cpu(gq),actual_quaternion=cpu(qq))
    def grasp_phase(name,gp,gq,active,waypoints):
        if a.grasp_controller=="joint":return joint_grasp_phase(name,gp,gq,active)
        if a.grasp_controller=="direct":return direct_grasp_phase(name,gp,gq,active)
        if a.grasp_controller=="fast":return fast_grasp_phase(name,gp,gq,active,waypoints)
        return phase(name,gp,gq,active,waypoints)
    def forces(mask=None):
        out=[]
        use=[True]*n if mask is None else mask.cpu().tolist()
        for i,e in enumerate(envs):
            if not use[i]:
                out.append(torch.zeros(2,device=device));continue
            f=[]
            for side in ("left","right"):
                ss=contacts[e,side];ss.update(dt,force_recompute=True);mat=ss.data.force_matrix_w
                if mat is None or mat.numel()==0:raise RuntimeError("Missing target-filtered contact force")
                f.append(mat.norm(dim=-1).max())
            out.append(torch.stack(f))
        return torch.stack(out)
    def servo(gp,gq,active,steps):
        nonlocal targets
        for _ in range(steps):
            p,q,off=ctl.tcp_pose();ep=gp-p;er=orientation_error(gq,q)
            j=ctl.jacobian(off);jt=j.transpose(1,2)
            solution,info=torch.linalg.solve_ex(j@jt+.05**2*ctl.eye,torch.cat((ep*.20,er*.15),1).unsqueeze(-1))
            dq=(jt@solution).squeeze(-1);cur=robot.data.joint_pos[:,ctl.arm_ids]
            active=active&torch.isfinite(dq).all(1)&(info==0)&(clearance(p,q)>-.003)
            proposed=targets+torch.nan_to_num(dq,nan=0.,posinf=0.,neginf=0.).clamp(-.008,.008)
            proposed=torch.maximum(torch.minimum(proposed,cur+.08),cur-.08)
            proposed=torch.maximum(torch.minimum(proposed,lim[...,1]),lim[...,0])
            targets=torch.where(active[:,None],proposed,cur)
            robot.set_joint_position_target(targets,joint_ids=ctl.arm_ids);physics()
        return active
    # Immutable collection settings; resumption may extend rounds only.
    config=dict(protocol="ral_state_bank_v1",manifest_sha256=manifest_hash,contract_sha256=contract_hash,
                objects=[x["object_id"] for x in rows],asset_sha256=[x["source_sha256"] for x in rows],
                seed=a.seed,worlds=n,top_k=a.top_k,grasp_budget=a.grasp_budget,min_hard_attempts=a.min_hard_attempts,
                reverse_per_positive=a.reverse_per_positive,jaw_effort=a.jaw_effort,width=a.width,height=a.height,
                reference_camera="wrist",grasp_input="wrist_only_rgbd",min_down=a.min_down,candidate_policy=a.candidate_policy,infer_batch_size=a.infer_batch_size,
                settle_window_s=a.settle_window_s,settle_timeout_s=a.settle_timeout_s,settle_linear_mps=a.settle_linear_mps,
                settle_angular_radps=a.settle_angular_radps,settle_position_m=a.settle_position_m,settle_angle_deg=a.settle_angle_deg,
                online=a.online,online_perturb=a.online_perturb if a.online else None,horizon=a.horizon if a.online else None,substeps=a.substeps if a.online else None,min_positive=a.min_positive if a.online else None,hard_separation_deg=a.hard_separation_deg if a.online else None,easy_screen_count=a.easy_screen_count if a.online else None,easy_recheck_every=a.easy_recheck_every if a.online else None,drop_protocol="uniform_so3" if a.drop_mode=="so3" else "low_release_support_plus_so3_v1" if a.drop_mode=="support" else "six_support_directions_plus_so3_v2",visual_points=a.visual_points if a.online else None,policy_lr=a.policy_lr if a.online else None,
                grasp_controller=a.grasp_controller,grasp_control_stride=a.grasp_control_stride,collection_reset=a.collection_reset,
                grasp_controller_revision={"fast":"fast_live_endpoint_v3","legacy":"legacy_v1","direct":"direct_endpoint_pilot_v1","joint":("joint_gomp_dynamics_pilot_v3" if a.robot_dynamics=="gomp" else "joint_kinematic_gravity_pilot_v2" if a.joint_gravity_comp else "joint_kinematic_pilot_v1")}[a.grasp_controller],
                seed_first=a.seed_first,seed_search_rounds=a.seed_search_rounds if a.seed_first else None,
                first_positive=a.first_positive,from_positive_sha256=sha(a.from_positive) if a.from_positive else None,
                robot_dynamics=a.robot_dynamics,graspnet_collision_thresh=a.graspnet_collision_thresh,archive_mode=a.archive_mode,keep_rgbd=a.keep_rgbd,checkpoint=str(a.graspnet_checkpoint.resolve()),
                label_definition="positive=physical lift+bilateral hold; hard=bounded eligible candidates tried with physical failure only; unknown separate",
                coordinate="local environment XYZ, WXYZ quaternion",formal_ready=False)
    if a.cartesian_plan:
        config["grasp_controller_revision"]="joint_cartesian_path_v1"
        config["cartesian_plan"]=True
    if a.tensor_executor:
        config["grasp_controller_revision"]="tensor_free_transit_cartesian_v1"
        config["proposal_repeats"]=a.proposal_repeats
    if a.success_ppo:config.update(online_objective="external_rgbd_terminal_grasp_success_v6" if a.online else None,live_grasp_attempts=a.live_grasp_attempts,grasp_preflight=a.grasp_preflight)
    if a.grasp_reliability:config.update(grasp_reliability_protocol=audit_protocol,training=False)
    if a.online and a.success_ppo:config.update(grasp_local_v5=a.grasp_local_v5,random_baseline_every=a.random_baseline_every,interaction_collect_only=a.interaction_collect_only,visual_archive=a.visual_archive,task_failure_policy="executed_control_failure_is_zero_reward; observation/inference failures excluded")
    if a.spatial_state_collect:config.update(protocol="ral_spatial_state_v1",grasp_input="mesh_labels_only",checkpoint=None,training=False,spatial_candidates=a.spatial_candidates,spatial_points=a.spatial_points,spatial_preflight=a.spatial_preflight,label_definition="positive physical lift; sampled_geometry_blocked is bounded approximate evidence; execution and unknown separate")
    if a.foundation_test:config["foundation_fixture"]="cuboid_45x40x60mm_density600"
    if a.experience_bank is not None:
        config["experience_source"]=str(a.experience_bank.resolve())
        config["experience_source_hashes"]={k:sha(a.experience_bank/k) for k in ("campaign_config.json","positive_bank.json","hard_state_bank.json")}
        config["experience_protocol"]="tensor_ycb_positive_replay_v1" if a.tensor_ycb_test else "alternating_reset_and_physical_v1"
        if a.hard_audit_repeats:
            config["experience_protocol"]="hard_revalidation_v1"
            config["hard_audit_repeats"]=a.hard_audit_repeats
        if a.experience_audit is not None:
            config["experience_audit_sha256"]=sha(a.experience_audit)
            config["experience_protocol"]="paired_direct_vs_recorded_sweep_v1"
    cf=a.out/"collection_config.json"
    if cf.exists():
        if not a.resume:raise RuntimeError("Existing dataset; use --resume or a fresh --out")
        old=read(cf);old.setdefault("grasp_controller","legacy");old.setdefault("grasp_control_stride",2);old.setdefault("collection_reset",False);old.setdefault("grasp_controller_revision","fast_latched_endpoint_v2" if old["grasp_controller"]=="fast" else "legacy_v1");old.setdefault("seed_first",False);old.setdefault("seed_search_rounds",None);old.setdefault("first_positive",False);old.setdefault("from_positive_sha256",None);old.setdefault("archive_mode","key");old.setdefault("robot_dynamics","original");old.setdefault("graspnet_collision_thresh",.01)
        if old!=config:raise RuntimeError("Cannot resume with changed collection configuration")
    else:write(cf,config)
    # Per-round atomic commits; incomplete rounds are never counted.
    done_dir=a.out/"rounds";done_dir.mkdir(exist_ok=True)
    def aggregate():
        records=[];transitions=[]
        for f in sorted(done_dir.glob("round_*.json")):
            b=read(f);records.extend(b["states"]);transitions.extend(b["transitions"])
        pos=[r for r in records if r["label"]=="POSITIVE"]
        hard=[r for r in records if r["label"]=="HARD_BOUNDED"]
        other=[r for r in records if r["label"] not in ("POSITIVE","HARD_BOUNDED")]
        counts={x["object_id"]:dict(positive=0,hard=0,unknown=0,unique_positive_bins=0,unique_hard_bins=0,reverse=0) for x in rows}
        bins={}
        for r in records:
            oid=r["object_id"];k="positive" if r["label"]=="POSITIVE" else "hard" if r["label"]=="HARD_BOUNDED" else "unknown"
            counts[oid][k]+=1
            counts[oid]["reverse"]+=int(r["source"]=="physical_reverse")
            if k!="unknown":
                p=np.array(r["pose_local"]);q=p[3:7];q=q if q[np.argmax(np.abs(q))]>=0 else -q
                key=tuple(np.rint(np.r_[p[:3]/.02,q/.087]).astype(int).tolist())
                bins.setdefault((oid,k),set()).add(key)
        for (oid,k),v in bins.items():counts[oid]["unique_"+k+"_bins"]=len(v)
        for name,items in (("positive_bank",pos),("hard_state_bank",hard),("unknown_bank",other),("transition_bank",transitions)):
            write(a.out/(name+".json"),dict(protocol="ral_state_bank_v1",formal_ready=False,records=items))
        report=dict(status="COLLECTING",rounds_completed=len(list(done_dir.glob("round_*.json"))),
                    random_drop_attempts=sum(read(f).get("random_requested",n) for f in done_dir.glob("round_*.json")),stable_random_states=sum(r["source"]=="random_drop" for r in records),
                    states=len(records),positive=len(pos),hard=len(hard),unknown=len(other),
                    transitions=len(transitions),paired_hard=sum(r["source"]=="physical_reverse" for r in hard),
                    random_reset_paired_hard=sum(tr["kind"]=="random_pose_reset" and tr.get("child_label")=="HARD_BOUNDED" for tr in transitions),
                    stable_seed_states=sum(r["source"]=="seed_pose" for r in records),seed_search_attempts=sum(read(f).get("seed_requested",0) for f in done_dir.glob("round_*.json")),
                    object_counts=counts,pose_bin_note="approximate 2cm XYZ and quaternion-component bins; not symmetry-aware",
                    formal_ready=False,physics_world_steps_this_process=stats["physics_steps"],candidate_attempts_this_process=stats["candidate_attempts"])
        write(a.out/"summary.json",report)
        print("RAL_BANK_PROGRESS",json.dumps({k:v for k,v in report.items() if k!="object_counts"}),flush=True)
        return report
    # One GraspNet process for the whole session. Existing environment isolation
    # was verified in M3; no package installs.
    env=os.environ.copy()
    for k in ("PYTHONPATH","PYTHONHOME","LD_LIBRARY_PATH","LD_PRELOAD"):env.pop(k,None)
    env["PATH"]=str(a.graspnet_python.resolve().parent)+":"+env.get("PATH","")
    worker_lib=a.graspnet_python.absolute().parent.parent/"lib"
    if worker_lib.is_dir():env["LD_LIBRARY_PATH"]=str(worker_lib)
    worker=Path(__file__).with_name("ral_isaac_graspnet_daemon.py").resolve()
    cmd=[str(a.graspnet_python.absolute()),str(worker),"--graspnet-root",str(a.graspnet_root.resolve()),
         "--graspnet-checkpoint",str(a.graspnet_checkpoint.resolve()),"--graspnet-device",a.device,"--graspnet-collision-thresh",str(a.graspnet_collision_thresh),"--grasp-budget",str(a.grasp_budget),"--infer-batch-size",str(a.infer_batch_size)]
    log=None;proc=None
    if not a.spatial_state_collect and not a.candidate_replay:
        log=(a.out/"graspnet_daemon.log").open("a")
        proc=subprocess.Popen(cmd,env=env,stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,text=True)
    def predict(folder,seed):
        output=(folder/"graspnet_candidates.json").resolve()
        if output.exists():output.unlink()
        if proc.poll() is not None:raise RuntimeError("GraspNet daemon exited")
        proc.stdin.write(json.dumps(dict(input=str((folder/"clouds").resolve()),output=str(output),seed=seed))+"\n");proc.stdin.flush()
        deadline=time.monotonic()+900
        while not output.exists():
            if proc.poll() is not None:raise RuntimeError("GraspNet daemon exited; inspect log")
            if time.monotonic()>deadline:raise TimeoutError("GraspNet response timed out")
            time.sleep(.1)
        return read(output)
    def predict_ensemble(folder,seed):
        if a.proposal_repeats==1:return predict(folder,seed)
        from collections import defaultdict,Counter
        grouped=defaultdict(list);identity=None
        for j in range(a.proposal_repeats):
            value=predict(folder,seed+104729*j)
            write(folder/f"graspnet_pass_{j:02d}.json",value)
            identity=value["provider"]
            for row in value["results"]:grouped[row["env"]].append(row)
        results=[]
        for eid,passes in grouped.items():
            good=[p for p in passes if p["status"]=="PREDICTED"]
            if not good:
                results.append(passes[0]);continue
            candidates=sorted([g for p in good for g in p["candidates"]],key=lambda g:g[0],reverse=True)
            kept=[]
            for g in candidates:
                xyz=np.asarray(g[13:16]);rot=np.asarray(g[4:13]).reshape(3,3)
                if any(np.linalg.norm(xyz-np.asarray(h[13:16]))<.004 and (rot[:,0]@np.asarray(h[4:13]).reshape(3,3)[:,0])>.99 and abs(rot[:,1]@np.asarray(h[4:13]).reshape(3,3)[:,1])>.99 for h in kept):continue
                kept.append(g)
            counts=Counter()
            for p in good:counts.update(p["counts"])
            results.append(dict(env=eid,status="PREDICTED",candidates=kept,counts=dict(counts),proposal_repeats=len(good),unique_merged=len(kept)))
        result=dict(provider=identity,results=results,proposal_repeats=a.proposal_repeats,counts_note="summed per-pass counts before merged deduplication")
        write(folder/"graspnet_candidates.json",result);return result
    def observe(folder,valid,snap):
        clouds=folder/"clouds";clouds.mkdir(parents=True,exist_ok=True)
        rgbfolder=folder/"rgbd"
        if a.archive_mode in ("full","labeled") or a.spatial_state_collect:rgbfolder.mkdir(exist_ok=True)
        # No stale input files from incomplete previous attempts.
        for f in clouds.glob("env_*.npz"):f.unlink()
        for _ in range(4):sim.render()
        mn,mx=bounds(snap["pose"]);refs={};obs=[]
        for i,e in enumerate(envs):
            if not bool(valid[i]):continue
            prefix=f"/World/envs/env_{e:06d}/Object"
            pts=[];colors=[];scene=[];ref=None;viewdata={}
            # Grasp inference only needs wrist; preserve both in explicit archives.
            names=("wrist",) if a.success_ppo and a.archive_mode=="key" else ("wrist","external")
            for name in names:
                cam=cameras[e,name];cam.update(dt,force_recompute=True);d=cam.data
                rgb=d.output["rgb"][0].cpu().numpy()[:,:,:3]
                depth=d.output["distance_to_image_plane"][0].cpu().numpy().squeeze()
                seg=d.output["instance_id_segmentation_fast"][0].cpu().numpy().squeeze()
                info=d.info
                if isinstance(info,list):info=info[0]
                labels=info["instance_id_segmentation_fast"].get("idToLabels",{})
                if isinstance(labels,str):labels=json.loads(labels)
                ids=[int(k) for k,v in labels.items() if prefix in str(v)]
                K=d.intrinsic_matrices[0].cpu().numpy();pos=d.pos_w[0].cpu().numpy()
                R=matrix_from_quat(d.quat_w_ros[0]).cpu().numpy()
                h,w=depth.shape;u,v=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
                finite=np.isfinite(depth)&(depth>.03)&(depth<3.)
                safe=np.where(finite,depth,0)
                xyz=np.stack(((u-K[0,2])*safe/K[0,0],(v-K[1,2])*safe/K[1,1],safe),-1)
                world=xyz@R.T+pos
                mask=finite&np.isin(seg,ids);pc=world[mask];rgbpc=rgb[mask]
                alignment=float(((pc>=mn[i].cpu().numpy()-.025)&(pc<=mx[i].cpu().numpy()+.025)).all(1).mean()) if len(pc) else None
                if name=="wrist" and len(pc) and alignment>=.95:
                    pts.append(pc);colors.append(rgbpc)
                    ref=(pos,R)
                lw=world-o[i].cpu().numpy()
                crop=finite&(lw[:,:,0]>.10)&(lw[:,:,0]<1.20)&(np.abs(lw[:,:,1])<.46)&(lw[:,:,2]>-.02)&(lw[:,:,2]<.5)
                if name=="wrist":scene.append(world[crop][::2])
                meta=dict(points=len(pc),alignment=alignment,intrinsics=K.tolist(),position_local=(pos-o[i].cpu().numpy()).tolist(),rotation_ros=R.tolist())
                obs.append(dict(env=e,camera=name,**meta));viewdata[name]=meta
                if a.spatial_state_collect:
                    # Compact observation, before any candidate execution; no truth pose in model input.
                    rng=np.random.default_rng(a.seed+e*1009+(progress_context.get("round") or 0)*10007+(1 if name=="external" else 0))
                    ix=rng.choice(len(pc),a.visual_points,replace=len(pc)<a.visual_points) if len(pc) else np.empty(0,dtype=int)
                    context=lw[crop];cc=rgb[crop];ci=rng.choice(len(context),min(2048,len(context)),replace=False) if len(context) else np.empty(0,dtype=int)
                    np.savez_compressed(rgbfolder/f"env_{e:06d}_{name}.npz",target_points_local=(pc[ix]-o[i].cpu().numpy()).astype(np.float16),target_rgb=rgbpc[ix],scene_points_local=context[ci].astype(np.float16),scene_rgb=cc[ci],intrinsics=K,camera_position_local=pos-o[i].cpu().numpy(),camera_to_world_R=R,target_count=len(pc),target_alignment=alignment if alignment is not None else np.nan)
                if a.archive_mode in ("full","labeled"):
                    payload=dict(target_points_local=(pc-o[i].cpu().numpy()).astype(np.float32),target_rgb=rgbpc,
                                 intrinsics=K,camera_position_world=pos,camera_to_world_R=R)
                    if a.keep_rgbd:payload.update(rgb=rgb,depth_m=depth,segmentation=seg,target_mask=mask)
                    np.savez_compressed(rgbfolder/f"env_{e:06d}_{name}.npz",**payload)
            if ref is not None and sum(map(len,pts))>=128 and sum(map(len,scene))>=128 and not a.spatial_state_collect:
                pos,R=ref;refs[e]=ref
                saver=np.savez_compressed if a.archive_mode in ("full","labeled") else np.savez
                saver(clouds/f"env_{e:06d}.npz",target_camera=((np.concatenate(pts)-pos)@R).astype(np.float32),
                    target_rgb=np.concatenate(colors),scene_camera=((np.concatenate(scene)-pos)@R).astype(np.float32),
                    camera_position_world=pos,camera_to_world_R=R,object_pose_local=cpu(snap["pose"][i]-torch.cat((o[i],t([0.,0.,0.,0.])))),
                    joint_pos=cpu(snap["joints"][i]))
        write(folder/"observation.json",dict(views=obs,eligible=len(refs),grasp_input="wrist_only_rgbd",external_use="visual_archive_only",privileged_segmentation=True))
        return refs,obs
    def options_for(i,entry,ref,homeq,audit=None):
        pos,Rcam=ref;options=[]
        reject=dict(invalid_transform=0,approach_direction=0,finger_clearance=0,tcp_height=0)
        corrected=0
        def fail(reason):reject[reason]+=1
        for rank,g in enumerate(entry.get("candidates",[])):
            g=np.asarray(g);G=Rcam@g[4:13].reshape(3,3);d=G[:,0]
            R=G[:,[1,2,0]]@np.diag([-1.,-1.,1.]);p=pos+Rcam@g[13:16]+(g[3]-.0165)*d
            if not np.isfinite(p).all() or not np.isfinite(R).all() or abs(np.linalg.det(R)-1)>.01:
                fail("invalid_transform");continue
            z=float((finger.cpu().numpy()@R.T+p)[:,2].min())
            if d[2]>-a.min_down:fail("approach_direction");continue
            # Experimental bounded shallower grasp, along the original axis.
            # Keep the original 4 mm minimum and full trajectory checks.
            retreat=0.
            if a.success_ppo and z<.004 and d[2]<-.25:
                retreat=(.0045-z)/(-float(d[2]))
                if 0.<retreat<=.008:
                    p=p-retreat*d
                    z=float((finger.cpu().numpy()@R.T+p)[:,2].min())
                    corrected+=1
                else:retreat=0.
            if z<.004:fail("finger_clearance");continue
            if p[2]>.28:fail("tcp_height");continue
            Ralt=R@np.diag([-1.,-1.,1.]);now=matrix_from_quat(homeq).cpu().numpy()
            if np.trace(now.T@Ralt)>np.trace(now.T@R):R=Ralt
            options.append(dict(rank=rank+1,score=float(g[0]),width_m=float(g[1]),tcp=p.tolist(),rotation=R.tolist(),approach=d.tolist(),finger_clearance_m=z,approach_retraction_m=retreat))
        options.sort(key=lambda b:(-b["approach"][2] if a.candidate_policy=="vertical" else b["score"],b["score"]),reverse=True)
        if audit is not None:audit.update(input_count=len(entry.get("candidates",[])),rejected_first_reason=reject,eligible_before_top_k=len(options),clearance_corrected=corrected,returned_count=min(len(options),a.grasp_preflight if a.success_ppo else a.top_k))
        return options[:a.grasp_preflight if a.success_ppo else a.top_k]
    def evaluate_once(folder,valid,kind,parent_ids,seed,settle_report,regression_candidate=None,manual_candidates=None):
        folder.mkdir(parents=True,exist_ok=True)
        progress_context["batch"]=folder.name
        progress("observe",stable_worlds=int(valid.sum()))
        write(folder/"settling.json",settle_report)
        if not bool((~valid|torch.tensor(settle_report["accepted"],device=device,dtype=torch.bool)).all()):raise RuntimeError("Unsettled state reached grasp evaluator")
        case.mark("stable: capture wrist RGB-D" if a.success_ppo and a.archive_mode=="key" else "stable: capture wrist and external RGB-D")
        snap=snapshot();refs,obs=observe(folder,valid,snap)
        case.mark("mesh candidates" if a.spatial_state_collect else "recorded candidate replay" if regression_candidate is not None else "GraspNet wrist-only inference")
        progress("mesh_candidates" if a.spatial_state_collect else "recorded_candidate_replay" if regression_candidate is not None else "graspnet_inference",wrist_eligible=len(refs))
        infer_start=time.monotonic()
        prediction=(dict(provider=dict(mode="manual_fixture_geometry_only" if manual_candidates is not None else "recorded_candidate_replay_only"),results=[]) if regression_candidate is not None or manual_candidates is not None
                    else predict_ensemble(folder,seed) if refs else dict(provider=None,results=[]))
        progress("mesh_candidates_ready" if a.spatial_state_collect else "graspnet_complete",inference_seconds=round(time.monotonic()-infer_start,2))
        geometry={};local_geometry={}
        if upgrade:
            from ral_grasp_geometry import topdown_candidates
            for i,e in enumerate(envs):
                if e not in refs:continue
                with np.load(folder/"clouds"/f"env_{e:06d}.npz") as z:
                    geometry[e]=topdown_candidates(z["target_camera"],z["scene_camera"],z["camera_position_world"],z["camera_to_world_R"],float(o[i,2]))
                    if local_upgrade:
                        from ral_grasp_geometry import local_topdown_candidates
                        local_geometry[e]=local_topdown_candidates(z["target_camera"],z["scene_camera"],z["camera_position_world"],z["camera_to_world_R"],float(o[i,2]))
            write(folder/"geometry_proposals.json",dict(options={str(e):v for e,v in geometry.items()},source="wrist_only_visible_points",local_options={str(e):v for e,v in local_geometry.items()}))
        # Only temporary inference inputs created by this call are removed.
        if a.archive_mode=="key":
            for f in (folder/"clouds").glob("env_*.npz"):f.unlink()
        pred={b["env"]:b for b in prediction["results"]}
        tcp,homeq,_=ctl.tcp_pose();homeq=homeq.clone()
        options=[];trials=[[] for _ in range(n)];wins=[None]*n;pose_filter_audit={}
        for i,e in enumerate(envs):
            audit={};pose_filter_audit[str(e)]=audit
            learned=options_for(i,pred.get(e,{}),refs[e],homeq[i],audit) if e in refs else []
            if upgrade:
                from ral_grasp_geometry import diverse_pool
                for b in learned:b["proposal_source"]="graspnet"
                geom=geometry.get(e,[])
                if local_upgrade:
                    loc=local_geometry.get(e,[])
                    # Preserve the successful V4 first choice; give local search
                    # priority after failure, or when global geometry is absent.
                    geom=(loc+geom) if previous_candidates.get(e) or not geom else geom[:1]+loc+geom[1:]
                    audit["local_geometry_count"]=len(loc)
                options.append(diverse_pool(learned,geom,a.grasp_preflight,previous_candidates.get(e,[])))
                audit.update(geometry_count=len(geometry.get(e,[])),mixed_pool=len(options[-1]))
            else:options.append(learned)
        if manual_candidates is not None:
            options=[manual_candidates[i] if bool(valid[i]) else [] for i in range(n)]
        if regression_candidate is not None:
            if n!=1:raise RuntimeError("Regression must use exactly one world")
            recorded=regression_candidate if isinstance(regression_candidate,list) else [regression_candidate]
            options=[recorded] if bool(valid[0]) else [[]]
        if a.success_ppo:
            # Search candidate ranks without moving the robot or resetting the object.
            # The selected candidate is still subject to full physical path checks.
            from ral_isaac_tensor_executor import TensorExecutor
            exe=TensorExecutor(robot,ctl,joint_ik,o,physics,dt)
            chosen=[[] for _ in range(n)]
            pool=options
            checks=[[] for _ in range(n)]
            for rank in range(max((len(v) for v in pool),default=0)):
                active=torch.tensor([bool(valid[i]) and not chosen[i] and rank<len(pool[i]) for i in range(n)],device=device)
                if not bool(active.any()):break
                gp,gq,_=ctl.tcp_pose();gp=gp.clone();gq=gq.clone()
                direction=torch.zeros_like(gp);direction[:,2]=-1.
                indices=torch.where(active)[0].cpu().tolist()
                for i in indices:
                    b=pool[i][rank];gp[i]=t(b["tcp"]);gq[i]=quat_from_matrix(t(b["rotation"]));direction[i]=t(b["approach"])
                q,ok,flipped=exe.choose_grasp_orientation(gp,gq,direction,active)
                for i in indices:
                    b=pool[i][rank];checks[i].append(dict(rank=b["rank"],score=b["score"],accepted=bool(ok[i])))
                    if bool(ok[i]):
                        b=dict(b,rotation=cpu(matrix_from_quat(q[i])),preflight_selected=True,preflight_symmetry_flipped=bool(flipped[i]))
                        chosen[i]=[b]
            for i,e in enumerate(envs):
                pose_filter_audit[str(e)].update(preflight_checks=checks[i],preflight_selected=len(chosen[i]),preflight_pool=len(pool[i]),returned_count=len(chosen[i]))
            options=chosen
        write(folder/"eligible_candidates.json",dict(options={str(e):v for e,v in zip(envs,options)},top_k=a.top_k,regression_only=regression_candidate is not None,pose_filter_audit=pose_filter_audit))
        for k in range(max((len(x) for x in options),default=0)):
            want=torch.tensor([bool(valid[i]) and wins[i] is None and k<len(options[i]) for i in range(n)],device=device)
            if not bool(want.any()):break
            progress("candidate_restore",candidate=k+1,max_candidates=a.top_k,worlds=int(want.sum()),positive_so_far=sum(w is not None for w in wins))
            candidate_start=time.monotonic()
            case.mark(f"candidate {k+1}: live state" if a.success_ppo else f"candidate {k+1}: restore initial state")
            if a.success_ppo and k==0:
                # The single live candidate starts from the current physical state.
                replay=want.clone();dp=torch.zeros(n,device=device);dr=dp.clone();replay_settle=settle_report
            else:
                replay,dp,dr,replay_settle=restore(snap,want)
            case.mark(f"candidate {k+1}: physical execution")
            live=want&replay
            gp,gq,_=ctl.tcp_pose();gp=gp.clone();gq=gq.clone()
            direction=torch.zeros_like(gp);direction[:,2]=-1.
            geometry_ok=want.clone()
            for i in torch.where(want)[0].cpu().tolist():
                b=options[i][k]
                # Cached candidates remain object-local across matched resets.
                if "conflict_local_tcp" in b:
                    current=world_pose()[i]
                    rot=matrix_from_quat(current[3:7])
                    pts=t(b["conflict_sweep_vertices"])@rot.T+current[:3]
                    margin=float(pts[:,2].amin()-o[i,2])
                    b["restore_proxy_clearance_m"]=margin
                    geometry_ok[i]=margin>=float(b["conflict_clearance_m"])
                    b["tcp"]=cpu(rot@t(b["conflict_local_tcp"])+current[:3])
                    b["rotation"]=cpu(rot@t(b["conflict_local_rotation"]))
                    b["approach"]=[row[2] for row in b["rotation"]]
                gp[i]=t(b["tcp"]);gq[i]=quat_from_matrix(t(b["rotation"]));direction[i]=t(b["approach"])
            live&=geometry_ok
            stages=[]
            preflight=live.clone()
            if a.tensor_executor:
                from ral_isaac_tensor_executor import TensorExecutor
                exe=TensorExecutor(robot,ctl,joint_ik,o,physics,dt)
                gq,preflight,flipped=exe.choose_grasp_orientation(gp,gq,direction,live)
                for i in torch.where(want)[0].cpu().tolist():
                    options[i][k]["rotation"]=cpu(matrix_from_quat(gq[i]))
                    options[i][k]["symmetry_flipped"]=bool(flipped[i])
                    options[i][k]["endpoint_preflight"]=bool(preflight[i])
                live&=preflight
            before=world_pose()
            live,d=grasp_phase("pregrasp",gp-.10*direction,gq,live,100);stages.append(d)
            pre_ok=live.clone()
            live,d=grasp_phase("approach",gp,gq,live,80);stages.append(d)
            approach_ok=live.clone()
            moved=(world_pose()[:,:3]-before[:,:3]).norm(dim=1)
            live&=moved<=.025
            close_ok=torch.zeros_like(live);lift_ok=torch.zeros_like(live);run=torch.zeros(n,dtype=torch.long,device=device)
            close_f=torch.zeros((n,2),device=device)
            close_gap=torch.zeros(n,device=device);close_shift=torch.zeros(n,device=device)
            peak_lift=torch.zeros(n,device=device);hold_force=torch.zeros((n,2),device=device)
            max_slip=torch.zeros(n,device=device)
            if bool(live.any()):
                case.mark(f"candidate {k+1}: close fingers")
                for j in range(160):
                    jaw(.04*max(0.,1.-(j+1)/80.),live);physics()
                close_f=forces(live)
                close_gap=robot.data.joint_pos[:,ctl.jaw_ids].sum(1).clone()
                close_shift=(world_pose()[:,:3]-before[:,:3]).norm(dim=1)
                live&=(close_f>.1).all(1);close_ok=live.clone()
                # No additional force threshold or relaxed success gate in V4.
                if bool(live.any()):
                    lift=gp.clone();lift[:,2]+=.10
                    live,d=grasp_phase("lift",lift,gq,live,90);stages.append(d);lift_ok=live.clone()
                    case.mark(f"candidate {k+1}: physical hold")
                    rel0=None
                    peak_lift=torch.maximum(peak_lift,world_pose()[:,2]-before[:,2])
                    for j in range(80):
                        physics();p,q,_=ctl.tcp_pose();x=world_pose()
                        from ral_isaac_sr5_control import quat_inv
                        rel=quat_apply(quat_inv(q),x[:,:3]-p)
                        if rel0 is None:rel0=rel.clone()
                        hold_force=forces(live);slip=(rel-rel0).norm(dim=1)
                        peak_lift=torch.maximum(peak_lift,x[:,2]-before[:,2]);max_slip=torch.maximum(max_slip,slip)
                        good=live&(x[:,2]-before[:,2]>=.06)&(slip<.012)&(hold_force>.1).all(1)
                        run=torch.where(good,run+1,torch.zeros_like(run))
            final=world_pose();success=live&(run>=40)
            for i in torch.where(want)[0].cpu().tolist():
                status=("RESET_MISMATCH" if not bool(replay[i]) else "PROXY_TABLE_CLEARANCE_LOST" if not bool(geometry_ok[i]) else "PLAN_REJECTED_PREGRASP" if a.tensor_executor and (not bool(preflight[i]) or not stages[0].get("plan_success",[False]*n)[i]) else "TRACKING_FAILED_PREGRASP" if not bool(pre_ok[i]) else
                    "TRACKING_FAILED_APPROACH" if not bool(approach_ok[i]) else "APPROACH_DISPLACED" if float(moved[i])>.025 else
                    "NO_BILATERAL_CONTACT" if not bool(close_ok[i]) else "TRACKING_FAILED_LIFT" if not bool(lift_ok[i]) else
                    "PHYSICAL_GRASP_SUCCESS" if bool(success[i]) else "LIFT_OR_HOLD_FAILED")
                rec=dict(candidate=options[i][k],status=status,physical_success=bool(success[i]),reset_position_error_m=float(dp[i]),
                    reset_rotation_error_rad=float(dr[i]),approach_displacement_m=float(moved[i]),close_forces_n=cpu(close_f[i]),
                    lift_m=float(final[i,2]-before[i,2]),hold_steps=int(run[i]),
                    jaw_gap_after_close_m=float(close_gap[i]),object_shift_during_close_m=float(close_shift[i]),
                    peak_lift_after_motion_m=float(peak_lift[i]),last_hold_forces_n=cpu(hold_force[i]),max_hold_relative_slip_m=float(max_slip[i]))
                if a.cartesian_plan:
                    rec["phase_plan_results"]={d["phase"]:bool(d.get("plan_success",[False]*n)[i]) for d in stages}
                    rec["phase_execution_results"]={d["phase"]:bool(d["success"][i]) for d in stages}
                trials[i].append(rec)
                if upgrade:previous_candidates.setdefault(envs[i],[]).append(rec["candidate"])
                if status!="RESET_MISMATCH":stats["candidate_attempts"]+=1
                if bool(success[i]):wins[i]=rec
            write(folder/f"trial_{k:02d}.json",dict(stages=stages,replay_settling=replay_settle,trials={str(e):trials[i][-1] for i,e in enumerate(envs) if bool(want[i])}))
            progress("candidate_complete",candidate=k+1,seconds=round(time.monotonic()-candidate_start,2),positive_so_far=sum(w is not None for w in wins))
            if a.first_positive and any(w is not None for w in wins):break
        states=[]
        for i,e in enumerate(envs):
            if not bool(valid[i]):continue
            batch_id=folder.parent.name+"/"+folder.name if folder.name.startswith("live_retry_") else folder.name
            sid=f"{rows[i]['object_id']}:{a.out.parent.name}:{a.out.name}:{a.seed}:{batch_id}:env_{e:06d}"
            physical_fail={"APPROACH_DISPLACED","NO_BILATERAL_CONTACT","LIFT_OR_HOLD_FAILED"}
            if wins[i] is not None:label="POSITIVE"
            elif len(trials[i])>=a.min_hard_attempts and len(trials[i])==len(options[i]) and all(b["status"] in physical_fail for b in trials[i]):label="HARD_BOUNDED"
            elif regression_candidate is not None:label="UNKNOWN_EXECUTION_OR_BUDGET"
            elif e not in refs:label="UNKNOWN_OBSERVATION"
            elif pred.get(e,{}).get("status")!="PREDICTED":label="UNKNOWN_INFERENCE"
            elif not options[i]:label="NO_ELIGIBLE_CANDIDATE"
            else:label="UNKNOWN_EXECUTION_OR_BUDGET"
            lp=snap["pose"][i].clone();lp[:3]-=o[i]
            win=wins[i]
            # Explicitly local TCP for cross-environment replay.
            grasp=None
            if win:
                grasp=dict(win["candidate"]);grasp["tcp_local"]=(np.array(grasp["tcp"])-o[i].cpu().numpy()).tolist()
            retain=a.archive_mode=="full" or (a.archive_mode=="labeled" and label in ("POSITIVE","HARD_BOUNDED"))
            if a.archive_mode=="labeled" and not retain:
                (folder/"clouds"/f"env_{e:06d}.npz").unlink(missing_ok=True)
                for name in ("external","wrist"):(folder/"rgbd"/f"env_{e:06d}_{name}.npz").unlink(missing_ok=True)
            states.append(dict(state_id=sid,object_id=rows[i]["object_id"],asset_sha256=rows[i]["source_sha256"],
                source=kind,parent_state_id=parent_ids[i],env=e,label=label,pose_local=cpu(lp),joint_pos=cpu(snap["joints"][i]),
                object_velocity=cpu(snap["vel"][i]),joint_velocity=cpu(snap["jvel"][i]),
                settling=dict(continuous_steps=settle_report["continuous_steps"][i],continuous_seconds=settle_report["continuous_steps"][i]*dt,
                    peak_linear_mps=settle_report["peak_linear_mps"][i],peak_angular_radps=settle_report["peak_angular_radps"][i],
                    peak_position_drift_m=settle_report["peak_position_drift_m"][i],peak_rotation_drift_rad=settle_report["peak_rotation_drift_rad"][i]),
                successful_grasp=grasp,physical_success=bool(win),success_evidence=win,
                trials=trials[i],eligible_count=len(options[i]),graspnet_counts=pred.get(e,{}).get("counts"),
                archive_mode=a.archive_mode,graspnet_seed=seed,grasp_controller=a.grasp_controller,
                observation=[v for v in obs if v["env"]==e],
                cloud=str((folder/"clouds"/f"env_{e:06d}.npz").relative_to(a.out)) if e in refs and retain else None,
                views={name:str((folder/"rgbd"/f"env_{e:06d}_{name}.npz").relative_to(a.out)) for name in ("external","wrist")} if retain and any(v["env"]==e for v in obs) else {},
                formal_ready=False))
        write(folder/"states.json",dict(states=states,provider=prediction["provider"],archive_mode=a.archive_mode))
        case.mark("grasp evaluation complete")
        print("RAL_BANK_BATCH",folder.name,"positive",sum(b["label"]=="POSITIVE" for b in states),"hard",sum(b["label"]=="HARD_BOUNDED" for b in states),"states",len(states),flush=True)
        return states,snap
    def evaluate(folder,valid,kind,parent_ids,seed,settle_report,regression_candidate=None,manual_candidates=None):
        previous_candidates.clear()
        first,snap=evaluate_once(folder,valid,kind,parent_ids,seed,settle_report,regression_candidate,manual_candidates)
        if not a.success_ppo:return first,snap
        # Keep initial pose labels untouched. Episode-level success may occur
        # after a failed grasp has physically changed the object pose.
        by={r["env"]:r for r in first}
        for r in first:
            r["episode_physical_success"]=r["physical_success"]
            r["episode_known"]=r["label"] in ("POSITIVE","HARD_BOUNDED","NO_ELIGIBLE_CANDIDATE")
            r["episode_task_observed"]=r["episode_known"] or (a.online and r["label"]=="UNKNOWN_EXECUTION_OR_BUDGET" and bool(r["trials"]))
            r["episode_grasp_attempts"]=[dict(state_id=r["state_id"],label=r["label"],physical_success=r["physical_success"],trials=r["trials"])]
        for attempt in range(1,a.live_grasp_attempts):
            # Retry only if the last attempt had a physical failure or no
            # candidate, never train on execution/sensor errors as task failures.
            retry=torch.tensor([e in by and not by[e]["episode_physical_success"] and (by[e]["episode_task_observed"] if a.online else by[e]["episode_known"]) for e in envs],device=device)
            if not bool(retry.any()):break
            sub=folder/f"live_retry_{attempt:02d}";sub.mkdir(parents=True,exist_ok=True)
            # Release and return to the calibrated observation pose. All objects
            # continue under physics; no reset/restore is called here.
            jaw(.04)
            for _ in range(80):physics()
            p,q,_=ctl.tcp_pose();ret=p.clone();ret[:,2]=torch.maximum(ret[:,2],torch.full_like(ret[:,2],.29))
            live,z=grasp_phase("retry_retreat",ret,q.clone(),retry,75)
            live,z2=grasp_phase("ppo_home",home_p,down,live,100)
            settled,report=wait_settled(live)
            write(sub/"recovery.json",dict(stages=[z,z2],settling=report,requested=cpu(retry),accepted=cpu(settled)))
            for i,e in enumerate(envs):
                if bool(retry[i]) and not bool(settled[i]):
                    by[e]["episode_known"]=False
                    by[e]["episode_grasp_attempts"].append(dict(label="UNKNOWN_RECOVERY",physical_success=False,trials=[]))
            if not bool(settled.any()):break
            children,_=evaluate_once(sub,settled,kind,[by[e]["state_id"] if e in by else None for e in envs],seed+7919*attempt,report)
            for r in children:
                base=by[r["env"]];base["episode_physical_success"]=bool(r["physical_success"])
                base["episode_known"]=r["label"] in ("POSITIVE","HARD_BOUNDED","NO_ELIGIBLE_CANDIDATE")
                base["episode_task_observed"]=base["episode_known"] or (a.online and r["label"]=="UNKNOWN_EXECUTION_OR_BUDGET" and bool(r["trials"]))
                base["episode_grasp_attempts"].append(dict(state_id=r["state_id"],label=r["label"],physical_success=r["physical_success"],pose_local=r["pose_local"],trials=r["trials"]))
        print("RAL_LIVE_GRASP_EPISODES",folder.name,"success",sum(r["episode_physical_success"] for r in first),"known",sum(r["episode_known"] for r in first),"total",len(first),flush=True)
        write(folder/"episode_grasp_results.json",dict(attempt_budget=a.live_grasp_attempts,records=[dict(env=r["env"],object_id=r["object_id"],episode_physical_success=r["episode_physical_success"],episode_known=r["episode_known"],episode_task_observed=r["episode_task_observed"],attempts=r["episode_grasp_attempts"]) for r in first]))
        return first,snap
    def perturb(parent_snap,parents,folder,rng,capture_before=False,fixed_actions=None):
        requested=torch.tensor([p is not None for p in parents],device=device)
        valid,replay_p,replay_r,replay_settle=restore(parent_snap,requested)
        mask=requested&valid
        p0=world_pose();lo,hi=bounds(p0);center=(lo+hi)*.5
        if capture_before:
            observe(folder/"before",mask,snapshot())
        theta=t(rng.uniform(-math.pi,math.pi,n));d=torch.stack((theta.cos(),theta.sin(),torch.zeros_like(theta)),1)
        radius=((hi-lo)[:,:2]*.5*d[:,:2].abs()).sum(1)
        near=center-d*(radius+.065)[:,None]
        near[:,2]=torch.maximum(lo[:,2]+(hi[:,2]-lo[:,2])*t(rng.uniform(.45,.85,n)),torch.full_like(radius,.045))
        high=near.clone();high[:,2]=torch.maximum(hi[:,2]+.12,torch.full_like(radius,.25))
        end=near+d*(radius*2+t(rng.uniform(.07,.14,n)))[:,None]
        # Tangential component and contact height vary; outcome is measured,
        # never claimed to be a flip from the command name.
        tang=torch.stack((-d[:,1],d[:,0],torch.zeros_like(radius)),1)
        end+=tang*t(rng.uniform(-.03,.03,n))[:,None]
        if fixed_actions is not None:
            commands=t(fixed_actions).reshape(n,2,3)
            near=commands[:,0]+o;end=commands[:,1]+o
            d=end-near;d=d/d.norm(dim=1,keepdim=True).clamp_min(1e-8)
            high=near.clone();high[:,2]=torch.maximum(hi[:,2]+.12,torch.full_like(radius,.25))
        trace=[];stages=[]
        def move(name,p,q,live,waypoints):
            if capture_before and a.grasp_controller=="joint":return joint_grasp_phase(name,p,q,live,trace)
            return phase(name,p,q,live,waypoints,trace)
        jaw(0.,mask)
        for _ in range(80):physics()
        mask,z=move("perturb_high",high,down,mask,90);stages.append(z)
        mask,z=move("perturb_precontact",near,down,mask,75);stages.append(z)
        contact_peak=t(z["peak_sampled_target_contact_n"])
        # Short Cartesian subgoals limit deviation of joint-space sweep.
        for k in range(1,5 if capture_before else 2):
            goal=near+(end-near)*(k/(4 if capture_before else 1))
            mask,z=move("perturb_sweep",goal,down,mask,110);stages.append(z)
            contact_peak=torch.maximum(contact_peak,t(z["peak_sampled_target_contact_n"]))
        p,q,_=ctl.tcp_pose();ret=p.clone();ret[:,2]=torch.maximum(p[:,2],torch.full_like(radius,.29))
        mask,z=move("perturb_retreat",ret,q.clone(),mask,75);stages.append(z)
        mask,z=move("return_observe_home",home_p,down,mask,100);stages.append(z)
        jaw(.04)
        settled,settle_report=wait_settled(mask)
        p1=world_pose();shift=(p1[:,:3]-p0[:,:3]).norm(dim=1);rot=orientation_error(p1[:,3:7],p0[:,3:7]).norm(dim=1)
        ok=settled&(contact_peak>.1)&((shift>.015)|(rot>.12))
        write(folder/"physical_transition_trace.json",dict(stages=stages,samples=trace,replay_settling=replay_settle,post_perturbation_settling=settle_report,replay_position_error_m=cpu(replay_p),replay_rotation_error_rad=cpu(replay_r),
            direction=cpu(d),sampled_target_contact_peak_n=cpu(contact_peak),start_tcp_local=cpu(near-o),end_tcp_local=cpu(end-o),shift_m=cpu(shift),rotation_rad=cpu(rot),accepted=cpu(ok),parent_restored=cpu(valid),motion_completed=cpu(mask),settled=cpu(settled),
            object_pose_w_before=cpu(p0),object_pose_w_after=cpu(p1)))
        return ok,shift,rot,settle_report
    def random_perturb(snap,parents,folder,rng,xy_jitter=.035,min_support_deg=0.):
        requested=torch.tensor([p is not None for p in parents],device=device)
        # A randomized pose reset is an initialization distribution, NOT a
        # physical reverse trajectory. Preserve parent provenance only.
        q=t(rng.normal(size=(n,4)));q=q/q.norm(dim=1,keepdim=True)
        p=snap["pose"][:,:3].clone()
        p[:,:2]+=t(rng.uniform(-xy_jitter,xy_jitter,(n,2)))
        x=quat_apply(q[:,None].expand(-1,8,-1),corners)
        p[:,2]=.08-x[:,:,2].amin(1)
        initial=torch.cat((p,q),1)
        reset(initial,settle=80);settled,report=wait_settled(requested)
        after=world_pose()
        shift=(after[:,:3]-snap["pose"][:,:3]).norm(dim=1)
        rot=orientation_error(after[:,3:7],snap["pose"][:,3:7]).norm(dim=1)
        from ral_isaac_sr5_control import quat_inv
        up=torch.zeros_like(p);up[:,2]=1.
        g0=quat_apply(quat_inv(snap["pose"][:,3:7]),up)
        g1=quat_apply(quat_inv(after[:,3:7]),up)
        support_change=torch.acos((g0*g1).sum(1).clamp(-1.,1.))*180./math.pi
        accepted=settled&(rot>.12)&(support_change>=min_support_deg)
        write(folder/"random_pose_reset.json",dict(physical_transition=False,requested=cpu(requested),accepted=cpu(accepted),support_change_deg=cpu(support_change),xy_jitter_m=xy_jitter,min_support_change_deg=min_support_deg,
              parent_pose=cpu(snap["pose"]),reset_pose=cpu(initial),settled_pose=cpu(after),settling=report))
        return accepted,shift,rot,report
    def experience_collect():
        source=a.experience_bank.resolve()
        src_cfg=read(source/"campaign_config.json")
        keys=("manifest_sha256","contract_sha256","top_k","min_hard_attempts","min_down","jaw_effort","width","height","grasp_input","candidate_policy","grasp_controller","robot_dynamics","graspnet_collision_thresh","settle_window_s","settle_timeout_s","settle_linear_mps","settle_angular_radps","settle_position_m","settle_angle_deg")
        mismatch=[k for k in keys if src_cfg.get(k)!=config.get(k)]
        if mismatch:raise ValueError("Experience source protocol mismatch: "+str(mismatch))
        bank={"POSITIVE":{},"HARD_BOUNDED":{}}
        def add(b):
            if b["label"] not in bank:return
            if b["label"]=="POSITIVE" and not b.get("physical_success"):raise ValueError("Invalid positive")
            if b["label"]=="HARD_BOUNDED":
                trials=b.get("trials",[])
                if len(trials)<a.min_hard_attempts or len(trials)!=b["eligible_count"] or any(x["status"] not in ("APPROACH_DISPLACED","NO_BILATERAL_CONTACT","LIFT_OR_HOLD_FAILED") for x in trials):raise ValueError("Invalid hard state")
            same=[row for row in rows if row["object_id"]==b["object_id"]]
            if not same:return
            if any(row["source_sha256"]!=b["asset_sha256"] for row in same):raise ValueError("Source asset mismatch")
            bank[b["label"]].setdefault(b["object_id"],[]).append(b)
        for fn in ("positive_bank.json","hard_state_bank.json"):
            for b in read(source/fn)["records"]:add(b)
        if a.hard_audit_repeats:
            from collections import Counter,defaultdict
            # Freeze the original hard bank; never promote trial children to new audit parents.
            pool=bank["HARD_BOUNDED"]
            slots=defaultdict(list)
            for i,row in enumerate(rows):slots[row["object_id"]].append(i)
            batches=max((math.ceil(len(pool.get(oid,[]))/len(indices)) for oid,indices in slots.items()),default=0)
            total=batches*a.hard_audit_repeats
            if not total or total>a.rounds:raise ValueError(f"Hard audit requires {total} rounds; configured {a.rounds}")
            def audit_summary():
                attempts=defaultdict(list)
                for f in sorted(done_dir.glob("round_*.json")):
                    for x in read(f)["hard_audit_attempts"]:attempts[x["parent_state_id"]].append(x)
                results=[]
                for oid,indices in slots.items():
                    for b in pool.get(oid,[]):
                        aa=attempts[b["state_id"]];c=Counter(x["label"] for x in aa)
                        if c["POSITIVE"]:status="DIRECT_REGRASP_SUCCESS"
                        elif len(aa)<a.hard_audit_repeats:status="PENDING"
                        elif c["HARD_BOUNDED"]==a.hard_audit_repeats:status="REPEATED_PHYSICAL_HARD"
                        elif c["NO_ELIGIBLE_CANDIDATE"]==a.hard_audit_repeats:status="REPEATED_NO_CANDIDATE"
                        else:status="UNRESOLVED"
                        results.append(dict(parent_state_id=b["state_id"],object_id=oid,status=status,attempt_counts=dict(c),attempts=aa))
                counts=Counter(x["status"] for x in results)
                by_object=defaultdict(Counter)
                for x in results:by_object[x["object_id"]][x["status"]]+=1
                report=dict(status="COMPLETE" if len(list(done_dir.glob("round_*.json")))>=total else "RUNNING",formal_ready=False,
                    rounds_completed=len(list(done_dir.glob("round_*.json"))),planned_rounds=total,repeats=a.hard_audit_repeats,
                    original_states=len(results),attempts_completed=sum(len(x["attempts"]) for x in results),
                    counts=dict(counts),by_object=by_object,results=results,
                    note="Repeated physical hard is bounded by the current candidate generator, controller, viewpoint and test budget; not proof of intrinsic ungraspability.")
                write(a.out/"hard_audit_summary.json",report)
                print("RAL_HARD_AUDIT",json.dumps({k:v for k,v in report.items() if k!="results"}),flush=True)
            for r in range(total):
                commit=done_dir/f"round_{r:07d}.json"
                if commit.exists():continue
                start=time.time();batch=r//a.hard_audit_repeats
                repeat=r%a.hard_audit_repeats
                selected=[None]*n
                for oid,indices in slots.items():
                    group=pool.get(oid,[])
                    for j,i in enumerate(indices):
                        k=batch*len(indices)+j
                        if k<len(group):selected[i]=group[k]
                parents=[b["state_id"] if b else None for b in selected]
                requested=torch.tensor([b is not None for b in selected],device=device)
                snap=snapshot()
                for i,b in enumerate(selected):
                    if b is None:continue
                    p=t(b["pose_local"]);p[:3]+=o[i]
                    snap["pose"][i]=p;snap["joints"][i]=t(b["joint_pos"])
                folder=a.out/"batches"/f"hard_audit_{r:07d}";folder.mkdir(parents=True,exist_ok=True)
                progress_context.update(round=r,batch=folder.name)
                progress("hard_revalidation",requested=int(requested.sum()),repeat=repeat+1,repeats=a.hard_audit_repeats)
                valid,dp,dr,settle=restore(snap,requested)
                seed=a.seed+10007*r
                states,_=evaluate(folder,valid,"hard_audit_direct",parents,seed,settle)
                case.close(states)
                by={b["env"]:b for b in states}
                attempts=[]
                for i,b in enumerate(selected):
                    if b is None:continue
                    child=by.get(envs[i])
                    attempts.append(dict(parent_state_id=b["state_id"],object_id=b["object_id"],repeat=repeat,seed=seed,
                        label=child["label"] if child else "RESET_MISMATCH",child_state_id=child["state_id"] if child else None,
                        restore_position_error_m=float(dp[i]),restore_rotation_error_rad=float(dr[i]),eligible_count=child["eligible_count"] if child else 0))
                write(commit,dict(round=r,states=states,transitions=[],hard_audit_attempts=attempts,random_requested=0,stable_random=0,wall_seconds=time.time()-start))
                audit_summary()
            aggregate();audit_summary();return 0
        for f in sorted(done_dir.glob("round_*.json")):
            for b in read(f)["states"]:add(b)
        if a.experience_audit is not None:
            from collections import Counter
            if len({row["object_id"] for row in rows})!=1:raise ValueError("Audit requires one distinct object")
            oid=rows[0]["object_id"]
            lookup={b["state_id"]:b for b in bank["HARD_BOUNDED"].get(oid,[])}
            refs=[tr for tr in read(a.experience_audit)["records"] if tr.get("kind")=="physical_interaction" and tr.get("accepted") and tr.get("child_label")=="POSITIVE" and tr.get("parent_state_id") in lookup and tr.get("object_id")==oid]
            if not refs:raise ValueError("No compatible recorded successful sweep")
            for tr in refs:
                if tr.get("action_definition")!="closed_jaw_sweep_local_start_xyz_end_xyz" or np.asarray(tr["action"]).shape!=(6,) or not np.isfinite(tr["action"]).all():raise ValueError("Invalid recorded action")
            def audit_report():
                pairs=[x for f in sorted(done_dir.glob("round_*.json")) for x in read(f)["pairs"]]
                cross=Counter((p["direct_label"],p["after_label"]) for p in pairs)
                write(a.out/"paired_audit_summary.json",dict(status="COMPLETE" if len(list(done_dir.glob("round_*.json")))>=a.rounds else "RUNNING",formal_ready=False,
                    planned_pairs=a.rounds*n,completed_pairs=len(pairs),distinct_source_parents=len({p["parent_state_id"] for p in pairs}),
                    direct_positive=sum(p["direct_label"]=="POSITIVE" for p in pairs),after_positive=sum(p["after_label"]=="POSITIVE" for p in pairs),
                    matched_verified_recovery=sum(p["direct_label"]=="HARD_BOUNDED" and p["after_label"]=="POSITIVE" for p in pairs),
                    pipeline_failure_to_success=sum(p["direct_label"]=="NO_ELIGIBLE_CANDIDATE" and p["after_label"]=="POSITIVE" for p in pairs),
                    cross_counts={str(k[0])+" -> "+str(k[1]):v for k,v in cross.items()},pairs=pairs,
                    note="Development matched reset branches, same inference seed per env; not independent end-to-end continuous-policy evaluation"))
                print("RAL_PAIRED_AUDIT",json.dumps(dict(completed_pairs=len(pairs),counts={str(k):v for k,v in cross.items()})),flush=True)
            for r in range(a.rounds):
                commit=done_dir/f"round_{r:07d}.json"
                if commit.exists():continue
                start=time.time();rng=np.random.default_rng(a.seed+10007*r)
                selected=[refs[(r*n+i)%len(refs)] for i in range(n)]
                records=[lookup[tr["parent_state_id"]] for tr in selected]
                parents=[b["state_id"] for b in records]
                snap=snapshot()
                for i,b in enumerate(records):
                    p=t(b["pose_local"]);p[:3]+=o[i]
                    snap["pose"][i]=p;snap["joints"][i]=t(b["joint_pos"])
                seed=a.seed+10007*r
                root=a.out/"batches"/f"audit_{r:07d}";root.mkdir(parents=True,exist_ok=True)
                progress_context.update(round=r,batch=root.name)
                direct=root/f"direct_{r:07d}";direct.mkdir(exist_ok=True)
                if case.enabled and r<a.case_rounds:case.start("audit_direct_"+str(r),envs)
                valid,dp,dr,settle=restore(snap,allmask)
                dstate,_=evaluate(direct,valid,"audit_direct",parents,seed,settle)
                case.close(dstate)
                physical=root/f"interaction_{r:07d}";physical.mkdir(exist_ok=True)
                if case.enabled and r<a.case_rounds:case.start("audit_interaction_"+str(r),envs)
                ok,shift,rot,settle=perturb(snap,parents,physical,rng,capture_before=True,fixed_actions=[tr["action"] for tr in selected])
                pstate,_=evaluate(physical,ok,"audit_interaction",parents,seed,settle)
                case.close(pstate)
                by_d={b["env"]:b for b in dstate};by_p={b["env"]:b for b in pstate}
                pairs=[]
                for i,b in enumerate(records):
                    before=by_d.get(envs[i]);after=by_p.get(envs[i])
                    pairs.append(dict(round=r,env=envs[i],parent_state_id=b["state_id"],recorded_child_state_id=selected[i]["child_state_id"],
                        graspnet_seed=seed,direct_label=before["label"] if before else "RESET_MISMATCH",after_label=after["label"] if after else "INTERACTION_NOT_ACCEPTED",
                        direct_state_id=before["state_id"] if before else None,after_state_id=after["state_id"] if after else None,
                        action=selected[i]["action"],shift_m=float(shift[i]),rotation_rad=float(rot[i]),interaction_accepted=bool(ok[i])))
                write(commit,dict(round=r,states=dstate+pstate,transitions=[],pairs=pairs,random_requested=0,stable_random=0,wall_seconds=time.time()-start))
                audit_report()
            audit_report();return 0
        def report():
            from collections import Counter
            out=aggregate()
            trs=read(a.out/"transition_bank.json")["records"]
            counts={}
            for tr in trs:
                oid=tr["object_id"];kind=tr["kind"]
                c=counts.setdefault(oid,{}).setdefault(kind,Counter())
                c["requested"]+=1
                c["accepted"]+=int(tr["accepted"])
                c[tr.get("child_label") or tr.get("failure_reason") or "NO_CHILD"]+=1
            out.update(status="COLLECTION_COMPLETE" if out["rounds_completed"]>=a.rounds else "COLLECTING",planned_rounds=a.rounds,planned_world_attempts=n*a.rounds,experience_counts=counts,
                       physical_requested=sum(tr["kind"]=="physical_interaction" for tr in trs),
                       physical_accepted=sum(tr["kind"]=="physical_interaction" and tr["accepted"] for tr in trs),
                       physical_recovered=sum(tr["kind"]=="physical_interaction" and tr["child_label"]=="POSITIVE" for tr in trs),
                       reset_requested=sum(tr["kind"]=="random_pose_reset" for tr in trs),
                       reset_hard=sum(tr["kind"]=="random_pose_reset" and tr["child_label"]=="HARD_BOUNDED" for tr in trs),
                       reset_still_positive=sum(tr["kind"]=="random_pose_reset" and tr["child_label"]=="POSITIVE" for tr in trs))
            write(a.out/"experience_summary.json",out)
            print("RAL_EXPERIENCE_PROGRESS",json.dumps({k:v for k,v in out.items() if k not in ("object_counts","experience_counts")}),flush=True)
        # Alternating rounds: A -> reset -> relabel; D -> physical sweep -> relabel.
        for r in range(a.rounds):
            commit=done_dir/f"round_{r:07d}.json"
            if commit.exists():continue
            start=time.time();rng=np.random.default_rng(a.seed+10007*r)
            physical=bool(r%2)
            parent_label="HARD_BOUNDED" if physical else "POSITIVE"
            kind="physical_interaction" if physical else "random_pose_reset"
            folder=a.out/"batches"/f"experience_{r:07d}";folder.mkdir(parents=True,exist_ok=True)
            progress_context.update(round=r,batch=folder.name)
            snap=snapshot();parents=[];selected=[]
            for i,row in enumerate(rows):
                pool=bank[parent_label].get(row["object_id"],[])
                if not pool:parents.append(None);selected.append(None);continue
                # Sample uniformly from existing and newly verified experiences.
                b=pool[int(rng.integers(len(pool)))]
                p=t(b["pose_local"]);p[:3]+=o[i]
                snap["pose"][i]=p;snap["joints"][i]=t(b["joint_pos"])
                parents.append(b["state_id"]);selected.append(b)
            progress(kind,requested=sum(b is not None for b in selected))
            if case.enabled and r<a.case_rounds:case.start(folder.name,[i for i,b in enumerate(selected) if b])
            if physical:
                ok,shift,rot,settle=perturb(snap,parents,folder,rng,capture_before=True)
                tracefile=folder/"physical_transition_trace.json"
            else:
                ok,shift,rot,settle=random_perturb(snap,parents,folder,rng,xy_jitter=.02,min_support_deg=15.)
                tracefile=folder/"random_pose_reset.json"
            states,_=evaluate(folder,ok,kind,parents,a.seed+1000003+r*1000,settle)
            case.close(states)
            trace=read(tracefile);by={b["env"]:b for b in states};transitions=[]
            for i,b in enumerate(selected):
                if b is None:continue
                child=by.get(envs[i])
                tr=dict(parent_state_id=b["state_id"],parent_label=parent_label,parent_pose_local=b["pose_local"],child_state_id=child["state_id"] if child else None,
                    object_id=b["object_id"],env=envs[i],accepted=bool(ok[i]),shift_m=float(shift[i]),rotation_rad=float(rot[i]),child_label=child["label"] if child else None,
                    kind=kind,physical_transition=physical,trace=str(tracefile.relative_to(a.out)),trace_env_index=i)
                if physical:
                    tr["action"]=trace["start_tcp_local"][i]+trace["end_tcp_local"][i]
                    tr["action_definition"]="closed_jaw_sweep_local_start_xyz_end_xyz"
                    tr["contact_peak_n"]=trace["sampled_target_contact_peak_n"][i]
                    tr["before_views"]={name:str((folder/"before"/"rgbd"/f"env_{envs[i]:06d}_{name}.npz").relative_to(a.out)) for name in ("wrist","external")}
                    if not tr["accepted"]:
                        tr["failure_reason"]="RESET_MISMATCH" if not trace["parent_restored"][i] else "MOTION_INCOMPLETE" if not trace["motion_completed"][i] else "POST_NOT_SETTLED" if not trace["settled"][i] else "NO_CONTACT_OR_MOTION"
                else:
                    tr["support_change_deg"]=trace["support_change_deg"][i]
                    if not tr["accepted"]:tr["failure_reason"]="RESET_NOT_SETTLED_OR_NO_SUPPORT_CHANGE"
                transitions.append(tr)
            write(commit,dict(round=r,states=states,transitions=transitions,random_requested=0,stable_random=0,online_update=None,wall_seconds=time.time()-start))
            for b in states:add(b)
            report()
            progress("experience_round_committed",completed=r+1,total=a.rounds)
        report();return 0
    def seed_placement(r,requested):
        # Box geometry prior only: place a long axis vertically and align the
        # narrower horizontal span with the home closing direction (world Y).
        # Both signed faces and additional yaw offsets are searched. Neither
        # the bounding box nor the proposed pose supplies a positive label.
        from ral_isaac_sr5_control import quat_mul
        h=math.sqrt(.5)
        base=t([[1,0,0,0],[0,1,0,0],[h,h,0,0],[h,-h,0,0],[h,0,h,0],[h,0,-h,0]])
        counts={};indices=[]
        for row in rows:
            oid=row["object_id"];indices.append(counts.get(oid,0));counts[oid]=counts.get(oid,0)+1
        qs=[];face_info=[]
        for i,row in enumerate(rows):
            vv=quat_apply(base[:,None,:].expand(-1,8,-1),corners[i][None].expand(6,-1,-1))
            dims=cpu(vv.amax(1)-vv.amin(1))
            # Prefer width-compatible support orientations, then taller ones.
            order_faces=sorted(range(6),key=lambda k:(min(dims[k][:2])>.076,-dims[k][2],min(dims[k][:2]),k))
            ix=indices[i]+r*counts[row["object_id"]];face=order_faces[ix%6]
            turn=(math.pi/2 if dims[face][0]<dims[face][1] else 0.)
            turn+=[0.,math.pi/12,-math.pi/12,math.pi/2][(ix//6)%4]
            yaw=t([math.cos(turn/2),0.,0.,math.sin(turn/2)])
            qs.append(quat_mul(yaw,base[face]))
            face_info.append(dict(env=envs[i],object_id=row["object_id"],face=face,yaw_rad=turn,approx_dimensions_m=dims[face],requested=bool(requested[i])))
        q=torch.stack(qs);p=o.clone();p[:,0]+=.56
        v=quat_apply(q[:,None].expand(-1,8,-1),corners)
        p[:,2]=.008-v[:,:,2].amin(1)
        initial=torch.cat((p,q),1)
        reset(initial,settle=0);valid,report=wait_settled(requested)
        return valid,report,face_info,initial
    def seed_first_collect():
        # Separate bounded search and child generation. An accepted seed is
        # persisted once; subsequent rounds branch from its local pose without
        # repeating the same successful grasp. All child labels are new tests.
        seeds={};ids=sorted({row["object_id"] for row in rows})
        round_index=0
        def commit_seed_round(index,states,transitions,start,**extra):
            record=dict(round=index,states=states,transitions=transitions,online_update=None,random_requested=0,
                        wall_seconds=time.time()-start,stable_random=0,**extra)
            write(done_dir/f"round_{index:07d}.json",record)
        for r in range(a.seed_search_rounds):
            requested=torch.tensor([row["object_id"] not in seeds for row in rows],dtype=torch.bool,device=device)
            if not bool(requested.any()):break
            start=time.time();folder=a.out/"batches"/f"seed_{r:03d}";folder.mkdir(parents=True,exist_ok=True)
            progress_context.update(round=round_index,batch=folder.name)
            progress("seed_search",remaining_objects=[x for x in ids if x not in seeds])
            if case.enabled and r<a.case_rounds:case.start(folder.name,torch.where(requested)[0].cpu().tolist())
            valid,settle,faces,initial=seed_placement(r,requested)
            write(folder/"seed_placement.json",dict(geometry_prior_only=True,faces=faces,release_pose_local=cpu(torch.cat((initial[:,:3]-o,initial[:,3:]),1))))
            states,_=evaluate(folder,valid,"seed_pose",[None]*n,a.seed+r*1000,settle)
            case.close(states)
            for b in states:
                if b["label"]=="POSITIVE":
                    seeds.setdefault(b["object_id"],[]).append(b)
            commit_seed_round(round_index,states,[],start,seed_requested=int(requested.sum()),stage="seed_search")
            round_index+=1
            write(a.out/"seed_bank.json",dict(seeds=seeds,verified_objects=sorted(seeds),unverified_objects=[x for x in ids if x not in seeds]))
            print("RAL_SEED_PROGRESS",json.dumps(dict(verified=sorted(seeds),unverified=[x for x in ids if x not in seeds])),flush=True)
        if not seeds:
            report=aggregate();report.update(status="NO_VERIFIED_SEED",verified_seed_objects=[],unverified_seed_objects=ids)
            write(a.out/"summary.json",report)
            return 0
        for r in range(a.rounds):
            start=time.time();rng=np.random.default_rng(a.seed+1000003+10007*r)
            folder=a.out/"batches"/f"seed_child_{r:07d}";folder.mkdir(parents=True,exist_ok=True)
            progress_context.update(round=round_index,batch=folder.name)
            snap=snapshot();parents=[];selected=[]
            for i,row in enumerate(rows):
                bank=seeds.get(row["object_id"],[])
                if not bank:
                    parents.append(None);selected.append(None);continue
                b=bank[(r+i)%len(bank)]
                pose=t(b["pose_local"]);pose[:3]+=o[i]
                snap["pose"][i]=pose;snap["joints"][i]=t(b["joint_pos"])
                parents.append(b["state_id"]);selected.append(b)
            if case.enabled and r<a.case_rounds:case.start(folder.name,[i for i,b in enumerate(selected) if b])
            progress("sample_from_verified_seed",parents=sum(b is not None for b in selected))
            ok,shift,rot,settle=random_perturb(snap,parents,folder,rng)
            states,_=evaluate(folder,ok,"random_pose_reset",parents,a.seed+1000003+r*1000,settle)
            case.close(states)
            trace=read(folder/"random_pose_reset.json");by={b["env"]:b for b in states};transitions=[]
            for i,b in enumerate(selected):
                if b is None:continue
                child=by.get(envs[i]);release=np.array(trace["reset_pose"][i],dtype=float);release[:3]-=o[i].cpu().numpy()
                transitions.append(dict(parent_state_id=b["state_id"],child_state_id=child["state_id"] if child else None,
                    object_id=b["object_id"],env=envs[i],seed_source_env=b["env"],accepted=bool(ok[i]),shift_m=float(shift[i]),
                    rotation_rad=float(rot[i]),child_label=child["label"] if child else None,kind="random_pose_reset",physical_transition=False,
                    trace=str((folder/"random_pose_reset.json").relative_to(a.out)),trace_env_index=i,release_pose_local=release.tolist()))
            commit_seed_round(round_index,states,transitions,start,perturb_requested=sum(p is not None for p in parents),stage="seed_child")
            round_index+=1
            report=aggregate()
            progress("seed_child_complete",positive=sum(b["label"]=="POSITIVE" for b in states),hard=sum(b["label"]=="HARD_BOUNDED" for b in states))
        report=aggregate();report.update(status="COLLECTION_COMPLETE",verified_seed_objects=sorted(seeds),unverified_seed_objects=[x for x in ids if x not in seeds])
        write(a.out/"summary.json",report)
        return 0
    def from_positive_collect():
        src=read(a.from_positive)
        if src.get("protocol")!="ral_first_positive_v1" or src["manifest_sha256"]!=manifest_hash or src["contract_sha256"]!=contract_hash:
            raise ValueError("Positive reference provenance mismatch")
        parent=src["state"]
        if parent["label"]!="POSITIVE" or not parent["physical_success"] or not parent.get("successful_grasp"):
            raise ValueError("Reference is not a verified physical positive")
        if any(row["object_id"]!=parent["object_id"] or row["source_sha256"]!=parent["asset_sha256"] for row in rows):
            raise ValueError("Every world must contain the exact same positive object")
        keys=("grasp_controller","grasp_controller_revision","grasp_control_stride","width","height","top_k","grasp_budget","min_hard_attempts","jaw_effort","min_down","candidate_policy","checkpoint","settle_window_s","settle_timeout_s","settle_linear_mps","settle_angular_radps","settle_position_m","settle_angle_deg")
        mismatches=[k for k in keys if config.get(k)!=src["config"].get(k)]
        if mismatches:raise ValueError("Use original grasp protocol; mismatch: "+", ".join(mismatches))
        if a.rank_offset!=0:raise ValueError("Use all ranked candidates from the original protocol")
        write(a.out/"positive_reference.json",src)
        reference=dict(parent,source="verified_reference",original_source=parent["source"])
        write(done_dir/"round_0000000.json",dict(round=0,states=[reference],transitions=[],random_requested=0,stable_random=0,
            online_update=None,wall_seconds=0.,stage="import_verified_reference"))
        for r in range(a.rounds):
            start=time.time()
            rng=np.random.default_rng(a.seed+10007*r)
            folder=a.out/"batches"/f"changed_{r:07d}";folder.mkdir(parents=True,exist_ok=True)
            progress_context.update(round=r+1,batch=folder.name)
            snap=snapshot()
            pose=t(parent["pose_local"]).reshape(1,7).expand(n,-1).clone();pose[:,:3]+=o
            snap["pose"]=pose;snap["joints"]=t(parent["joint_pos"]).reshape(1,-1).expand(n,-1).clone()
            parents=[parent["state_id"]]*n
            if case.enabled and r<a.case_rounds:case.start(folder.name,list(range(n)))
            progress("random_changed_pose",reference_state=parent["state_id"],requested=n)
            valid,shift,rot,settle=random_perturb(snap,parents,folder,rng,xy_jitter=0.,min_support_deg=a.hard_separation_deg)
            states,_=evaluate(folder,valid,"random_pose_reset",parents,a.seed+1000*r,settle)
            case.close(states)
            trace=read(folder/"random_pose_reset.json")
            by={b["env"]:b for b in states};transitions=[]
            for i,e in enumerate(envs):
                child=by.get(e)
                release=np.array(trace["reset_pose"][i],dtype=float);release[:3]-=o[i].cpu().numpy()
                transitions.append(dict(parent_state_id=parent["state_id"],child_state_id=child["state_id"] if child else None,
                    object_id=parent["object_id"],env=e,accepted=bool(valid[i]),shift_m=float(shift[i]),rotation_rad=float(rot[i]),
                    support_change_deg=trace["support_change_deg"][i],child_label=child["label"] if child else None,
                    kind="random_pose_reset",physical_transition=False,trace=str((folder/"random_pose_reset.json").relative_to(a.out)),
                    trace_env_index=i,release_pose_local=release.tolist()))
            write(done_dir/f"round_{r+1:07d}.json",dict(round=r+1,states=states,transitions=transitions,random_requested=n,stable_random=int(valid.sum()),
                online_update=None,wall_seconds=time.time()-start,stage="changed_pose_search"))
            report=aggregate()
            print("RAL_CHANGED_PROGRESS",json.dumps(dict(round=r,settled_changed=int(valid.sum()),positive=sum(b["label"]=="POSITIVE" for b in states),
                hard=sum(b["label"]=="HARD_BOUNDED" for b in states),unknown=sum(b["label"] not in ("POSITIVE","HARD_BOUNDED") for b in states))),flush=True)
            for child in states:
                if child["label"]!="HARD_BOUNDED":continue
                tr=next(tr for tr in transitions if tr["child_state_id"]==child["state_id"])
                spec=dict(protocol="ral_collection_pair_v1",manifest_sha256=manifest_hash,contract_sha256=contract_hash,seed=a.seed,
                    group=".",round=r+1,parent=parent,child=child,release_pose_local=tr["release_pose_local"],
                    support_change_deg=tr["support_change_deg"],parent_replay="recorded_candidate",controller_revision=config["grasp_controller_revision"],
                    grasp_control_stride=a.grasp_control_stride,config=config,physical_transition=False,formal_ready=False)
                write(a.out/"pair_spec.json",spec)
                report.update(status="FIRST_PHYSICAL_HARD_PAIR_FOUND",reference_positive_count=1,changed_rounds_completed=r+1,
                    first_hard_state_id=child["state_id"],support_change_deg=tr["support_change_deg"],pair_spec="pair_spec.json")
                write(a.out/"summary.json",report)
                print("RAL_FIRST_HARD_PAIR",child["object_id"],child["state_id"],flush=True)
                return 0
        report=aggregate();report.update(status="FIRST_PHYSICAL_HARD_PAIR_NOT_FOUND",reference_positive_count=1,changed_rounds_completed=a.rounds)
        write(a.out/"summary.json",report)
        return 0
    online=None;history=[]
    if a.online:
        from types import SimpleNamespace
        if a.success_ppo:
            from ral_isaac_online_success import Online
        else:
            from ral_isaac_online import Online
        api=SimpleNamespace(world_pose=world_pose,local_pose=local_pose,velocity=lambda:obj.data.root_vel_w[order].clone(),
            bounds=bounds,clearance=clearance,reset=reset,wait_settled=wait_settled,phase=grasp_phase if a.success_ppo else phase,servo=servo,jaw=jaw,
            physics=physics,down=down,home_p=home_p,evaluate=evaluate,write=write,case=case)
        online=Online(a,sim,robot,ctl,ri,o,cameras,dt,rows,corners,api)
        committed=sorted(done_dir.glob("round_*.json"))
        for f in committed:history.extend(read(f)["states"])
        last_round=int(committed[-1].stem.split("_")[-1]) if committed else -1
        if last_round>=a.online_init_round:
            online.load(last_round)
        elif a.online_init is not None:
            online.load_path(a.online_init)
        elif committed:
            raise RuntimeError("A later group visit requires its shared incoming checkpoint")
        screen_path=a.out/"object_screening.json"
        if screen_path.exists() and read(screen_path).get("round",-1)<=last_round:
            online.screen=read(screen_path)["objects"]
        else:online.screen={}
        print("RAL_ONLINE_SHARED_LOAD",dict(local_last_round=last_round,visit_start=a.online_init_round,incoming=str(a.online_init) if a.online_init else None,updates=online.updates,ppo_samples=online.samples,visual_samples=online.visual.samples),flush=True)
    def tensor_ycb_test():
        # Engineering regression: use original positive records only as matched
        # initial states. No claim of generalization and no new learning labels.
        from collections import defaultdict,Counter
        source=a.experience_bank.resolve();src=read(source/"campaign_config.json")
        if src["manifest_sha256"]!=manifest_hash or src["contract_sha256"]!=contract_hash:
            raise ValueError("YCB test bank identity mismatch")
        pool=defaultdict(list)
        for b in read(source/"positive_bank.json")["records"]:
            if b["label"]=="POSITIVE" and b.get("physical_success") and b.get("successful_grasp",{}).get("tcp_local") is not None:
                pool[b["object_id"]].append(b)
        for row in rows:
            bb=pool[row["object_id"]]
            if not bb or any(b["asset_sha256"]!=row["source_sha256"] for b in bb):
                raise ValueError("No verified matching YCB positive records: "+row["object_id"])
        # Each object's input order fixed independently of outcome. Cover distinct
        # source states when possible; repeat the lone cracker-box state honestly.
        rng=np.random.default_rng(a.seed)
        for oid in sorted(pool):rng.shuffle(pool[oid])
        report=dict(protocol="tensor_ycb_positive_replay_v1",status="RUNNING",formal_ready=False,
            objects=sorted({row["object_id"] for row in rows}),rounds=[],requested=n*a.rounds,
            note="Known-positive initial-state engineering test, not random-pose success rate or unseen-object evaluation; jaw symmetry may change recorded orientation")
        def save():
            pairs=[p for b in report["rounds"] for p in b["pairs"]]
            by=defaultdict(Counter);trial_counts=defaultdict(Counter)
            for p in pairs:
                for mode in ("recorded","vision"):
                    c=by[p["object_id"]];c[mode+"_requested"]+=1;c[mode+"_success"]+=int(p[mode]["label"]=="POSITIVE")
                    c[mode+"_restored"]+=int(p[mode]["restored"])
                    trial_counts[mode].update(t["status"] for t in p[mode]["trials"])
            report.update(completed_pairs=len(pairs),distinct_parents=len({p["parent_state_id"] for p in pairs}),
                recorded_success=sum(p["recorded"]["label"]=="POSITIVE" for p in pairs),
                vision_success=sum(p["vision"]["label"]=="POSITIVE" for p in pairs),
                by_object=by,trial_counts=trial_counts)
            write(a.out/"tensor_ycb_summary.json",report)
            print("RAL_TENSOR_YCB",json.dumps({k:v for k,v in report.items() if k!="rounds"}),flush=True)
        for r in range(a.rounds):
            snap=snapshot();selected=[]
            for i,row in enumerate(rows):
                b=pool[row["object_id"]][(r+i)%len(pool[row["object_id"]])]
                selected.append(b);pose=t(b["pose_local"]);pose[:3]+=o[i]
                snap["pose"][i]=pose;snap["joints"][i]=t(b["joint_pos"])
            parents=[b["state_id"] for b in selected];branches={}
            for mode in ("recorded","vision"):
                folder=a.out/"batches"/f"ycb_{mode}_{r:04d}";folder.mkdir(parents=True,exist_ok=True)
                progress_context.update(round=r,batch=folder.name)
                if case.enabled and r<a.case_rounds:case.start(folder.name,envs)
                valid,dp,dr,settle=restore(snap,allmask)
                manual=None
                if mode=="recorded":
                    manual=[]
                    for i,b in enumerate(selected):
                        candidate=dict(b["successful_grasp"]);candidate["tcp"]=(np.asarray(candidate["tcp_local"])+o[i].cpu().numpy()).tolist()
                        manual.append([candidate])
                states,_=evaluate(folder,valid,"tensor_ycb_"+mode,parents,a.seed+10007*r,settle,manual_candidates=manual)
                case.close(states)
                by={b["env"]:b for b in states}
                branches[mode]=[]
                for i,e in enumerate(envs):
                    b=by.get(e)
                    branches[mode].append(dict(restored=bool(valid[i]),restore_position_error_m=float(dp[i]),restore_rotation_error_rad=float(dr[i]),
                        label=b["label"] if b else "RESET_MISMATCH",state_id=b["state_id"] if b else None,
                        trials=b["trials"] if b else [],graspnet_counts=b["graspnet_counts"] if b else None))
            pairs=[dict(object_id=b["object_id"],parent_state_id=b["state_id"],env=envs[i],recorded=branches["recorded"][i],vision=branches["vision"][i]) for i,b in enumerate(selected)]
            report["rounds"].append(dict(round=r,pairs=pairs));save()
        report["status"]="COMPLETE";save();return 0
    def foundation_test():
        from ral_isaac_sr5_control import quat_mul
        report=dict(protocol="sr5_foundation_v1",status="RUNNING",formal_ready=False,fixture="45x40x60 mm cuboid",motion=[],manual=[],graspnet=[])
        def save():
            write(a.out/"foundation_summary.json",report)
            print("RAL_FOUNDATION",json.dumps({k:v for k,v in report.items() if k not in ("motion","manual","graspnet")}),flush=True)
        def placement(r):
            q=torch.zeros((n,4),device=device);q[:,0]=1.
            p=o+t([.56,0.,.034])
            offsets=t([[0,0],[-.025,.025],[.025,-.025],[0,.035]])
            p[:,:2]+=offsets[(torch.arange(n,device=device)+r)%len(offsets)]
            reset(torch.cat((p,q),1),settle=0)
            return wait_settled(allmask)
        ready,settle=placement(0)
        motion_targets=[(.48,-.10,.25,0.),(.62,.10,.25,.3),(.60,-.08,.18,-.4),(.50,.08,.20,.55),(.56,0.,.30,0.)]
        live=ready.clone()
        for j,(x,y,z,th) in enumerate(motion_targets):
            goal=o+t([x,y,z]);yaw=t([math.cos(th/2),0.,0.,math.sin(th/2)]).expand(n,-1)
            rot=quat_mul(yaw,down)
            live,diag=joint_grasp_phase("foundation_motion_"+str(j),goal,rot,live)
            report["motion"].append(dict(goal=[x,y,z,th],success=cpu(live),diagnostics=diag))
            save()
        report["motion_pass"]=bool(live.all())
        if not report["motion_pass"]:
            report["status"]="MOTION_GATE_FAILED";save();return 2
        for mode in ("manual","graspnet"):
            for r in range(a.rounds):
                ready,settle=placement(r)
                folder=a.out/"batches"/f"{mode}_{r:04d}";folder.mkdir(parents=True,exist_ok=True)
                if case.enabled and r<a.case_rounds:case.start(f"{mode}_{r:04d}",envs)
                manual=None
                if mode=="manual":
                    lo,hi=bounds(world_pose());p=(lo+hi)*.5
                    p[:,2]+=.010
                    R=matrix_from_quat(down)
                    manual=[[dict(rank=1,score=1.,width_m=.04,tcp=cpu(p[i]),rotation=cpu(R[i]),approach=[0.,0.,-1.],finger_clearance_m=float(clearance(p,down)[i]))] for i in range(n)]
                states,_=evaluate(folder,ready,"foundation_"+mode,[None]*n,a.seed+10007*r,settle,manual_candidates=manual)
                case.close(states)
                report[mode].append(dict(round=r,requested=n,stable=int(ready.sum()),success=sum(s["physical_success"] for s in states),states=states))
                report[mode+"_requested"]=sum(b["requested"] for b in report[mode])
                report[mode+"_success"]=sum(b["success"] for b in report[mode])
                save()
            if mode=="manual" and report["manual_success"]!=report["manual_requested"]:
                report["status"]="MANUAL_GRASP_GATE_FAILED";save();return 2
        report["status"]="FOUNDATION_TEST_COMPLETE"
        report["graspnet_pass"]=report["graspnet_success"]>=math.ceil(.90*report["graspnet_requested"])
        save();return 0 if report["graspnet_pass"] else 2
    try:
        if a.spatial_state_collect:
            from ral_isaac_spatial_collect import run
            return run(a,sim,robot,obj,ctl,joint_ik,o,order,envs,rows,dt,physics,drop,snapshot,wait_settled,restore,evaluate_once,progress,progress_context,case,done_dir,write,t,cpu)
        if a.tensor_ycb_test:return tensor_ycb_test()
        if a.foundation_test:return foundation_test()
        if a.experience_bank is not None:return experience_collect()
        if a.from_positive:return from_positive_collect()
        if a.seed_first:return seed_first_collect()
        if a.positive_replay:
            src=read(a.positive_replay)
            if src.get("protocol")!="ral_first_positive_v1" or src["manifest_sha256"]!=manifest_hash or src["contract_sha256"]!=contract_hash:
                raise ValueError("Positive replay provenance mismatch")
            rec=src["state"]
            if rec["object_id"]!=rows[0]["object_id"] or rec["asset_sha256"]!=rows[0]["source_sha256"] or rec["label"]!="POSITIVE" or not rec["physical_success"]:
                raise ValueError("Replay requires the same verified positive object")
            if src["controller_revision"]!=config["grasp_controller_revision"] or src["grasp_control_stride"]!=a.grasp_control_stride:
                raise ValueError("Replay requires original controller profile")
            candidate=dict(rec["successful_grasp"])
            candidate["tcp"]=(np.array(candidate["tcp_local"])+o[0].cpu().numpy()).tolist()
            pose=t(rec["pose_local"]).reshape(1,7);pose[:,:3]+=o
            folder=a.out/"batches"/"positive_replay";folder.mkdir(parents=True,exist_ok=True)
            case.start("positive_replay",[0])
            reset(pose,t(rec["joint_pos"]).reshape(1,-1),settle=0)
            ready,settle=wait_settled(allmask)
            now=world_pose()
            dp=(now[:,:3]-pose[:,:3]).norm(dim=1);dr=orientation_error(now[:,3:7],pose[:,3:7]).norm(dim=1)
            matched=ready&(dp<=.003)&(dr<=math.radians(3))
            states,_=evaluate(folder,matched,"positive_replay",[rec["state_id"]],a.seed,settle,regression_candidate=candidate)
            case.close(states)
            ok=bool(states and states[0]["physical_success"])
            write(a.out/"positive_replay_result.json",dict(status="POSITIVE_REPRODUCED" if ok else "POSITIVE_NOT_REPRODUCED",source_state_id=rec["state_id"],
                object_id=rec["object_id"],pose_match=bool(matched[0]),position_error_m=cpu(dp),rotation_error_rad=cpu(dr),
                states=states,training=False,graspnet_rerun=False))
            print("RAL_POSITIVE_REPLAY", "PASS" if ok else "FAIL",flush=True)
            return 0 if ok else 2
        if a.regression_file:
            source=read(a.regression_file)
            rec=next((b for b in source["records"] if b["env"]==0 and b["physical_success"]),None)
            if rec is None or rec["object_id"]!=rows[0]["object_id"]:raise ValueError("Regression needs the matching M3 successful env-0 record")
            candidate=dict(rec["candidate"])
            # env 0 of the M3 record has origin [0,0,0]. No target/pose editing.
            candidate["tcp"]=(np.array(candidate["tcp"])+o[0].cpu().numpy()).tolist()
            initial=t(rec["before"]).reshape(1,7);initial[:,:3]+=o
            folder=a.out/"batches"/"known_positive";folder.mkdir(parents=True,exist_ok=True)
            case.start("known_positive",[0])
            reset(initial,settle=0);ready,settle=wait_settled(allmask)
            p=world_pose();dp=(p[:,:3]-initial[:,:3]).norm(dim=1);dr=orientation_error(p[:,3:7],initial[:,3:7]).norm(dim=1)
            ready&=(dp<=.003)&(dr<=math.radians(3))
            states,_=evaluate(folder,ready,"controller_regression",[None],a.seed,settle,regression_candidate=candidate)
            case.close(states)
            ok=bool(states and states[0]["physical_success"])
            write(a.out/"regression_result.json",dict(status="REGRESSION_PASS" if ok else "REGRESSION_FAIL",controller=a.grasp_controller,
                original_file=str(a.regression_file.resolve()),object_id=rec["object_id"],pose_match=bool(ready[0]),
                position_error_m=cpu(dp),rotation_error_rad=cpu(dr),states=states,training=False,graspnet_rerun=False))
            print("RAL_CONTROLLER_REGRESSION",a.grasp_controller,"PASS" if ok else "FAIL",flush=True)
            return 0 if ok else 2
        if a.candidate_replay and read(a.candidate_replay).get("protocol")=="ral_conflict_cache_replay_v1":
            source=read(a.candidate_replay)
            if n!=1 or source["object_id"]!=rows[0]["object_id"] or source["asset_sha256"]!=rows[0]["source_sha256"] or source["manifest_sha256"]!=manifest_hash or source["contract_sha256"]!=contract_hash:
                raise ValueError("Conflict replay provenance mismatch")
            reports=[]
            for k,rec in enumerate(source["cases"]):
                identity=rec.get("identity_mode","exact_composed")
                if identity=="exact_composed":
                    if rec["recorded_asset_sha256"]!=source["asset_sha256"]:
                        raise ValueError("Exact replay record hash mismatch")
                elif identity=="original_wrapper_pose_seed":
                    if (rec["recorded_asset_sha256"]!=rows[0].get("original_source_sha256")
                        or rec["recorded_asset_sha256"]==source["asset_sha256"]
                        or rec["group"] not in ("fresh_seed_from_positive","fresh_seed_from_trial_failure")
                        or rec["kind"]!="v21_fixed_open_cache"
                        or not all("conflict_local_tcp" in c and "conflict_sweep_vertices" in c for c in rec["candidates"])):
                        raise ValueError("Invalid fresh pose seed provenance")
                else:
                    raise ValueError("Unknown replay identity mode")
                folder=a.out/"batches"/f"conflict_{k:04d}"
                folder.mkdir(parents=True,exist_ok=True)
                pose=t(rec["pose_local"]).reshape(1,7);pose[:,:3]+=o
                case.start(folder.name,[0])
                reset(pose,t(rec["joint_pos"]).reshape(1,-1),settle=0)
                ready,settle=wait_settled(allmask);now=world_pose()
                dp=(now[:,:3]-pose[:,:3]).norm(dim=1)
                dr=orientation_error(now[:,3:7],pose[:,3:7]).norm(dim=1)
                matched=ready&(dp<=.003)&(dr<=math.radians(3))
                candidates=[]
                for original in rec["candidates"]:
                    cand=dict(original)
                    cand["tcp"]=(np.asarray(cand["tcp_local"])+o[0].cpu().numpy()).tolist()
                    candidates.append(cand)
                states,_=evaluate_once(folder,matched,"conflict_cache_replay",[rec["state_id"]],a.seed,settle,regression_candidate=candidates)
                case.close(states)
                trials=states[0]["trials"] if states else []
                reports.append(dict(case=k,source_state_id=rec["state_id"],group=rec["group"],identity_mode=identity,historical_outcome_sampling_hint=rec["recorded_outcome"],recorded_outcome=rec["recorded_outcome"],recorded_asset_sha256=rec["recorded_asset_sha256"],executed_asset_sha256=source["asset_sha256"],matched_pose=bool(matched[0]),position_error_m=cpu(dp),rotation_error_rad=cpu(dr),planned_candidates=len(candidates),physical_success=bool(states and states[0]["physical_success"]),trials=trials))
                write(a.out/"conflict_replay_result.json",dict(protocol="ral_conflict_cache_replay_result_v1",object_id=rows[0]["object_id"],controller=config["grasp_controller_revision"],training=False,graspnet_calls=0,cases=reports))
                print("CONFLICT_REPLAY",k,rec["group"],rec["kind"],"matched",bool(matched[0]),"success",reports[-1]["physical_success"],flush=True)
            return 0
        if a.candidate_replay:
            source=read(a.candidate_replay)
            if source.get("protocol")!="ral_audited_candidate_replay_v1" or n!=1 or source["object_id"]!=rows[0]["object_id"] or source["asset_sha256"]!=rows[0]["source_sha256"] or source["manifest_sha256"]!=manifest_hash or source["contract_sha256"]!=contract_hash:
                raise ValueError("Audited candidate reference identity mismatch")
            reports=[]
            for k,rec in enumerate(source["cases"]):
                name=f"audit_{k:02d}";folder=a.out/"batches"/name;folder.mkdir(parents=True,exist_ok=True)
                case.start(name,[0])
                pose=t(rec["pose_local"]).reshape(1,7);pose[:,:3]+=o
                reset(pose,t(rec["joint_pos"]).reshape(1,-1),settle=0)
                ready,settle=wait_settled(allmask);now=world_pose()
                dp=(now[:,:3]-pose[:,:3]).norm(dim=1);dr=orientation_error(now[:,3:7],pose[:,3:7]).norm(dim=1)
                matched=ready&(dp<=.003)&(dr<=math.radians(3))
                candidate=dict(rec["candidate"]);candidate["tcp"]=(np.array(candidate["tcp_local"])+o[0].cpu().numpy()).tolist()
                states,_=evaluate(folder,matched,"audit_candidate_replay",[None],a.seed,settle,regression_candidate=candidate)
                case.close(states)
                trial=states[0]["trials"][0] if states and states[0]["trials"] else None
                reports.append(dict(case=k,source=rec["source"],matched_pose=bool(matched[0]),old_status=rec["old_status"],trial=trial))
                write(a.out/"candidate_replay_result.json",dict(controller=a.grasp_controller,formal_ready=False,cases=reports))
            return 0
        if a.replay_spec:
            spec=read(a.replay_spec)
            if spec.get("protocol")!="ral_collection_pair_v1" or n!=1:raise ValueError("Invalid single-object pair spec")
            if spec["manifest_sha256"]!=manifest_hash or spec["contract_sha256"]!=contract_hash:raise ValueError("Replay manifest or robot contract changed")
            parent,child=spec["parent"],spec["child"]
            if any(b["object_id"]!=rows[0]["object_id"] or b["asset_sha256"]!=rows[0]["source_sha256"] for b in (parent,child)):
                raise ValueError("Replay object identity mismatch")
            exact_child=spec.get("child_replay")=="recorded_candidates"
            if exact_child:
                if a.grasp_controller not in ("direct","joint") and (spec.get("controller_revision")!=config["grasp_controller_revision"] or spec.get("grasp_control_stride")!=a.grasp_control_stride):
                    raise ValueError("Pair replay requires original controller revision and stride")
                keys=("grasp_controller","width","height","top_k","grasp_budget","min_hard_attempts","jaw_effort","min_down","candidate_policy","settle_window_s","settle_timeout_s","settle_linear_mps","settle_angular_radps","settle_position_m","settle_angle_deg")
                mismatch=[k for k in keys if config.get(k)!=spec["config"].get(k) and not (k=="grasp_controller" and a.grasp_controller in ("direct","joint"))]
                if mismatch:raise ValueError("Pair replay settings mismatch: "+", ".join(mismatch))
                saved=spec["child_replay_candidates"]
                if child["label"]!="HARD_BOUNDED" or len(saved)!=child["eligible_count"] or len(saved)!=len(child["trials"]) or not saved:
                    raise ValueError("Incomplete original hard-state candidate evidence")
                for c,trial in zip(saved,child["trials"]):
                    if any(c[k]!=trial["candidate"][k] for k in ("tcp","rotation","approach","rank","width_m")):
                        raise ValueError("Recorded candidate identity mismatch")
            replayed=[]
            child_initial=child["pose_local"] if exact_child else spec["release_pose_local"]
            for name,record,initial in (("A_positive",parent,parent["pose_local"]),("D_changed",child,child_initial)):
                folder=a.out/"batches"/name;folder.mkdir(parents=True,exist_ok=True)
                case.start(name,[0])
                if name=="D_changed" and exact_child:
                    # Show the original A pose first, then explicitly reset to
                    # the recorded D pose. This is NOT a physical flip action.
                    before=t(parent["pose_local"]).reshape(1,7);before[:,:3]+=o
                    reset(before,t(parent["joint_pos"]).reshape(1,-1),settle=0)
                    case.mark("A reference before pose reset (not manipulation)")
                    for _ in range(int(round(1.5/dt))):physics()
                case.mark("replay stable positive" if name=="A_positive" else "recorded D stable pose reset" if exact_child else "random orientation release")
                pose=t(initial).reshape(1,7);pose[:,:3]+=o
                reset(pose,t(record["joint_pos"]).reshape(1,-1),settle=0 if exact_child else 80)
                ready,settle=wait_settled(allmask)
                now=local_pose();expected=t(record["pose_local"]).reshape(1,7)
                dp=(now[:,:3]-expected[:,:3]).norm(dim=1)
                dr=orientation_error(now[:,3:7],expected[:,3:7]).norm(dim=1)
                matched=ready&(dp<=.003)&(dr<=math.radians(3))
                write(folder/"replay_pose_check.json",dict(original_state_id=record["state_id"],expected_pose_local=record["pose_local"],
                    actual_pose_local=cpu(now),position_error_m=cpu(dp),rotation_error_rad=cpu(dr),matched=cpu(matched)))
                # No inference or grasp when the replay misses the recorded state.
                candidate=None
                if name=="A_positive" and spec.get("parent_replay")=="recorded_candidate":
                    candidate=dict(record["successful_grasp"]);candidate["tcp"]=(np.array(candidate["tcp_local"])+o[0].cpu().numpy()).tolist()
                if name=="D_changed" and exact_child:
                    candidate=[]
                    for original in saved:
                        c=dict(original);c["tcp"]=(np.array(c["tcp_local"])+o[0].cpu().numpy()).tolist();candidate.append(c)
                if bool(matched[0]):
                    case.mark("verified stable pose: begin physical grasp")
                else:
                    case.mark("REPLAY_MISMATCH: no physical grasp")
                    for _ in range(int(round(1./dt))):physics()
                states,_=evaluate(folder,matched,"pair_replay",[record["state_id"]],int(record.get("graspnet_seed",spec["seed"])),settle,regression_candidate=candidate)
                case.mark("result: "+(states[0]["label"] if states else "REPLAY_MISMATCH"))
                for _ in range(int(round(1./dt))):physics()
                case.close(states)
                replayed.append(dict(phase=name,original_label=record["label"],replayed_label=states[0]["label"] if states else "REPLAY_MISMATCH",
                    state_id=record["state_id"],matched_pose=bool(matched[0]),position_error_m=float(dp[0]),rotation_error_rad=float(dr[0]),
                    candidate_source="recorded" if candidate is not None else "fresh_graspnet",trials=states[0]["trials"] if states else []))
            ok=all(b["matched_pose"] and b["original_label"]==b["replayed_label"] for b in replayed)
            direct=a.grasp_controller in ("direct","joint")
            status=(a.grasp_controller.upper()+"_PILOT_LABELS_"+("MATCH" if ok else "CHANGED")) if direct else ("PAIR_REPRODUCED" if ok else "PAIR_NOT_REPRODUCED")
            write(a.out/"pair_result.json",dict(protocol="ral_collection_pair_replay_v1",status=status,
                controller=a.grasp_controller,controller_revision=config["grasp_controller_revision"],original_controller_revision=spec.get("controller_revision"),
                label_match=ok,formal_ready=False,physics_world_steps=stats["physics_steps"],candidate_attempts=stats["candidate_attempts"],
                object_id=parent["object_id"],phases=replayed,training=False,physical_transition=False,
                child_pose_source="recorded_stable_pose" if exact_child else "random_release",graspnet_rerun_for_child=not exact_child))
            print("RAL_PAIR_REPLAY",json.dumps(dict(status=status,reproduced=ok and not direct,label_match=ok,labels=[b["replayed_label"] for b in replayed])),flush=True)
            return 0 if ok else 2
        collection_stop=None
        for r in range(a.rounds):
            if a.interaction_collect_only:
                deadline=float(os.environ.get("RAL_COLLECT_DEADLINE","0"))
                stop_path=os.environ.get("RAL_COLLECT_STOP_FILE","")
                if (deadline and time.time()>=deadline) or (stop_path and Path(stop_path).exists()):
                    collection_stop="TIME_OR_USER_STOP";break
            commit=done_dir/f"round_{r:07d}.json"
            if commit.exists():continue
            import shutil
            reserve=float(os.environ.get("RAL_COLLECT_MIN_FREE_GIB","5")) if a.interaction_collect_only else 5.
            if shutil.disk_usage(a.out).free < reserve*1024**3:
                if a.interaction_collect_only:collection_stop="DISK_RESERVE";break
                raise RuntimeError("Less than 5 GiB free; stop before writing incomplete RGB-D data")
            start=time.time();rng=np.random.default_rng(a.seed+10007*r)
            progress_context.update(round=r,batch=f"r{r:07d}_random")
            progress("random_release_and_settle")
            requested=allmask.clone()
            if online is not None and not a.success_ppo and r%a.easy_recheck_every!=0:
                requested=torch.tensor([online.screen.get(row["object_id"],{}).get("status")!="NO_HARD_OBSERVED" for row in rows],dtype=torch.bool,device=device)
            if case.enabled and r<a.case_rounds:
                indices=[i for i in range(n) if bool(requested[i])]
                off=(r*a.case_envs)%max(len(indices),1)
                case.start(f"r{r:07d}_random",indices[off:]+indices[:off])
            valid,settle_report=drop(rng,r,requested)
            if a.interaction_collect_only:
                write(a.out/"batches"/f"r{r:07d}_random"/"initial_drop_settling.json",settle_report)
            print("RAL_DISCOVERY_MASK",dict(round=r,requested=int(requested.sum()),settled=int(valid.sum()),easy_skipped=n-int(requested.sum())),flush=True)
            base=a.out/"batches"/f"r{r:07d}_random";base.mkdir(parents=True,exist_ok=True)
            if a.grasp_reliability:
                # Independent A/B episodes from a shared measured stable pose.
                # Counterbalance order. Never reset between attempts within either episode.
                original=snapshot();case.close(reason="matched_audit_initialization")
                write(base/"initial_drop_settling.json",settle_report)
                variants={};restores={}
                for method in ((audit_baseline,audit_variant) if r%2==0 else (audit_variant,audit_baseline)):
                    upgrade=method!="v3"
                    local_upgrade=method=="v5"
                    folder=a.out/"batches"/f"r{r:07d}_{method}"
                    progress_context["batch"]=folder.name
                    matched,dp,dr,report=restore(original,valid)
                    restores[method]=dict(accepted=cpu(matched),position_error_m=cpu(dp),rotation_error_rad=cpu(dr))
                    if case.enabled and r<a.case_rounds:
                        case.start(folder.name,torch.where(matched)[0].cpu().tolist())
                    result,_=evaluate(folder,matched,"random_drop" if method==audit_baseline else "grasp_upgrade",[None]*n,a.seed+r*1000,report)
                    case.close(result);variants[method]=result
                upgrade=False;local_upgrade=False
                b3={x["env"]:x for x in variants[audit_baseline]};b4={x["env"]:x for x in variants[audit_variant]}
                pairs=[]
                for i,e in enumerate(envs):
                    if not bool(valid[i]):continue
                    left,right=b3.get(e),b4.get(e)
                    pairs.append(dict(env=e,object_id=rows[i]["object_id"],matched=left is not None and right is not None,
                        v3_known=bool(left and left["episode_known"]),v4_known=bool(right and right["episode_known"]),
                        v3_success=bool(left and left["episode_physical_success"]),v4_success=bool(right and right["episode_physical_success"]),
                        v3_attempts=left["episode_grasp_attempts"] if left else [],v4_attempts=right["episode_grasp_attempts"] if right else []))
                row=dict(round=r,baseline=audit_baseline,variant=audit_variant,requested=int(requested.sum()),stable=int(valid.sum()),initial_objects=[dict(env=e,object_id=rows[i]["object_id"],requested=bool(requested[i]),stable=bool(valid[i])) for i,e in enumerate(envs)],restores=restores,pairs=pairs,wall_seconds=time.time()-start)
                reliability_rounds.append(row)
                write(a.out/f"reliability_round_{r:07d}.json",row)
                allpairs=[p for rr in reliability_rounds for p in rr["pairs"]]
                both=[p for p in allpairs if p["matched"]];known=[p for p in both if p["v3_known"] and p["v4_known"]]
                by_object={}
                for rr in reliability_rounds:
                    for oo in rr["initial_objects"]:
                        v=by_object.setdefault(oo["object_id"],dict(matched=0,v3_success=0,v4_success=0,both_known=0,requested=0,stable=0))
                        v["requested"]+=int(oo["requested"]);v["stable"]+=int(oo["stable"])
                for pp in both:
                    v=by_object.setdefault(pp["object_id"],dict(matched=0,v3_success=0,v4_success=0,both_known=0))
                    v["matched"]+=1;v["v3_success"]+=int(pp["v3_success"]);v["v4_success"]+=int(pp["v4_success"]);v["both_known"]+=int(pp["v3_known"] and pp["v4_known"])
                def totals(ps):return dict(total=len(ps),v3_success=sum(p["v3_success"] for p in ps),v4_success=sum(p["v4_success"] for p in ps),baseline_success=sum(p["v3_success"] for p in ps),variant_success=sum(p["v4_success"] for p in ps),rescued=sum(p["v4_success"] and not p["v3_success"] for p in ps),regressed=sum(p["v3_success"] and not p["v4_success"] for p in ps))
                audit=dict(protocol=audit_protocol,baseline=audit_baseline,variant=audit_variant,legacy_metric_keys={"v3":audit_baseline,"v4":audit_variant},training=False,rounds_completed=len(reliability_rounds),requested=sum(rr["requested"] for rr in reliability_rounds),stable=len(allpairs),matched=totals(both),both_known=totals(known),by_object=by_object,physics_world_steps=stats["physics_steps"],candidate_attempts=stats["candidate_attempts"],wall_seconds=sum(rr["wall_seconds"] for rr in reliability_rounds),formal_ready=False)
                write(a.out/"grasp_reliability_summary.json",audit)
                print("RAL_GRASP_RELIABILITY",json.dumps(audit),flush=True)
                write(commit,dict(round=r,states=variants[audit_baseline]+variants[audit_variant],transitions=[],online_update=None,random_requested=int(requested.sum()),stable_random=int(valid.sum()),wall_seconds=time.time()-start))
                continue
            random_states,snap=evaluate(base,valid,"random_drop",[None]*n,a.seed+r*1000,settle_report)
            recorded=[i for i in case.writers]
            case.close(random_states)
            states=list(random_states);transitions=[]
            by={s["env"]:s["state_id"] for s in random_states if s["label"]=="POSITIVE"}
            parents=[by.get(e) for e in envs]
            if any(parents) and not a.first_positive:
                for b in range(a.reverse_per_positive):
                    folder=a.out/"batches"/f"r{r:07d}_reverse{b:03d}";folder.mkdir(parents=True,exist_ok=True)
                    use_reset=a.collection_reset or (a.online and a.online_perturb=="reset")
                    method=random_perturb if use_reset else perturb
                    kind="random_pose_reset" if use_reset else "physical_reverse"
                    if case.enabled and r<a.case_rounds and b==0:
                        indices=[i for i in recorded if parents[i] is not None]+[i for i in range(n) if parents[i] is not None]
                        case.start(folder.name,indices)
                    progress_context["batch"]=folder.name
                    progress("perturb_and_settle",parents=sum(p is not None for p in parents))
                    ok,shift,rot,child_settle=method(snap,parents,folder,rng)
                    children,_=evaluate(folder,ok,kind,parents,a.seed+r*1000+b+1,child_settle)
                    case.close(children)
                    states.extend(children);child_by={s["env"]:s for s in children}
                    for i,e in enumerate(envs):
                        if parents[i] is None:continue
                        child=child_by.get(e)
                        transitions.append(dict(parent_state_id=parents[i],child_state_id=child["state_id"] if child else None,
                            object_id=rows[i]["object_id"],env=e,accepted=bool(ok[i]),shift_m=float(shift[i]),rotation_rad=float(rot[i]),
                            child_label=child["label"] if child else None,kind=kind,physical_transition=not use_reset,trace=str((folder/("random_pose_reset.json" if use_reset else "physical_transition_trace.json")).relative_to(a.out)),trace_env_index=i))
            # Data-only commit becomes available for audit before PPO finishes.
            # Embed release pose so it survives a retry of the training round.
            for tr in transitions:
                if tr["kind"]=="random_pose_reset" and tr["accepted"]:
                    trace=read(a.out/tr["trace"]);i=tr["trace_env_index"]
                    release=np.array(trace["reset_pose"][i],dtype=float);release[:3]-=o[i].cpu().numpy()
                    tr["release_pose_local"]=release.tolist()
            audit_dir=a.out/"collection_rounds";audit_dir.mkdir(exist_ok=True)
            write(audit_dir/f"round_{r:07d}.json",dict(round=r,states=states,transitions=transitions,collection_only=True,wall_seconds=time.time()-start))
            progress("collection_complete",positive=sum(b["label"]=="POSITIVE" for b in states),hard=sum(b["label"]=="HARD_BOUNDED" for b in states))
            online_result=None
            if online is not None:
                random_result=None
                if a.success_ppo and not a.interaction_collect_only and a.random_baseline_every and r%a.random_baseline_every==0:
                    control=a.out/"batches"/f"r{r:07d}_random_interaction"
                    _,random_result=online.train(r,random_states,control,rng,policy_mode="random")
                    case.close()
                folder=a.out/"batches"/(f"r{r:07d}_random_interaction" if a.interaction_collect_only else f"r{r:07d}_ppo")
                progress_context["batch"]=folder.name
                progress("interaction_collect" if a.interaction_collect_only else "ppo_begin")
                if a.interaction_collect_only:
                    children,online_result=online.train(r,random_states,folder,rng,policy_mode="random")
                else:children,online_result=online.train(r,states if a.success_ppo else history+states,folder,rng)
                case.close(children)
                if random_result is not None and online_result is not None:online_result["random_control"]=random_result
                states.extend(children)
                if not a.interaction_collect_only:online.save(r)
            write(commit,dict(round=r,states=states,transitions=transitions,online_update=online_result,random_requested=int(requested.sum()),wall_seconds=time.time()-start,stable_random=int(valid.sum())))
            if online is not None:
                history.extend(states)
                write(a.out/"online_progress.json",dict(round=r,updates=online.updates,cumulative_ppo_samples=online.samples,
                    cumulative_visual_samples=online.visual.samples,latest=online_result,formal_ready=False))
            progress("round_committed",seconds=round(time.time()-start,2))
            print("RAL_BANK_ROUND",json.dumps(dict(round=r,stable_random=int(valid.sum()),states=len(states),positive=sum(x["label"]=="POSITIVE" for x in states),hard=sum(x["label"]=="HARD_BOUNDED" for x in states),seconds=time.time()-start)),flush=True)
            if a.first_positive and any(b["label"]=="POSITIVE" for b in states):
                winner=next(b for b in states if b["label"]=="POSITIVE")
                write(a.out/"first_positive.json",dict(protocol="ral_first_positive_v1",manifest_sha256=manifest_hash,contract_sha256=contract_hash,
                    controller_revision=config["grasp_controller_revision"],grasp_control_stride=a.grasp_control_stride,round=r,state=winner,config=config))
                report=aggregate();report.update(status="FIRST_POSITIVE_FOUND",first_positive_state_id=winner["state_id"],first_positive_object=winner["object_id"])
                write(a.out/"summary.json",report)
                print("RAL_FIRST_POSITIVE",winner["object_id"],winner["state_id"],flush=True)
                return 0
            if r==0 or (r+1)%a.index_every==0 or r+1==a.rounds:aggregate()
        report=aggregate();report["status"]=("COLLECTION_PAUSED" if collection_stop else "FIRST_POSITIVE_NOT_FOUND" if a.first_positive else "COLLECTION_COMPLETE")
        if collection_stop:report["stop_reason"]=collection_stop
        write(a.out/"summary.json",report)
        return 0
    finally:
        try:case.close(reason="interrupted_or_finished")
        finally:
            if proc is not None and proc.poll() is None:
                try:proc.stdin.write('{"stop":true}\n');proc.stdin.flush();proc.wait(timeout=10)
                except Exception:proc.kill();proc.wait()
            if log is not None:log.close()
