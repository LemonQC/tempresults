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
from ral_action_transfer import assess_support_transfer, quat_wxyz_to_matrix, transfer_support_tangent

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
    progress_context=dict(round=None,batch=None)
    object_motion_reference=None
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
    def drop(rng,r,requested=None):
        if a.drop_mode=="so3":
            q=t(rng.normal(size=(n,4)));q=q/q.norm(dim=1,keepdim=True)
        else:q=discovery_quats(rng,r)
        p=o.clone();p[:,0]+=.56;p[:,:2]+=t(rng.uniform(-.045,.045,(n,2)))
        x=quat_apply(q[:,None].expand(-1,8,-1),corners)
        # Low release retains proposed support faces more often; every fourth
        # support sweep still uses a high unrestricted SO(3) release.
        release=.008 if a.drop_mode=="support" and r%4!=3 else .08
        p[:,2]=release-x[:,:,2].amin(1)
        reset(torch.cat((p,q),1),settle=80)
        return wait_settled(allmask if requested is None else requested)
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
        """Preplan continuous Cartesian segments before moving.
        Finger/table clearance, target contact and candidate-wide object motion
        are monitored; this is not a full mesh collision checker."""
        nonlocal targets
        case.mark(name+" | Cartesian planned")
        start=time.monotonic()
        p0,q0,_=ctl.tcp_pose();current=robot.data.joint_pos[:,ctl.arm_ids].clone()
        qg=torch.where((q0*gq).sum(1,keepdim=True)<0,-gq,gq)
        distance=(gp-p0).norm(dim=1);angle=orientation_error(qg,q0).norm(dim=1)
        needed=torch.maximum((distance/.025).ceil(),(angle/.15).ceil())
        segments=max(1,min(48,int(needed[active].max().item()))) if bool(active.any()) else 1
        ids=torch.arange(n,device=device)
        max_plan_segments=96
        plan_attempts=[]
        plan_records=[]
        goals=[]
        planned=active.clone()
        attempt=0
        while True:
            attempt+=1
            planned=active.clone()
            prev=current.clone()
            p_prev=p0.clone()
            goals=[]
            attempt_records=[]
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
                prior=planned.clone()
                ik_fail=prior&~ok
                branch_fail=prior&ok&(branch>=.45)
                clearance_fail=prior&ok&(clear<.002)
                line_fail=prior&ok&(line_error>=.012)
                good=prior&ok&(branch<.45)&(clear>=.002)&(line_error<.012)
                attempt_records.append(dict(
                    attempt=attempt,segment=j,ik_solved=cpu(ok),joint_step_rad=cpu(branch),
                    planned_min_finger_z_m=cpu(clear),planned_line_error_m=cpu(line_error),
                    ik_position_error_m=cpu(pe),ik_rotation_error_rad=cpu(ae),accepted=cpu(good),
                    reject_ik=cpu(ik_fail),reject_joint_branch=cpu(branch_fail),
                    reject_finger_clearance=cpu(clearance_fail),reject_cartesian_line=cpu(line_fail)))
                planned=good
                goals.append((goal.clone(),pp.clone(),qq.clone()))
                prev=torch.where(planned[:,None],goal,prev);p_prev=pp
                if not bool(planned.any()):break
            plan_records.extend(attempt_records)
            plan_attempts.append(dict(attempt=attempt,segments=segments,
                active_worlds=int(active.sum()),planned_worlds=int(planned.sum()),
                failed_worlds=int((active&~planned).sum()),max_plan_segments=max_plan_segments))
            if bool((~active|planned).all()) or segments>=max_plan_segments or attempt>=8:
                break
            segments=min(max_plan_segments,segments*2)
        progress(name,controller="cartesian_joint",active=int(active.sum()),planned=int(planned.sum()),segments=segments)
        live=planned.clone()
        min_z=torch.full((n,),float("inf"),device=device)
        peak_contact=torch.zeros(n,device=device)
        peak_contact_sides=torch.zeros((n,2),device=device)
        first_contact_step=torch.full((n,),-1,dtype=torch.long,device=device)
        contact_samples=[]
        samples=[]
        steps=0
        endpoint_servo_steps=0
        object_start=(object_motion_reference.clone() if object_motion_reference is not None else world_pose().clone())
        max_object_displacement=torch.zeros(n,device=device)
        max_object_rotation_displacement=torch.zeros(n,device=device)
        for j,(goal,pp,qq) in enumerate(goals):
            if not bool(live.any()):break
            cur=robot.data.joint_pos[:,ctl.arm_ids].clone();delta=goal-cur
            seg_start,_,_=ctl.tcp_pose();seg_start=seg_start.clone()
            seg_vector=pp-seg_start;seg_sq=seg_vector.square().sum(1).clamp_min(1e-10)
            peak_path_error=torch.zeros(n,device=device)
            dur=(delta.abs().amax(1)*1.5/(.7*a.cartesian_speed_scale*dt)).ceil().long().clamp(8,720)
            dur=torch.where(live,dur,torch.zeros_like(dur))
            streak=torch.zeros(n,dtype=torch.long,device=device)
            for k in range(int(dur.max())+80):
                now,rot,offset=ctl.tcp_pose();z=clearance(now,rot);min_z=torch.minimum(min_z,z)
                along=((now-seg_start)*seg_vector).sum(1)/seg_sq
                nearest=seg_start+along.clamp(0.,1.)[:,None]*seg_vector
                path_error=(now-nearest).norm(dim=1);peak_path_error=torch.maximum(peak_path_error,path_error)
                live&=torch.isfinite(now).all(1)&torch.isfinite(rot).all(1)&(z>=-.001)&(path_error<.012)
                f=((k+1)/dur.clamp_min(1)).clamp(0.,1.)[:,None];f=f*f*(3-2*f)
                ref=cur+f*delta
                targets=torch.where(live[:,None],ref,robot.data.joint_pos[:,ctl.arm_ids])
                tracking_probe=(k%16==0 and joint_ik is not None)
                if tracking_probe:
                    pre_tcp=now.clone();pre_tcp_quat=rot.clone()
                    pre_q=robot.data.joint_pos[:,ctl.arm_ids].clone()
                    pre_position_error=(pp-now).norm(dim=1)
                    pre_rotation_error=orientation_error(qq,rot).norm(dim=1)
                    pre_jac=ctl.jacobian(offset)
                robot.set_joint_position_target(targets,joint_ids=ctl.arm_ids);physics();steps+=1
                now,rot,_=ctl.tcp_pose()
                post_z=clearance(now,rot);min_z=torch.minimum(min_z,post_z)
                post_along=((now-seg_start)*seg_vector).sum(1)/seg_sq
                post_nearest=seg_start+post_along.clamp(0.,1.)[:,None]*seg_vector
                post_path_error=(now-post_nearest).norm(dim=1)
                peak_path_error=torch.maximum(peak_path_error,post_path_error)
                live&=torch.isfinite(now).all(1)&torch.isfinite(rot).all(1)&(post_z>=-.001)&(post_path_error<.012)
                pe=(now-pp).norm(dim=1);ae=orientation_error(qq,rot).norm(dim=1)
                hit=live&(k+1>=dur)&(pe<.004)&(ae<.04)
                streak=torch.where(hit,streak+1,torch.zeros_like(streak))
                object_now=world_pose()
                obj_disp=(object_now[:,:3]-object_start[:,:3]).norm(dim=1)
                obj_rot=orientation_error(object_now[:,3:7],object_start[:,3:7]).norm(dim=1)
                max_object_displacement=torch.maximum(max_object_displacement,obj_disp)
                max_object_rotation_displacement=torch.maximum(max_object_rotation_displacement,obj_rot)
                if steps%16==0 and bool(live.any()):
                    sampled_forces=forces(live)
                    peak_contact_sides=torch.maximum(peak_contact_sides,sampled_forces)
                    peak_contact=torch.maximum(peak_contact,sampled_forces.amax(1))
                    contacted=(sampled_forces>.1).any(1)
                    first_contact_step=torch.where((first_contact_step<0)&contacted,
                        torch.full_like(first_contact_step,steps),first_contact_step)
                    contact_samples.append(dict(step=steps,forces_n=cpu(sampled_forces),
                        object_displacement_m=cpu(obj_disp),object_rotation_displacement_rad=cpu(obj_rot)))
                if name in ("pregrasp","approach"):
                    live&=obj_disp<=.025
                if trace is not None and k%4==0:
                    sampled_forces=forces(live)
                    peak_contact_sides=torch.maximum(peak_contact_sides,sampled_forces)
                    peak_contact=torch.maximum(peak_contact,sampled_forces.amax(1))
                    trace.append(dict(phase=name,step=steps,tcp_local=cpu(now-o),tcp_quat=cpu(rot),object_pose_local=cpu(local_pose()),valid=cpu(live)))
                if k%16==0:
                    actual_q=robot.data.joint_pos[:,ctl.arm_ids].clone()
                    tracking_diag=None
                    if tracking_probe:
                        actual_joint_delta=actual_q-pre_q
                        actual_tcp_delta=now-pre_tcp
                        actual_tcp_rotation_delta=orientation_error(rot,pre_tcp_quat)
                        jacobian_actual_delta=(pre_jac@actual_joint_delta.unsqueeze(-1)).squeeze(-1)
                        jacobian_command_delta=(pre_jac@(targets-pre_q).unsqueeze(-1)).squeeze(-1)
                        model_p_before,model_q_before,model_jac=joint_ik.fk(pre_q,ids)
                        model_p_after,model_q_after,_=joint_ik.fk(actual_q,ids)
                        singular=torch.linalg.svdvals(pre_jac)
                        tracking_diag=dict(
                            pre_position_error_m=cpu(pre_position_error),
                            post_position_error_m=cpu(pe),
                            actual_position_progress_m=cpu(pre_position_error-pe),
                            pre_rotation_error_rad=cpu(pre_rotation_error),
                            post_rotation_error_rad=cpu(ae),
                            actual_rotation_progress_rad=cpu(pre_rotation_error-ae),
                            commanded_joint_delta_rad=cpu(targets-pre_q),
                            actual_joint_delta_rad=cpu(actual_joint_delta),
                            predicted_tcp_delta_from_command=cpu(jacobian_command_delta),
                            predicted_tcp_delta_from_actual=cpu(jacobian_actual_delta),
                            actual_tcp_delta_world_m=cpu(actual_tcp_delta),
                            actual_tcp_rotation_delta_world_rad=cpu(actual_tcp_rotation_delta),
                            jacobian_prediction_position_residual_m=cpu(actual_tcp_delta-jacobian_actual_delta[:,:3]),
                            jacobian_prediction_rotation_residual_rad=cpu(actual_tcp_rotation_delta-jacobian_actual_delta[:,3:]),
                            physx_vs_model_jacobian_relative_error=cpu(
                                (pre_jac-model_jac).norm(dim=(1,2))/model_jac.norm(dim=(1,2)).clamp_min(1e-9)),
                            jacobian_singular_values=cpu(singular),
                            jacobian_condition_number=cpu(singular[:,0]/singular[:,-1].clamp_min(1e-9)),
                            model_position_error_before_m=cpu((pp-(model_p_before+o)).norm(dim=1)),
                            model_position_error_after_actual_m=cpu((pp-(model_p_after+o)).norm(dim=1)),
                            model_rotation_error_before_rad=cpu(orientation_error(qq,model_q_before).norm(dim=1)),
                            model_rotation_error_after_actual_rad=cpu(orientation_error(qq,model_q_after).norm(dim=1)))
                    samples.append(dict(segment=j+1,step=steps,controller="joint_position_interpolation",
                        position_error_m=cpu(pe),rotation_error_rad=cpu(ae),path_error_m=cpu(peak_path_error),
                        reference=cpu(ref),actual=cpu(actual_q),
                        joint_position_error_rad=cpu(ref-actual_q),
                        tracking_diagnostics=tracking_diag,
                        velocity_radps=cpu(robot.data.joint_vel[:,ctl.arm_ids]),
                        estimated_computed_effort_nm=cpu(robot.data.computed_torque[:,ctl.arm_ids]),
                        estimated_applied_effort_nm=cpu(robot.data.applied_torque[:,ctl.arm_ids])))
                if bool((~live|(streak>=3)).all()):break

            reached_initial=live&(streak>=3)
            correction_live=live&~reached_initial
            correction_streak=torch.zeros(n,dtype=torch.long,device=device)
            correction_steps=0
            before_correction=(ctl.tcp_pose()[0]-pp).norm(dim=1)
            for c in range(96):
                if not bool(correction_live.any()):break
                now,rot,offset=ctl.tcp_pose()
                ep=pp-now;er=orientation_error(qq,rot)
                pe=ep.norm(dim=1);ae=er.norm(dim=1);z=clearance(now,rot)
                along=((now-seg_start)*seg_vector).sum(1)/seg_sq
                nearest=seg_start+along.clamp(0.,1.)[:,None]*seg_vector
                path_error=(now-nearest).norm(dim=1)
                peak_path_error=torch.maximum(peak_path_error,path_error)
                valid=(torch.isfinite(now).all(1)&torch.isfinite(rot).all(1)&
                    torch.isfinite(pe)&torch.isfinite(ae)&(z>=-.001)&(path_error<.012))
                correction_live&=valid
                object_now=world_pose()
                obj_disp=(object_now[:,:3]-object_start[:,:3]).norm(dim=1)
                obj_rot=orientation_error(object_now[:,3:7],object_start[:,3:7]).norm(dim=1)
                max_object_displacement=torch.maximum(max_object_displacement,obj_disp)
                max_object_rotation_displacement=torch.maximum(max_object_rotation_displacement,obj_rot)
                if name in ("pregrasp","approach"):
                    correction_live&=obj_disp<=.025
                hit=correction_live&(pe<.004)&(ae<.04)
                correction_streak=torch.where(hit,correction_streak+1,torch.zeros_like(correction_streak))
                pending=correction_live&(correction_streak<3)
                if not bool(pending.any()):break
                jac=ctl.jacobian(offset);jt=jac.transpose(1,2)
                solution,info=torch.linalg.solve_ex(
                    jac@jt+.05**2*ctl.eye,
                    torch.cat((ep*.20,er*.15),1).unsqueeze(-1))
                dq_raw=(jt@solution).squeeze(-1)
                dq_clamped=torch.nan_to_num(dq_raw,nan=0.,posinf=0.,neginf=0.).clamp(-.008,.008)
                solve_ok=(info==0)&torch.isfinite(dq_raw).all(1)
                correction_live&=(~pending|solve_ok)
                pending=correction_live&(correction_streak<3)
                cur=robot.data.joint_pos[:,ctl.arm_ids].clone()
                pre_tcp=now.clone();pre_tcp_quat=rot.clone()
                pre_position_error=pe.clone();pre_rotation_error=ae.clone()
                proposed=cur+dq_clamped
                proposed=torch.maximum(torch.minimum(proposed,lim[...,1]),lim[...,0])
                commanded=torch.where(pending[:,None],proposed,cur)
                commanded_delta=commanded-cur
                targets=commanded
                robot.set_joint_position_target(commanded,joint_ids=ctl.arm_ids)
                physics();steps+=1;correction_steps+=1;endpoint_servo_steps+=1
                now,rot,_=ctl.tcp_pose()
                post_z=clearance(now,rot);min_z=torch.minimum(min_z,post_z)
                post_along=((now-seg_start)*seg_vector).sum(1)/seg_sq
                post_nearest=seg_start+post_along.clamp(0.,1.)[:,None]*seg_vector
                post_path_error=(now-post_nearest).norm(dim=1)
                peak_path_error=torch.maximum(peak_path_error,post_path_error)
                correction_live&=torch.isfinite(now).all(1)&torch.isfinite(rot).all(1)&(post_z>=-.001)&(post_path_error<.012)
                pe=(now-pp).norm(dim=1);ae=orientation_error(qq,rot).norm(dim=1)
                if correction_steps%16==0 or c==95:
                    actual_q=robot.data.joint_pos[:,ctl.arm_ids].clone()
                    actual_joint_delta=actual_q-cur
                    actual_tcp_delta=now-pre_tcp
                    actual_tcp_rotation_delta=orientation_error(rot,pre_tcp_quat)
                    jacobian_actual_delta=(jac@actual_joint_delta.unsqueeze(-1)).squeeze(-1)
                    jacobian_command_delta=(jac@commanded_delta.unsqueeze(-1)).squeeze(-1)
                    servo_diag=dict(
                        pre_position_error_m=cpu(pre_position_error),
                        post_position_error_m=cpu(pe),
                        actual_position_progress_m=cpu(pre_position_error-pe),
                        pre_rotation_error_rad=cpu(pre_rotation_error),
                        post_rotation_error_rad=cpu(ae),
                        actual_rotation_progress_rad=cpu(pre_rotation_error-ae),
                        dls_raw_joint_delta_rad=cpu(dq_raw),
                        commanded_joint_delta_rad=cpu(commanded_delta),
                        actual_joint_delta_rad=cpu(actual_joint_delta),
                        predicted_tcp_delta_from_command=cpu(jacobian_command_delta),
                        predicted_tcp_delta_from_actual=cpu(jacobian_actual_delta),
                        actual_tcp_delta_world_m=cpu(actual_tcp_delta),
                        actual_tcp_rotation_delta_world_rad=cpu(actual_tcp_rotation_delta),
                        jacobian_prediction_position_residual_m=cpu(actual_tcp_delta-jacobian_actual_delta[:,:3]),
                        jacobian_prediction_rotation_residual_rad=cpu(actual_tcp_rotation_delta-jacobian_actual_delta[:,3:]))
                    if joint_ik is not None:
                        model_p_before,model_q_before,model_jac=joint_ik.fk(cur,ids)
                        model_p_after,model_q_after,_=joint_ik.fk(cur+commanded_delta,ids)
                        singular=torch.linalg.svdvals(jac)
                        servo_diag.update(dict(
                            physx_vs_model_jacobian_relative_error=cpu(
                                (jac-model_jac).norm(dim=(1,2))/model_jac.norm(dim=(1,2)).clamp_min(1e-9)),
                            jacobian_singular_values=cpu(singular),
                            jacobian_condition_number=cpu(singular[:,0]/singular[:,-1].clamp_min(1e-9)),
                            model_position_error_before_m=cpu((pp-(model_p_before+o)).norm(dim=1)),
                            model_position_error_after_command_m=cpu((pp-(model_p_after+o)).norm(dim=1)),
                            model_rotation_error_before_rad=cpu(orientation_error(qq,model_q_before).norm(dim=1)),
                            model_rotation_error_after_command_rad=cpu(orientation_error(qq,model_q_after).norm(dim=1))))
                    samples.append(dict(segment=j+1,step=steps,controller="damped_least_squares_endpoint_correction",
                        position_error_m=cpu(pe),rotation_error_rad=cpu(ae),
                        path_error_m=cpu(peak_path_error),reference=cpu(pp),
                        actual=cpu(actual_q),command=cpu(commanded),
                        joint_position_error_rad=cpu(commanded-actual_q),
                        velocity_radps=cpu(robot.data.joint_vel[:,ctl.arm_ids]),
                        estimated_computed_effort_nm=cpu(robot.data.computed_torque[:,ctl.arm_ids]),
                        estimated_applied_effort_nm=cpu(robot.data.applied_torque[:,ctl.arm_ids]),
                        servo_diagnostics=servo_diag))
                object_now=world_pose()
                obj_disp=(object_now[:,:3]-object_start[:,:3]).norm(dim=1)
                obj_rot=orientation_error(object_now[:,3:7],object_start[:,3:7]).norm(dim=1)
                max_object_displacement=torch.maximum(max_object_displacement,obj_disp)
                max_object_rotation_displacement=torch.maximum(max_object_rotation_displacement,obj_rot)
                if steps%16==0 and bool(correction_live.any()):
                    sampled_forces=forces(correction_live)
                    peak_contact_sides=torch.maximum(peak_contact_sides,sampled_forces)
                    peak_contact=torch.maximum(peak_contact,sampled_forces.amax(1))
                    contacted=(sampled_forces>.1).any(1)
                    first_contact_step=torch.where((first_contact_step<0)&contacted,
                        torch.full_like(first_contact_step,steps),first_contact_step)
                    contact_samples.append(dict(step=steps,forces_n=cpu(sampled_forces),
                        object_displacement_m=cpu(obj_disp),object_rotation_displacement_rad=cpu(obj_rot)))
                if name in ("pregrasp","approach"):
                    correction_live&=obj_disp<=.025
            corrected=correction_live&(correction_streak>=3)
            segment_success=reached_initial|corrected
            live&=segment_success
            endpoint_now,endpoint_quat,_=ctl.tcp_pose()
            endpoint_error_after=(endpoint_now-pp).norm(dim=1)
            endpoint_rotation_after=orientation_error(qq,endpoint_quat).norm(dim=1)
            samples.append(dict(segment=j+1,step=steps,segment_complete=True,success=cpu(live),
                peak_path_error_m=cpu(peak_path_error),endpoint_correction_steps=correction_steps,
                endpoint_correction_success=cpu(corrected),
                endpoint_error_before_correction_m=cpu(before_correction),
                endpoint_error_after_correction_m=cpu(endpoint_error_after),
                endpoint_rotation_error_after_correction_rad=cpu(endpoint_rotation_after),
                endpoint_correction_progress_m=cpu(before_correction-endpoint_error_after),
                endpoint_correction_stagnated=cpu(correction_live&~corrected&(correction_steps>=96)&((before_correction-endpoint_error_after)<.001))))
        pp,qq,_=ctl.tcp_pose();pe=(pp-gp).norm(dim=1);ae=orientation_error(gq,qq).norm(dim=1)
        result=live&(pe<.006)&(ae<.05)&(clearance(pp,qq)>=-.001)
        final_object_pose=world_pose()
        final_object_displacement=(final_object_pose[:,:3]-object_start[:,:3]).norm(dim=1)
        final_object_rotation_displacement=orientation_error(final_object_pose[:,3:7],object_start[:,3:7]).norm(dim=1)
        return result,dict(phase=name,controller="cartesian_joint",steps=steps,success=cpu(result),plan_success=cpu(planned),
            planned_segments=segments,plan_attempts=plan_attempts,plan_records=plan_records,
            endpoint_servo_steps=endpoint_servo_steps,tracking_samples=samples,min_finger_z_m=cpu(min_z),
            cartesian_speed_scale=float(a.cartesian_speed_scale),
            final_position_error_m=cpu(pe),final_rotation_error_rad=cpu(ae),target_local=cpu(gp-o),actual_local=cpu(pp-o),
            peak_sampled_target_contact_n=cpu(peak_contact),peak_target_contact_forces_n=cpu(peak_contact_sides),
            first_target_contact_step=cpu(first_contact_step),contact_samples=contact_samples,
            object_displacement_m=cpu(final_object_displacement),
            object_rotation_displacement_rad=cpu(final_object_rotation_displacement),
            max_object_displacement_m=cpu(max_object_displacement),
            max_object_rotation_displacement_rad=cpu(max_object_rotation_displacement),
            object_motion_abort_threshold_m=.025,wall_seconds=time.monotonic()-start)
    def joint_grasp_phase(name,gp,gq,active,trace=None):
        if a.tensor_executor:
            from ral_isaac_tensor_executor import TensorExecutor
            executor=TensorExecutor(robot,ctl,joint_ik,o,physics,dt,contact_fn=forces,object_pose_fn=world_pose,object_reference_fn=lambda: object_motion_reference)
            case.mark(name+" | tensor motion")
            result,diag=executor.move(name,gp,gq,active,linear=name!="pregrasp")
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
                 action_spec_sha256=sha(a.action_spec) if a.action_spec else None,
                 amplitude_scales=list(a.amplitude_scales) if a.action_spec else None,
                robot_dynamics=a.robot_dynamics,graspnet_collision_thresh=a.graspnet_collision_thresh,archive_mode=a.archive_mode,keep_rgbd=a.keep_rgbd,checkpoint=str(a.graspnet_checkpoint.resolve()),
                label_definition="positive=physical lift+bilateral hold; hard=bounded eligible candidates tried with physical failure only; unknown separate",
                coordinate="local environment XYZ, WXYZ quaternion",formal_ready=False)
    if getattr(a,"retain_audit_observations",False):
        config["retain_audit_observations"]=True
    if a.cartesian_plan:
        config["grasp_controller_revision"]="joint_cartesian_path_v4_runtime_audit"
        config["cartesian_plan"]=True
        config["cartesian_speed_scale"]=float(a.cartesian_speed_scale)
        config["cartesian_plan_refinement"]="adaptive_doubling_initial48_max96_v2"
        config["cartesian_runtime_servo_audit"]="physx_vs_model_jacobian_and_predicted_actual_delta_v1"
        if getattr(a,"contact_counterfactual",False):
            config["contact_counterfactual_protocol"]="parked_target_same_candidate_motion_only_v1"
        config["cartesian_plan_initial_segments"]=48
        config["cartesian_plan_max_segments"]=96
        config["cartesian_plan_max_attempts"]=8
        config["cartesian_endpoint_servo_steps"]=96
        config["cartesian_contact_sample_stride"]=16
        config["cartesian_object_motion_abort_m"]=.025
    if getattr(a,"fexec_policy_spec",None) is not None:
        config["fexec_policy_spec_sha256"]=sha(a.fexec_policy_spec)
    if a.from_positive or a.action_spec:
        config["physical_transition_protocol"]="joint_cartesian_contact_sweep_v1" if a.grasp_controller=="joint" else "cartesian_contact_sweep_v1"
    if a.action_spec:
        config["action_sweep_protocol"]="support_tangent_fixed_start_scaled_displacement_v1" if a.from_positive is not None else "fixed_start_direction_scaled_displacement_v1"
        config["action_sweep_frame"]="support_tangent_object_frame_v1" if a.from_positive is not None else "source_environment_local"
        if a.from_positive is not None:config["action_transfer_preflight"]="asset_support_corridor_plus_continuous_joint_ik_v1"
    if a.tensor_executor:
        config["grasp_controller_revision"]="tensor_free_transit_cartesian_v3_adaptive_servo_contact"
        config["proposal_repeats"]=a.proposal_repeats
        config["tensor_plan_refinement"]="adaptive_doubling_initial48_max96_v2"
        config["tensor_plan_initial_segments"]=48
        config["tensor_plan_max_segments"]=96
        config["tensor_plan_max_attempts"]=8
        config["tensor_endpoint_servo_steps"]=96
        config["tensor_contact_sample_stride"]=16
        config["tensor_object_motion_abort_m"]=.025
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
                    physical_reverse_attempts=sum(read(f).get("physical_reverse_requested",0) for f in done_dir.glob("round_*.json")),
                    physical_reverse_accepted=sum(read(f).get("physical_reverse_accepted",0) for f in done_dir.glob("round_*.json")),
                    states=len(records),positive=len(pos),hard=len(hard),unknown=len(other),
                    transitions=len(transitions),paired_hard=sum(r["source"]=="physical_reverse" for r in hard),
                    random_reset_paired_hard=sum(tr["kind"]=="random_pose_reset" and tr.get("child_label")=="HARD_BOUNDED" for tr in transitions),
                    stable_seed_states=sum(r["source"]=="seed_pose" for r in records),seed_search_attempts=sum(read(f).get("seed_requested",0) for f in done_dir.glob("round_*.json")),
                    object_counts=counts,pose_bin_note="approximate 2cm XYZ and quaternion-component bins; not symmetry-aware",
                    formal_ready=False,physics_world_steps_this_process=stats["physics_steps"],candidate_attempts_this_process=stats["candidate_attempts"])
        write(a.out/"summary.json",report)
        print("RAL_BANK_PROGRESS",json.dumps({k:v for k,v in report.items() if k!="object_counts"}),flush=True)
        return report
    # Start GraspNet only when a path actually requests fresh inference.
    # Recorded-candidate/positive replay must remain independent of that runtime.
    proc=None
    log=None
    def start_graspnet_daemon():
        nonlocal proc,log
        if proc is not None:
            if proc.poll() is not None:raise daemon_exit_error()
            return
        env=os.environ.copy()
        for k in ("PYTHONPATH","PYTHONHOME","LD_LIBRARY_PATH","LD_PRELOAD"):env.pop(k,None)
        env["PATH"]=str(a.graspnet_python.resolve().parent)+":"+env.get("PATH","")
        worker_lib=a.graspnet_python.absolute().parent.parent/"lib"
        if worker_lib.is_dir():env["LD_LIBRARY_PATH"]=str(worker_lib)
        worker=Path(__file__).with_name("ral_isaac_graspnet_daemon.py").resolve()
        cmd=[str(a.graspnet_python.absolute()),str(worker),"--graspnet-root",str(a.graspnet_root.resolve()),
             "--graspnet-checkpoint",str(a.graspnet_checkpoint.resolve()),"--graspnet-device",a.device,"--graspnet-collision-thresh",str(a.graspnet_collision_thresh),"--grasp-budget",str(a.grasp_budget),"--infer-batch-size",str(a.infer_batch_size)]
        log=(a.out/"graspnet_daemon.log").open("a")
        proc=subprocess.Popen(cmd,env=env,stdin=subprocess.PIPE,stdout=log,stderr=subprocess.STDOUT,text=True)
        print("RAL_GRASPNET_DAEMON_STARTED",flush=True)
    def daemon_exit_error():
        rc=proc.poll()
        try:
            log.flush()
            tail="\n".join(Path(log.name).read_text(errors="replace").splitlines()[-40:])
        except Exception as exc:
            tail="(could not read daemon log: "+repr(exc)+")"
        return RuntimeError("GraspNet daemon exited (returncode="+str(rc)+"); log="+str(log.name)+"; tail:\n"+tail)
    def predict(folder,seed):
        start_graspnet_daemon()
        output=(folder/"graspnet_candidates.json").resolve()
        if output.exists():output.unlink()
        if proc.poll() is not None:raise daemon_exit_error()
        proc.stdin.write(json.dumps(dict(input=str((folder/"clouds").resolve()),output=str(output),seed=seed))+"\n");proc.stdin.flush()
        deadline=time.monotonic()+900
        while not output.exists():
            if proc.poll() is not None:raise daemon_exit_error()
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
        if a.archive_mode in ("full","labeled"):rgbfolder.mkdir(exist_ok=True)
        # No stale input files from incomplete previous attempts.
        for f in clouds.glob("env_*.npz"):f.unlink()
        for _ in range(4):sim.render()
        mn,mx=bounds(snap["pose"]);refs={};obs=[]
        for i,e in enumerate(envs):
            if not bool(valid[i]):continue
            prefix=f"/World/envs/env_{e:06d}/Object"
            pts=[];colors=[];scene=[];ref=None;viewdata={}
            for name in ("wrist","external"):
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
                # Preserve surrounding scene geometry separately from the target.
                # This is required by candidate-conditioned execution prediction;
                # the target mask comes from simulator instance segmentation.
                scene_pc=world[crop&~mask]
                if len(scene_pc)>4096:
                    scene_pc=scene_pc[np.linspace(0,len(scene_pc)-1,4096,dtype=np.int64)]
                if name=="wrist":scene.append(scene_pc[::2])
                meta=dict(points=len(pc),scene_points=len(scene_pc),alignment=alignment,intrinsics=K.tolist(),position_local=(pos-o[i].cpu().numpy()).tolist(),rotation_ros=R.tolist())
                obs.append(dict(env=e,camera=name,**meta));viewdata[name]=meta
                if a.archive_mode in ("full","labeled"):
                    payload=dict(target_points_local=(pc-o[i].cpu().numpy()).astype(np.float32),
                                 scene_points_local=(scene_pc-o[i].cpu().numpy()).astype(np.float32),
                                 target_rgb=rgbpc,intrinsics=K,camera_position_world=pos,camera_to_world_R=R)
                    if a.keep_rgbd:payload.update(rgb=rgb,depth_m=depth,segmentation=seg,target_mask=mask)
                    np.savez_compressed(rgbfolder/f"env_{e:06d}_{name}.npz",**payload)
            if ref is not None and sum(map(len,pts))>=128 and sum(map(len,scene))>=128:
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
        def fail(reason):reject[reason]+=1
        for rank,g in enumerate(entry.get("candidates",[])):
            g=np.asarray(g);G=Rcam@g[4:13].reshape(3,3);d=G[:,0]
            R=G[:,[1,2,0]]@np.diag([-1.,-1.,1.]);p=pos+Rcam@g[13:16]+(g[3]-.0165)*d
            if not np.isfinite(p).all() or not np.isfinite(R).all() or abs(np.linalg.det(R)-1)>.01:
                fail("invalid_transform");continue
            z=float((finger.cpu().numpy()@R.T+p)[:,2].min())
            if d[2]>-a.min_down:fail("approach_direction");continue
            if z<.004:fail("finger_clearance");continue
            if p[2]>.28:fail("tcp_height");continue
            Ralt=R@np.diag([-1.,-1.,1.]);now=matrix_from_quat(homeq).cpu().numpy()
            if np.trace(now.T@Ralt)>np.trace(now.T@R):R=Ralt
            options.append(dict(rank=rank+1,score=float(g[0]),width_m=float(g[1]),tcp=p.tolist(),rotation=R.tolist(),approach=d.tolist(),finger_clearance_m=z))
        options.sort(key=lambda b:(-b["approach"][2] if a.candidate_policy=="vertical" else b["score"],b["score"]),reverse=True)
        if audit is not None:audit.update(input_count=len(entry.get("candidates",[])),rejected_first_reason=reject,eligible_before_top_k=len(options),returned_count=min(len(options),a.top_k))
        return options[:a.top_k]
    def evaluate(folder,valid,kind,parent_ids,seed,settle_report,regression_candidate=None,manual_candidates=None,policy_ranker=None,rank_mask=None,attempt_budget=None,shared_direct=False):
        nonlocal object_motion_reference
        folder.mkdir(parents=True,exist_ok=True)
        progress_context["batch"]=folder.name
        progress("observe",stable_worlds=int(valid.sum()))
        write(folder/"settling.json",settle_report)
        if not bool((~valid|torch.tensor(settle_report["accepted"],device=device,dtype=torch.bool)).all()):raise RuntimeError("Unsettled state reached grasp evaluator")
        case.mark("stable: capture wrist and external RGB-D")
        snap=snapshot();refs,obs=observe(folder,valid,snap)
        case.mark("recorded candidate replay" if regression_candidate is not None else "GraspNet wrist-only inference")
        progress("recorded_candidate_replay" if regression_candidate is not None else "graspnet_inference",wrist_eligible=len(refs))
        infer_start=time.monotonic()
        prediction=(dict(provider=dict(mode="manual_fixture_geometry_only" if manual_candidates is not None else "recorded_candidate_replay_only"),results=[]) if regression_candidate is not None or manual_candidates is not None
                    else predict_ensemble(folder,seed) if refs else dict(provider=None,results=[]))
        progress("graspnet_complete",inference_seconds=round(time.monotonic()-infer_start,2))
        # Only temporary inference inputs created by this call are removed.
        if a.archive_mode=="key":
            for f in (folder/"clouds").glob("env_*.npz"):f.unlink()
        pred={b["env"]:b for b in prediction["results"]}
        tcp,homeq,_=ctl.tcp_pose();tcp=tcp.clone();homeq=homeq.clone()
        options=[];trials=[[] for _ in range(n)];wins=[None]*n;pose_filter_audit={}
        for i,e in enumerate(envs):
            audit={};pose_filter_audit[str(e)]=audit
            options.append(options_for(i,pred.get(e,{}),refs[e],homeq[i],audit) if e in refs else [])
        if manual_candidates is not None:
            options=[manual_candidates[i] if bool(valid[i]) else [] for i in range(n)]
        if regression_candidate is not None:
            if n!=1:raise RuntimeError("Regression must use exactly one world")
            recorded=regression_candidate if isinstance(regression_candidate,list) else [regression_candidate]
            options=[recorded] if bool(valid[0]) else [[]]
        # Candidate TCPs are archived in the same environment-local frame as the
        # object pose and point clouds, avoiding dependence on vector-world offsets.
        for i in range(n):
            for candidate in options[i]:
                if "tcp_local" not in candidate and "tcp" in candidate:
                    candidate["tcp_local"]=(np.asarray(candidate["tcp"],dtype=np.float32)-o[i].cpu().numpy()).tolist()
        if policy_ranker is not None:
            from ral_fexec_policy_v12 import load_points,score_grasps
            from copy import deepcopy
            valid=valid.clone()
            shared_ok=False
            if shared_direct:
                # Both direct arms execute the same env0 proposal geometry.
                # The learner uses the identical pre-action observation.
                shared_ok=bool(valid[0] and valid[1]) and envs[0] in refs and envs[1] in refs
                shared_ok=shared_ok and pred.get(envs[0],{}).get("status")=="PREDICTED"
                if shared_ok:
                    options[1]=deepcopy(options[0])
                    for g in options[1]:g["tcp"]=(np.asarray(g["tcp_local"])+o[1].cpu().numpy()).tolist()
                    pred[envs[1]]=dict(pred[envs[0]])
                else:
                    valid[1]=False
                    options[1]=[]
            for i in range(n):
                if not bool(valid[i]) or not rank_mask[i] or not options[i]:continue
                eid=envs[0] if shared_direct and i==1 else envs[i]
                pc=load_points(folder/"rgbd"/f"env_{eid:06d}_wrist.npz")
                scores=score_grasps(policy_ranker,pc,options[i])
                for g,value in zip(options[i],scores):g["fexec_score"]=value
                options[i].sort(key=lambda g:g["fexec_score"],reverse=True)
            write(folder/"policy_order.json",dict(shared_direct=shared_direct,shared_proposals=shared_ok,
                attempt_budget=attempt_budget,rank_mask=rank_mask))
        write(folder/"eligible_candidates.json",dict(options={str(e):v for e,v in zip(envs,options)},top_k=a.top_k,regression_only=regression_candidate is not None,pose_filter_audit=pose_filter_audit))
        max_attempts=max((len(x) for x in options),default=0)
        if attempt_budget is not None:max_attempts=min(max_attempts,int(attempt_budget))
        for k in range(max_attempts):
            want=torch.tensor([bool(valid[i]) and wins[i] is None and k<len(options[i]) for i in range(n)],device=device)
            if not bool(want.any()):break
            progress("candidate_restore",candidate=k+1,max_candidates=a.top_k,worlds=int(want.sum()),positive_so_far=sum(w is not None for w in wins))
            candidate_start=time.monotonic()
            case.mark(f"candidate {k+1}: restore initial state")
            replay,dp,dr,replay_settle=restore(snap,want)
            case.mark(f"candidate {k+1}: physical execution")
            live=want&replay
            gp,gq,_=ctl.tcp_pose();gp=gp.clone();gq=gq.clone()
            direction=torch.zeros_like(gp);direction[:,2]=-1.
            for i in torch.where(want)[0].cpu().tolist():
                b=options[i][k];gp[i]=t(b["tcp"]);gq[i]=quat_from_matrix(t(b["rotation"]));direction[i]=t(b["approach"])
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
            replay_start=None
            if getattr(a,"contact_counterfactual",False):
                start_p,start_q,_=ctl.tcp_pose()
                replay_start=dict(joints=cpu(robot.data.joint_pos.clone()),tcp_local=cpu(start_p-o),
                    tcp_quat=cpu(start_q),object_pose_local=cpu(local_pose()))
            object_motion_reference=before.clone()
            live,d=grasp_phase("pregrasp",gp-.10*direction,gq,live,100);stages.append(d)
            pre_ok=live.clone()
            live,d=grasp_phase("approach",gp,gq,live,80);stages.append(d)
            approach_ok=live.clone()
            after_approach_pose=world_pose()
            moved=(after_approach_pose[:,:3]-before[:,:3]).norm(dim=1)
            moved_rotation=orientation_error(after_approach_pose[:,3:7],before[:,3:7]).norm(dim=1)
            live&=moved<=.025
            close_ok=torch.zeros_like(live);lift_ok=torch.zeros_like(live);run=torch.zeros(n,dtype=torch.long,device=device)
            close_f=torch.zeros((n,2),device=device)
            close_force_trace=[]
            peak_close_forces=torch.zeros((n,2),device=device)
            first_close_contact_step=torch.full((n,),-1,dtype=torch.long,device=device)
            hold_force_trace=[]
            peak_hold_forces=torch.zeros((n,2),device=device)
            hold_relative_drift=torch.zeros(n,device=device)
            hold_object_lift=torch.zeros(n,device=device)
            if bool(live.any()):
                case.mark(f"candidate {k+1}: close fingers")
                for j in range(160):
                    jaw(.04*max(0.,1.-(j+1)/80.),live);physics()
                    if j%16==15 or j==159:
                        sampled_close_forces=forces(live)
                        peak_close_forces=torch.maximum(peak_close_forces,sampled_close_forces)
                        contacted=(sampled_close_forces>.1).any(1)
                        first_close_contact_step=torch.where(
                            (first_close_contact_step<0)&contacted,
                            torch.full_like(first_close_contact_step,j+1),first_close_contact_step)
                        close_pose_now=world_pose()
                        close_force_trace.append(dict(step=j+1,forces_n=cpu(sampled_close_forces),
                            object_displacement_m=cpu((close_pose_now[:,:3]-before[:,:3]).norm(dim=1)),
                            object_rotation_displacement_rad=cpu(orientation_error(close_pose_now[:,3:7],before[:,3:7]).norm(dim=1))))
                close_f=forces(live);live&=(close_f>.1).all(1);close_ok=live.clone()
                if bool(live.any()):
                    lift=gp.clone();lift[:,2]+=.10
                    live,d=grasp_phase("lift",lift,gq,live,90);stages.append(d);lift_ok=live.clone()
                    case.mark(f"candidate {k+1}: physical hold")
                    rel0=None
                    for j in range(80):
                        physics();p,q,_=ctl.tcp_pose();x=world_pose()
                        from ral_isaac_sr5_control import quat_inv
                        rel=quat_apply(quat_inv(q),x[:,:3]-p)
                        if rel0 is None:rel0=rel.clone()
                        hold_relative_drift=(rel-rel0).norm(dim=1)
                        hold_object_lift=x[:,2]-before[:,2]
                        hold_forces=forces(live)
                        peak_hold_forces=torch.maximum(peak_hold_forces,hold_forces)
                        good=live&(hold_object_lift>=.06)&(hold_relative_drift<.012)&(hold_forces>.1).all(1)
                        run=torch.where(good,run+1,torch.zeros_like(run))
                        if j%8==7 or j==79:
                            hold_force_trace.append(dict(step=j+1,forces_n=cpu(hold_forces),
                                object_lift_m=cpu(hold_object_lift),
                                relative_drift_m=cpu(hold_relative_drift),
                                bilateral_contact=cpu((hold_forces>.1).all(1))))
            final=world_pose();success=live&(run>=40)
            def phase_flag(phase_name, env_index, *field_names):
                stage=next((d for d in stages if d.get("phase")==phase_name),None)
                if stage is None:return None
                for field_name in field_names:
                    values=stage.get(field_name)
                    if values is not None and env_index<len(values):
                        return bool(values[env_index])
                return None
            for i in torch.where(want)[0].cpu().tolist():
                # Planning and physical execution are separate failure domains.
                # Cartesian plans expose plan_success; joint IK exposes ik_solved.
                pre_plan=phase_flag("pregrasp",i,"plan_success","ik_solved")
                approach_plan=phase_flag("approach",i,"plan_success","ik_solved")
                lift_plan=phase_flag("lift",i,"plan_success","ik_solved")
                if not bool(replay[i]):
                    status="RESET_MISMATCH"
                elif a.tensor_executor and not bool(preflight[i]):
                    status="PLAN_REJECTED_PREGRASP"
                elif pre_plan is False:
                    status="PLAN_REJECTED_PREGRASP"
                elif float(moved[i])>.025:
                    status="APPROACH_DISPLACED"
                elif not bool(pre_ok[i]):
                    status="TRACKING_FAILED_PREGRASP"
                elif approach_plan is False:
                    status="PLAN_REJECTED_APPROACH"
                elif not bool(approach_ok[i]):
                    status="TRACKING_FAILED_APPROACH"
                elif not bool(close_ok[i]):
                    status="NO_BILATERAL_CONTACT"
                elif lift_plan is False:
                    status="PLAN_REJECTED_LIFT"
                elif not bool(lift_ok[i]):
                    status="TRACKING_FAILED_LIFT"
                elif bool(success[i]):
                    status="PHYSICAL_GRASP_SUCCESS"
                else:
                    status="LIFT_OR_HOLD_FAILED"
                rec=dict(candidate=options[i][k],status=status,physical_success=bool(success[i]),reset_position_error_m=float(dp[i]),
                    reset_rotation_error_rad=float(dr[i]),approach_displacement_m=float(moved[i]),
                    approach_rotation_displacement_rad=float(moved_rotation[i]),close_forces_n=cpu(close_f[i]),
                    peak_close_forces_n=cpu(peak_close_forces[i]),
                    peak_hold_forces_n=cpu(peak_hold_forces[i]),
                    hold_relative_drift_m=float(hold_relative_drift[i]),
                    hold_object_lift_m=float(hold_object_lift[i]),
                    hold_force_trace=[dict(step=x["step"],forces_n=x["forces_n"][i],
                        object_lift_m=x["object_lift_m"][i],relative_drift_m=x["relative_drift_m"][i],
                        bilateral_contact=x["bilateral_contact"][i]) for x in hold_force_trace],
                    first_close_contact_step=int(first_close_contact_step[i]),
                    close_force_trace=[dict(step=x["step"],forces_n=x["forces_n"][i],
                        object_displacement_m=x["object_displacement_m"][i],
                        object_rotation_displacement_rad=x["object_rotation_displacement_rad"][i]) for x in close_force_trace],
                    lift_m=float(final[i,2]-before[i,2]),hold_steps=int(run[i]))
                plan_results={};execution_results={}
                for stage in stages:
                    phase_name=stage.get("phase")
                    if not phase_name:continue
                    plan_values=stage.get("plan_success",stage.get("ik_solved"))
                    execution_values=stage.get("success")
                    if plan_values is not None and i<len(plan_values):
                        plan_results[phase_name]=bool(plan_values[i])
                    if execution_values is not None and i<len(execution_values):
                        execution_results[phase_name]=bool(execution_values[i])
                if getattr(a,"retain_audit_observations",False):
                    fields=("peak_target_contact_forces_n","first_target_contact_step","max_object_displacement_m","max_object_rotation_displacement_rad","final_position_error_m","final_rotation_error_rad")
                    rec["phase_diagnostics"]={stage["phase"]:{key:stage[key][i] for key in fields if isinstance(stage.get(key),list) and i<len(stage[key])} for stage in stages if stage.get("phase")}
                if plan_results:rec["phase_plan_results"]=plan_results
                if execution_results:rec["phase_execution_results"]=execution_results
                failure_stage={
                    "RESET_MISMATCH":"reset",
                    "PLAN_REJECTED_PREGRASP":"pregrasp",
                    "TRACKING_FAILED_PREGRASP":"pregrasp",
                    "PLAN_REJECTED_APPROACH":"approach",
                    "TRACKING_FAILED_APPROACH":"approach",
                    "APPROACH_DISPLACED":"pregrasp_or_approach_object_motion",
                    "NO_BILATERAL_CONTACT":"close",
                    "PLAN_REJECTED_LIFT":"lift",
                    "TRACKING_FAILED_LIFT":"lift",
                    "LIFT_OR_HOLD_FAILED":"hold",
                }.get(status)
                failure_class=("RESET" if status=="RESET_MISMATCH" else
                    "PLANNING" if status.startswith("PLAN_REJECTED_") else
                    "EXECUTION" if status.startswith("TRACKING_FAILED_") else
                    "PHYSICAL_CONTACT" if status=="NO_BILATERAL_CONTACT" else
                    "PHYSICAL_INTERACTION" if status=="APPROACH_DISPLACED" else
                    "PHYSICAL_HOLD" if status=="LIFT_OR_HOLD_FAILED" else
                    "SUCCESS" if status=="PHYSICAL_GRASP_SUCCESS" else "UNKNOWN")
                rec["failure_stage"]=failure_stage
                rec["failure_class"]=failure_class
                if replay_start is not None:rec["counterfactual_replay_start"]=replay_start
                trials[i].append(rec)
                if status!="RESET_MISMATCH":stats["candidate_attempts"]+=1
                if bool(success[i]):wins[i]=rec
            write(folder/f"trial_{k:02d}.json",dict(stages=stages,replay_settling=replay_settle,trials={str(e):trials[i][-1] for i,e in enumerate(envs) if bool(want[i])}))
            progress("candidate_complete",candidate=k+1,seconds=round(time.monotonic()-candidate_start,2),positive_so_far=sum(w is not None for w in wins))
            if a.first_positive and any(w is not None for w in wins):break
        states=[]
        for i,e in enumerate(envs):
            if not bool(valid[i]):continue
            sid=f"{rows[i]['object_id']}:{a.out.parent.name}:{a.out.name}:{a.seed}:{folder.name}:env_{e:06d}"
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
            # Archive a state whenever at least one individual candidate has a
            # physically verified outcome, even if other candidates in this
            # state failed at the controller/reset layer and the state label
            # therefore remains UNKNOWN. The learner filters each trial.
            candidate_labelled=any(
                (b.get("status")=="PHYSICAL_GRASP_SUCCESS" and b.get("physical_success") is True)
                or (b.get("status") in physical_fail and not b.get("physical_success",False))
                for b in trials[i]
            )
            retain=a.archive_mode=="full" or (a.archive_mode=="labeled" and (candidate_labelled or (getattr(a,"retain_audit_observations",False) and e in refs)))
            if a.archive_mode=="labeled" and not retain:
                (folder/"clouds"/f"env_{e:06d}.npz").unlink(missing_ok=True)
                for name in ("external","wrist"):(folder/"rgbd"/f"env_{e:06d}_{name}.npz").unlink(missing_ok=True)
            states.append(dict(state_id=sid,object_id=rows[i]["object_id"],asset_sha256=rows[i]["source_sha256"],
                source=kind,parent_state_id=parent_ids[i],env=e,label=label,pose_local=cpu(lp),joint_pos=cpu(snap["joints"][i]),
                joint_velocity=cpu(snap["jvel"][i]),object_velocity=cpu(snap["vel"][i]),
                current_tcp_local=cpu(tcp[i]-o[i]),current_tcp_quaternion=cpu(homeq[i]),
                grasp_controller_revision=config["grasp_controller_revision"],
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
    def perturb(parent_snap,parents,folder,rng,capture_before=False,fixed_actions=None,action_scales=None):
        requested=torch.tensor([p is not None for p in parents],device=device)
        valid,replay_p,replay_r,replay_settle=restore(parent_snap,requested)
        mask=requested&valid
        p0=world_pose();lo,hi=bounds(p0);center=(lo+hi)*.5
        if capture_before:
            observe(folder/"before",mask,snapshot())
        if fixed_actions is None:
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
        else:
            commands=t(fixed_actions).reshape(n,2,3)
            near=commands[:,0]+o;end=commands[:,1]+o
            d=end-near;d=d/d.norm(dim=1,keepdim=True).clamp_min(1e-8)
            high=near.clone();high[:,2]=torch.maximum(hi[:,2]+.12,torch.full_like(hi[:,2],.25))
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
        p,q,_=ctl.tcp_pose();ret=p.clone();ret[:,2]=torch.maximum(p[:,2],torch.full_like(p[:,2],.29))
        mask,z=move("perturb_retreat",ret,q.clone(),mask,75);stages.append(z)
        mask,z=move("return_observe_home",home_p,down,mask,100);stages.append(z)
        jaw(.04)
        settled,settle_report=wait_settled(mask)
        p1=world_pose();shift=(p1[:,:3]-p0[:,:3]).norm(dim=1);rot=orientation_error(p1[:,3:7],p0[:,3:7]).norm(dim=1)
        ok=settled&(contact_peak>.1)&((shift>.015)|(rot>.12))
        write(folder/"physical_transition_trace.json",dict(stages=stages,samples=trace,replay_settling=replay_settle,post_perturbation_settling=settle_report,replay_position_error_m=cpu(replay_p),replay_rotation_error_rad=cpu(replay_r),
            direction=cpu(d),action_scale=cpu(t(action_scales)) if action_scales is not None else None,
            fixed_actions_local=cpu(t(fixed_actions)) if fixed_actions is not None else None,
            sampled_target_contact_peak_n=cpu(contact_peak),start_tcp_local=cpu(near-o),end_tcp_local=cpu(end-o),shift_m=cpu(shift),rotation_rad=cpu(rot),accepted=cpu(ok),parent_restored=cpu(valid),motion_completed=cpu(mask),settled=cpu(settled),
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
        """Start from a verified positive, optionally transferring a recorded action in object coordinates."""
        action_reference=None;fixed_actions=None;action_scales=None;action_transform=None
        if a.action_spec:
            action_reference=read(a.action_spec)
            if action_reference.get("protocol")!="ral_collection_pair_v1" or not action_reference.get("physical_transition"):
                raise ValueError("Action spec must be a recorded physical ral_collection_pair_v1 transition")
            if action_reference.get("manifest_sha256")!=manifest_hash or action_reference.get("contract_sha256")!=contract_hash:
                raise ValueError("Action template provenance does not match the active manifest and contract")
            if action_reference.get("child",{}).get("label")!="HARD_BOUNDED" or action_reference.get("child",{}).get("physical_success") is not False:
                raise ValueError("Action spec must contain a physically verified bounded-hard child")
            if a.from_positive is not None:
                src=read(a.from_positive)
            else:
                src=dict(protocol="ral_first_positive_v1",manifest_sha256=action_reference.get("manifest_sha256"),
                    contract_sha256=action_reference.get("contract_sha256"),state=action_reference.get("parent"),config=action_reference.get("config"),
                    source_pair_spec=str(a.action_spec),source_pair_spec_sha256=sha(a.action_spec))
        else:
            src=read(a.from_positive)
        if src.get("protocol")!="ral_first_positive_v1" or src["manifest_sha256"]!=manifest_hash or src["contract_sha256"]!=contract_hash:
            raise ValueError("Positive reference provenance mismatch")
        parent=src["state"]
        if a.action_spec:
            action=action_reference.get("physical_action") or {}
            template_parent=action_reference.get("parent")
            if any(k not in action for k in ("start_tcp_local","end_tcp_local","direction")) or not isinstance(action_reference.get("config"),dict) or not isinstance(template_parent,dict):
                raise ValueError("Action spec is missing its parent, controller config, or recorded TCP action")
            if template_parent.get("label")!="POSITIVE" or template_parent.get("physical_success") is not True or not template_parent.get("successful_grasp"):
                raise ValueError("Action template parent is not a physically verified positive")
            if a.from_positive is not None:
                if parent.get("state_id")==template_parent.get("state_id"):
                    raise ValueError("Independent replication requires a different positive state_id from the action template")
                if parent.get("object_id")!=template_parent.get("object_id") or parent.get("asset_sha256")!=template_parent.get("asset_sha256"):
                    raise ValueError("Action template and target positive must use the same GOMP object and exact asset")
            start_template=np.asarray(action.get("start_tcp_local"),dtype=np.float64).reshape(3)
            end_template=np.asarray(action.get("end_tcp_local"),dtype=np.float64).reshape(3)
            direction_template=np.asarray(action.get("direction"),dtype=np.float64).reshape(3)
            delta_template=end_template-start_template
            distance_template=float(np.linalg.norm(delta_template));direction_norm=float(np.linalg.norm(direction_template))
            if not np.isfinite(np.r_[start_template,end_template,direction_template]).all() or distance_template<.05 or direction_norm<1e-6:
                raise ValueError("Action spec has invalid or degenerate TCP sweep geometry")
            if np.linalg.norm(delta_template/distance_template-direction_template/direction_norm)>.02:
                raise ValueError("Action spec direction does not match its recorded TCP endpoints")
            start=start_template.copy();end=end_template.copy();direction=direction_template/direction_norm
            template_pose=np.asarray(template_parent.get("pose_local"),dtype=np.float64).reshape(7)
            if a.from_positive is not None:
                target_pose=np.asarray(parent.get("pose_local"),dtype=np.float64).reshape(7)
                R_template=quat_wxyz_to_matrix(template_pose[3:7])
                R_target=quat_wxyz_to_matrix(target_pose[3:7])
                relative_rotation=R_template.T@R_target
                relative_cos=float(np.clip((np.trace(relative_rotation)-1.)*.5,-1.,1.))
                parent_rotation_delta_deg=float(math.degrees(math.acos(relative_cos)))
                parent_translation_delta_m=float(np.linalg.norm(target_pose[:3]-template_pose[:3]))
                if parent_translation_delta_m<.01 and parent_rotation_delta_deg<5.:
                    raise ValueError("Target Positive is not geometrically distinct enough from the action-template parent")
                transferred=transfer_support_tangent(
                    template_pose,target_pose,start_template,end_template,
                    support_normal=(0.,0.,1.),
                )
                start=np.asarray(transferred["start"],dtype=np.float64)
                end=np.asarray(transferred["end"],dtype=np.float64)
                direction=np.asarray(transferred["direction"],dtype=np.float64)
                action_transform=dict(
                    frame="support_tangent_object_frame_v1",
                    template_parent_state_id=template_parent["state_id"],
                    target_parent_state_id=parent["state_id"],
                    template_parent_pose_local=template_pose.tolist(),
                    target_parent_pose_local=target_pose.tolist(),
                    parent_translation_delta_m=parent_translation_delta_m,
                    parent_rotation_delta_deg=parent_rotation_delta_deg,
                    template_start_tcp_local=start_template.tolist(),
                    template_end_tcp_local=end_template.tolist(),
                    transformed_start_tcp_local=start.tolist(),
                    transformed_end_tcp_local=end.tolist(),
                    transformed_direction=direction.tolist(),
                    transfer_diagnostics=transferred["diagnostics"],
                )
            else:
                action_transform=dict(
                    frame="source_environment_local",
                    template_parent_state_id=template_parent["state_id"],
                    target_parent_state_id=parent["state_id"],
                    template_start_tcp_local=start_template.tolist(),
                    template_end_tcp_local=end_template.tolist(),
                    transformed_start_tcp_local=start.tolist(),
                    transformed_end_tcp_local=end.tolist(),
                    transformed_direction=direction.tolist(),
                )
            delta=end-start;distance=float(np.linalg.norm(delta))
            if not np.isfinite(np.r_[start,end,direction]).all() or distance<.05:
                raise ValueError("Transformed TCP sweep geometry is invalid or degenerate")
            if np.linalg.norm(delta/distance-direction)>.02:
                raise ValueError("Transformed action direction does not match its TCP endpoints")
            action_scales=np.asarray(a.amplitude_scales,dtype=np.float32)
            fixed_actions=np.stack([np.stack((start,start+float(scale)*delta),axis=0) for scale in action_scales],axis=0)
        if parent["label"]!="POSITIVE" or not parent["physical_success"] or not parent.get("successful_grasp"):
            raise ValueError("Reference is not a verified physical positive")
        if any(row["object_id"]!=parent["object_id"] or row["source_sha256"]!=parent["asset_sha256"] for row in rows):
            raise ValueError("Every world must contain the exact same positive object")
        keys=("grasp_controller","grasp_controller_revision","grasp_control_stride","width","height","top_k","grasp_budget","min_hard_attempts","jaw_effort","min_down","candidate_policy","checkpoint","settle_window_s","settle_timeout_s","settle_linear_mps","settle_angular_radps","settle_position_m","settle_angle_deg","robot_dynamics","cartesian_plan","cartesian_speed_scale","graspnet_collision_thresh")
        source_configs=[("positive reference",src.get("config"))]
        if a.action_spec:source_configs.append(("action template",action_reference.get("config")))
        for source_name,source_config in source_configs:
            if not isinstance(source_config,dict):raise ValueError(source_name+" is missing its collection config")
            mismatches=[k for k in keys if config.get(k)!=source_config.get(k)]
            if mismatches:raise ValueError("Use original grasp protocol; "+source_name+" mismatch: "+", ".join(mismatches))
        if a.rank_offset!=0:raise ValueError("Use all ranked candidates from the original protocol")
        if a.grasp_controller=="joint" and (a.robot_dynamics!="gomp" or not a.cartesian_plan):
            raise ValueError("Joint physical reverse requires the validated GOMP dynamics + Cartesian path controller")
        transfer_preflight=None
        preflight_ok=torch.ones(n,dtype=torch.bool,device=device)
        if a.action_spec and a.from_positive is not None:
            if joint_ik is None:
                raise RuntimeError("Support-constrained action transfer requires the calibrated JointIK model")
            object_corners=np.asarray(cpu(corners[0]),dtype=np.float64).reshape(-1,3)
            R_target=quat_wxyz_to_matrix(target_pose[3:7])
            target_vertices=target_pose[:3]+(R_target@object_corners.T).T
            start_world=t(start).reshape(1,3)+o
            end_world=t(fixed_actions[:,1,:])+o
            finger_clearances=clearance(start_world,down)
            geometry_checks=[]
            for i,scale in enumerate(action_scales):
                check=assess_support_transfer(
                    start,start+float(scale)*(end-start),target_pose,object_corners,
                    support_normal=(0.,0.,1.),support_plane_offset=0.,
                    finger_clearance_m=float(finger_clearances[i]),
                )
                geometry_checks.append(check)
            geometry_ok=torch.tensor([bool(x["accepted"]) for x in geometry_checks],dtype=torch.bool,device=device)

            def preflight_joint_path(path_targets,active):
                ids=torch.arange(n,device=device)
                full=t(parent["joint_pos"]).reshape(1,-1).expand(n,-1).clone()
                current=full[:,ctl.arm_ids].clone()
                p_local,q_prev,_=joint_ik.fk(current,ids)
                p_prev=p_local+o
                prev=current
                planned=active.clone()
                failure_stage=[None]*n
                failure_segment=[None]*n
                failure_reason=[None]*n
                stage_records=[]
                for stage_name,gp in path_targets:
                    if not bool(planned.any()):break
                    qg=torch.where((q_prev*down).sum(1,keepdim=True)<0,-down,down)
                    distance=(gp-p_prev).norm(dim=1)
                    angle=orientation_error(qg,q_prev).norm(dim=1)
                    needed=torch.maximum((distance/.025).ceil(),(angle/.15).ceil())
                    segments=max(1,min(48,int(needed[planned].max().item())))
                    stage_start=planned.clone()
                    records=[]
                    for j in range(1,segments+1):
                        f=j/segments
                        pp=p_prev+f*(gp-p_prev)
                        qq=(1-f)*q_prev+f*qg
                        qq=qq/qq.norm(dim=1,keepdim=True).clamp_min(1e-9)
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
                        failed=planned&~good
                        for idx0 in torch.where(failed)[0].tolist():
                            why=[]
                            if not bool(ok[idx0]):why.append("IK_UNSOLVED")
                            if float(branch[idx0])>=.45:why.append("JOINT_BRANCH_DISCONTINUITY")
                            if float(clear[idx0])<.002:why.append("FINGER_SUPPORT_CLEARANCE_LOW")
                            if float(line_error[idx0])>=.012:why.append("CARTESIAN_LINE_DEVIATION")
                            failure_stage[idx0]=stage_name
                            failure_segment[idx0]=j
                            failure_reason[idx0]="|".join(why) if why else "JOINT_PATH_REJECTED"
                        records.append(dict(
                            segment=j,ik_solved=cpu(ok),joint_step_rad=cpu(branch),
                            planned_min_finger_z_m=cpu(clear),planned_line_error_m=cpu(line_error),
                            ik_position_error_m=cpu(pe),ik_rotation_error_rad=cpu(ae),
                            accepted=cpu(good),
                        ))
                        planned=good
                        prev=torch.where(planned[:,None],goal,prev)
                        p_prev=pp
                        q_prev=qq
                        if not bool(planned.any()):break
                    stage_records.append(dict(
                        stage=stage_name,segments=segments,
                        active_before=cpu(stage_start),accepted=cpu(planned),
                        plan_records=records,
                    ))
                    p_prev=gp
                    q_prev=qg
                return planned,dict(
                    accepted=cpu(planned),failure_stage=failure_stage,
                    failure_segment=failure_segment,failure_reason=failure_reason,
                    stages=stage_records,
                )

            high=start_world.clone()
            high[:,2]=torch.maximum(
                torch.full_like(high[:,2],float(target_vertices[:,2].max())+.12)+o[:,2],
                torch.full_like(high[:,2],.25),
            )
            path_targets=[("perturb_high",high),("perturb_precontact",start_world)]
            for k in range(1,5):
                path_targets.append((f"perturb_sweep_{k}",start_world+(end_world-start_world)*(k/4.)))
            retreat=end_world.clone()
            retreat[:,2]=torch.maximum(retreat[:,2],torch.full_like(retreat[:,2],.29))
            path_targets.extend((("perturb_retreat",retreat),("return_observe_home",home_p)))
            ik_ok,ik_report=preflight_joint_path(path_targets,geometry_ok)
            preflight_ok=geometry_ok&ik_ok
            worlds=[]
            for i,scale in enumerate(action_scales):
                reasons=list(geometry_checks[i]["reasons"])
                if bool(geometry_ok[i]) and not bool(ik_ok[i]):
                    why=ik_report["failure_reason"][i] or "JOINT_PATH_REJECTED"
                    reasons.append("IK_PREFLIGHT:"+why)
                worlds.append(dict(
                    env=envs[i],amplitude_scale=float(scale),
                    geometry_accepted=bool(geometry_ok[i]),
                    ik_accepted=bool(ik_ok[i]),
                    accepted=bool(preflight_ok[i]),
                    status="READY" if bool(preflight_ok[i]) else "TRANSFER_INFEASIBLE",
                    reasons=reasons,geometry=geometry_checks[i],
                    ik_failure_stage=ik_report["failure_stage"][i],
                    ik_failure_segment=ik_report["failure_segment"][i],
                    ik_failure_reason=ik_report["failure_reason"][i],
                ))
            transfer_preflight=dict(
                protocol="support_tangent_action_transfer_preflight_v1",
                status="READY" if bool(preflight_ok.all()) else "PARTIALLY_READY" if bool(preflight_ok.any()) else "NO_FEASIBLE_TRANSFER",
                action_frame=action_transform["frame"],
                source_pair_spec=str(a.action_spec),
                target_positive_state_id=parent["state_id"],
                template_positive_state_id=template_parent["state_id"],
                support_plane=dict(normal_environment=[0.,0.,1.],offset_m=0.),
                transfer_geometry=action_transform,
                geometry_proxy="asset oriented-box corners; not a mesh collision checker",
                joint_ik=dict(model="calibrated JointIK + continuous Cartesian waypoint checks",**ik_report),
                worlds=worlds,
                physical_action_started_at_preflight=False,
            )
            write(a.out/"action_transfer_preflight.json",transfer_preflight)
            progress("action_transfer_preflight",ready=int(preflight_ok.sum()),requested=n)
        if a.action_spec:
            src["action_sweep_source"]={"path":str(a.action_spec),"sha256":sha(a.action_spec),"scales":action_scales.tolist(),
                "frame":action_transform["frame"],"transform":action_transform}
        write(a.out/"positive_reference.json",src)
        reference=dict(parent,source="verified_reference",original_source=parent["source"])
        write(done_dir/"round_0000000.json",dict(round=0,states=[reference],transitions=[],random_requested=0,stable_random=0,
            physical_reverse_requested=0,physical_reverse_accepted=0,online_update=None,wall_seconds=0.,stage="import_verified_reference"))
        up=torch.tensor([[0.,0.,1.]],device=device)
        for r in range(a.rounds):
            start=time.time()
            rng=np.random.default_rng(a.seed+10007*r)
            folder=a.out/"batches"/f"changed_{r:07d}";folder.mkdir(parents=True,exist_ok=True)
            progress_context.update(round=r+1,batch=folder.name)
            snap=snapshot()
            pose=t(parent["pose_local"]).reshape(1,7).expand(n,-1).clone();pose[:,:3]+=o
            snap["pose"]=pose;snap["joints"]=t(parent["joint_pos"]).reshape(1,-1).expand(n,-1).clone()
            parents=[parent["state_id"] if bool(preflight_ok[i]) else None for i in range(n)]
            if case.enabled and r<a.case_rounds:case.start(folder.name,list(range(n)))
            progress("physical_reverse_probe",reference_state=parent["state_id"],requested=n)
            # capture_before=True routes every contact-sweep segment through the
            # joint Cartesian/IK controller and records the pre-push observation.
            valid,shift,rot,settle=perturb(
                snap,parents,folder,rng,capture_before=(a.grasp_controller=="joint"),
                fixed_actions=fixed_actions,action_scales=action_scales
            )
            states,_=evaluate(folder,valid,"physical_reverse",parents,a.seed+1000*r,settle)
            case.close(states)
            trace=read(folder/"physical_transition_trace.json")
            if transfer_preflight is not None:
                sweep_samples=[x for x in trace.get("samples",[]) if x.get("phase")=="perturb_sweep"]
                physical_action_started=[
                    any(bool(sample.get("valid",[False]*n)[i]) for sample in sweep_samples)
                    for i in range(n)
                ]
                transfer_preflight["physical_action_started_after_preflight"]=any(physical_action_started)
                trace["action_transfer_preflight"]=transfer_preflight
                trace["physical_action_started"]=physical_action_started
                write(folder/"physical_transition_trace.json",trace)
                write(a.out/"action_transfer_preflight.json",transfer_preflight)
            by={b["env"]:b for b in states}
            transitions=[]
            for i,e in enumerate(envs):
                child=by.get(e)
                after_q=t(trace["object_pose_w_after"][i]).reshape(1,7)[:,3:7]
                before_q=t(parent["pose_local"]).reshape(1,7)[:,3:7]
                R0=matrix_from_quat(before_q);R1=matrix_from_quat(after_q)
                g0=(R0.transpose(1,2)@up.unsqueeze(-1)).squeeze(-1)
                g1=(R1.transpose(1,2)@up.unsqueeze(-1)).squeeze(-1)
                support_change=float((torch.acos((g0*g1).sum(1).clamp(-1.,1.))*180./math.pi).item())
                transitions.append(dict(
                    parent_state_id=parent["state_id"],
                    child_state_id=child["state_id"] if child else None,
                    object_id=parent["object_id"],env=e,accepted=bool(valid[i]),
                    shift_m=float(shift[i]),rotation_rad=float(rot[i]),
                    support_change_deg=support_change,
                    child_label=child["label"] if child else None,
                    kind="physical_reverse" if bool(valid[i]) else "physical_reverse_not_accepted",
                    physical_transition=bool(valid[i]),
                    transfer_preflight_accepted=(bool(preflight_ok[i]) if transfer_preflight is not None else True),
                    transfer_preflight_reasons=(transfer_preflight["worlds"][i]["reasons"] if transfer_preflight is not None else []),
                    trace=str((folder/"physical_transition_trace.json").relative_to(a.out)),
                    trace_env_index=i,direction=trace["direction"][i],
                    action_scale=float(action_scales[i]) if action_scales is not None else None,
                    start_tcp_local=trace["start_tcp_local"][i],
                    end_tcp_local=trace["end_tcp_local"][i],
                    sampled_target_contact_peak_n=trace["sampled_target_contact_peak_n"][i],
                    before_observation=str((folder/"before"/"observation.json").relative_to(a.out)),
                ))
            write(done_dir/f"round_{r+1:07d}.json",dict(
                round=r+1,states=states,transitions=transitions,
                random_requested=0,stable_random=0,
                physical_reverse_requested=(int(preflight_ok.sum()) if transfer_preflight is not None else n),
                transfer_preflight_rejected=(int((~preflight_ok).sum()) if transfer_preflight is not None else 0),
                physical_reverse_accepted=int(valid.sum()),
                online_update=None,wall_seconds=time.time()-start,stage="physical_reverse_probe"
            ))
            if a.action_spec:
                state_by_env={b["env"]:b for b in states}
                sweep_results=[]
                for i,e in enumerate(envs):
                    tr=transitions[i];child=state_by_env.get(e)
                    preflight_world=transfer_preflight["worlds"][i] if transfer_preflight is not None else None
                    fallback_label=("TRANSFER_INFEASIBLE" if preflight_world is not None and not preflight_world["accepted"] else "NOT_ACCEPTED_PHYSICAL_TRANSITION")
                    sweep_results.append(dict(
                        amplitude_scale=float(action_scales[i]),env=e,accepted=bool(tr["accepted"]),
                        transfer_preflight_accepted=(preflight_world["accepted"] if preflight_world is not None else True),
                        transfer_preflight_status=(preflight_world["status"] if preflight_world is not None else "NOT_REQUIRED"),
                        transfer_preflight_reasons=(preflight_world["reasons"] if preflight_world is not None else []),
                        action_distance_m=float(np.linalg.norm(np.asarray(tr["end_tcp_local"])-np.asarray(tr["start_tcp_local"]))),
                        start_tcp_local=tr["start_tcp_local"],end_tcp_local=tr["end_tcp_local"],direction=tr["direction"],
                        shift_m=tr["shift_m"],rotation_rad=tr["rotation_rad"],support_change_deg=tr["support_change_deg"],
                        sampled_target_contact_peak_n=tr["sampled_target_contact_peak_n"],
                        child_state_id=child["state_id"] if child else None,
                        child_label=child["label"] if child else fallback_label,
                        eligible_count=child["eligible_count"] if child else None,
                        trials=child["trials"] if child else [],
                        cloud=child.get("cloud") if child else None,views=child.get("views") if child else None,
                    ))
                label_counts={}
                for item in sweep_results:label_counts[item["child_label"]]=label_counts.get(item["child_label"],0)+1
                source_action=action_reference["physical_action"]
                write(a.out/"amplitude_sweep_summary.json",dict(
                    protocol="ral_fixed_action_amplitude_sweep_v1",status="COMPLETE",formal_ready=False,
                    source_pair_spec=str(a.action_spec),source_pair_spec_sha256=sha(a.action_spec),
                    parent_state_id=parent["state_id"],object_id=parent["object_id"],
                    action_frame=action_transform["frame"],action_transfer_protocol="support_tangent_object_frame_v1",
                    action_transform=action_transform,transfer_preflight="action_transfer_preflight.json",
                    template_start_tcp_local=source_action["start_tcp_local"],template_end_tcp_local=source_action["end_tcp_local"],
                    baseline_start_tcp_local=action_transform["transformed_start_tcp_local"],
                    baseline_end_tcp_local=action_transform["transformed_end_tcp_local"],
                    baseline_direction=action_transform["transformed_direction"],
                    baseline_distance_m=float(np.linalg.norm(np.asarray(action_transform["transformed_end_tcp_local"])-np.asarray(action_transform["transformed_start_tcp_local"]))),
                    amplitude_scales=action_scales.tolist(),label_counts=label_counts,results=sweep_results,
                    note="All worlds replay the same independently verified target positive. The recorded action is transferred through a shared support-tangent object frame: in-plane start coordinates and support-relative height are preserved, while the push direction remains tangent to the environment support plane. Geometry uses the asset oriented-box proxy and is not a mesh collision checker; every amplitude also passes a no-motion continuous JointIK path preflight. TRANSFER_INFEASIBLE and NOT_ACCEPTED_PHYSICAL_TRANSITION are not graspability labels."
                ))
            report=aggregate()
            print("RAL_REVERSE_PROGRESS",json.dumps(dict(
                round=r,physical_reverse_accepted=int(valid.sum()),
                positive=sum(b["label"]=="POSITIVE" for b in states),
                hard=sum(b["label"]=="HARD_BOUNDED" for b in states),
                unknown=sum(b["label"] not in ("POSITIVE","HARD_BOUNDED") for b in states),
            )),flush=True)
            pair_specs=[]
            for child in states:
                if child["label"]!="HARD_BOUNDED":continue
                tr=next(tr for tr in transitions if tr["child_state_id"]==child["state_id"])
                physical_action={k:tr[k] for k in (
                    "direction","start_tcp_local","end_tcp_local",
                    "shift_m","rotation_rad","sampled_target_contact_peak_n"
                )}
                if tr.get("action_scale") is not None:physical_action["action_scale"]=tr["action_scale"]
                spec=dict(
                    protocol="ral_collection_pair_v1",
                    manifest_sha256=manifest_hash,contract_sha256=contract_hash,seed=a.seed,
                    group=".",round=r+1,parent=parent,child=child,
                    release_pose_local=child["pose_local"],
                    support_change_deg=tr["support_change_deg"],
                    parent_replay="recorded_candidate",
                    controller_revision=config["grasp_controller_revision"],
                    grasp_control_stride=a.grasp_control_stride,
                    config=config,physical_transition=True,physical_action=physical_action,
                    transition_trace=tr["trace"],formal_ready=False,
                )
                if a.action_spec:
                    spec["action_sweep_source"]={"pair_spec":str(a.action_spec),"sha256":sha(a.action_spec),
                        "frame":action_transform["frame"],"transform":action_transform}
                    pair_name=f"pair_spec_scale_{tr['action_scale']:.3f}.json"
                    write(a.out/pair_name,spec);pair_specs.append(pair_name)
                    if len(pair_specs)==1:write(a.out/"pair_spec.json",spec)
                else:
                    write(a.out/"pair_spec.json",spec)
                    report.update(status="FIRST_PHYSICAL_HARD_PAIR_FOUND",reference_positive_count=1,
                        changed_rounds_completed=r+1,first_hard_state_id=child["state_id"],
                        support_change_deg=tr["support_change_deg"],pair_spec="pair_spec.json",
                        physical_transition=True)
                    write(a.out/"summary.json",report)
                    print("RAL_FIRST_PHYSICAL_HARD_PAIR",child["object_id"],child["state_id"],flush=True)
                    return 0
            if a.action_spec:
                report=aggregate()
                report.update(status="AMPLITUDE_SWEEP_COMPLETE",reference_positive_count=1,
                    changed_rounds_completed=1,physical_transition=bool(valid.any()),
                    transfer_preflight_ready=int(preflight_ok.sum()) if transfer_preflight is not None else n,
                    transfer_preflight_rejected=int((~preflight_ok).sum()) if transfer_preflight is not None else 0,
                    amplitude_sweep_summary="amplitude_sweep_summary.json",
                    amplitude_scales=action_scales.tolist(),source_action_spec_sha256=sha(a.action_spec),
                    hard_pair_specs=pair_specs)
                if pair_specs:
                    report["first_hard_state_id"]=next(b["state_id"] for b in states if b["label"]=="HARD_BOUNDED")
                    report["first_hard_pair_spec"]=pair_specs[0]
                write(a.out/"summary.json",report)
                print("RAL_AMPLITUDE_SWEEP_COMPLETE",json.dumps({k:v for k,v in report.items() if k not in ("object_counts",)}),flush=True)
                return 0
        report=aggregate();report.update(status="PHYSICAL_HARD_PAIR_NOT_FOUND",
            reference_positive_count=1,changed_rounds_completed=a.rounds,physical_transition=True)
        write(a.out/"summary.json",report)
        return 0
    def fexec_policy_study():
        nonlocal object_motion_reference
        from ral_fexec_policy_v12 import load_ranker,load_points,score_grasps,actions,features,action_score,budget_outcome
        spec=read(a.fexec_policy_spec)
        if (spec.get("protocol")!="ral_fexec_matched_policy_v12" or
            spec.get("manifest_sha256")!=manifest_hash or spec.get("contract_sha256")!=contract_hash or
            any(row["object_id"]!=spec["object_id"] or row["source_sha256"]!=spec["asset_sha256"] for row in rows)):
            raise ValueError("Policy study provenance mismatch")
        if len(spec["cases"])!=a.rounds or spec["attempt_budget"]!=3 or a.top_k!=10:
            raise ValueError("Policy study budget mismatch")
        model_path=Path(spec["ranker_path"])
        if sha(model_path)!=spec["ranker_sha256"] or spec["ranker_excluded_object"]!=spec["object_id"]:
            raise ValueError("Held-out ranker provenance mismatch")
        torch.set_num_threads(2)
        ranker=load_ranker(model_path)
        mode=spec["mode"]
        if mode not in ("collect","test"):raise ValueError("Unknown policy study mode")
        action_model=None
        if mode=="test":
            action_path=Path(spec["action_model_path"])
            if sha(action_path)!=spec["action_model_sha256"]:raise ValueError("Action model hash mismatch")
            action_model=read(action_path)
        episodes=[]
        def save(status):
            write(a.out/"policy_episode_summary.json",dict(protocol="ral_fexec_matched_policy_result_v12",
                formal_ready=False,status=status,mode=mode,object_id=spec["object_id"],attempt_budget=3,
                ranker_sha256=spec["ranker_sha256"],episodes=episodes,
                note="Matched reset branches, shared direct proposal list, at most one physical push then fresh proposals; not continuous robot rollouts. Budget outcome is not intrinsic graspability."))
        for r,rec in enumerate(spec["cases"]):
            if rec["object_id"]!=spec["object_id"] or rec["asset_sha256"]!=spec["asset_sha256"]:
                raise ValueError("Source state identity mismatch")
            if action_model and (rec["state_id"] in action_model["training_state_ids"] or
                    (rec.get("parent_state_id") or rec["state_id"]) in action_model["training_lineages"]):
                raise ValueError("Evaluation state overlaps action training lineage")
            root=a.out/"batches"/f"policy_{r:07d}";root.mkdir(parents=True,exist_ok=True)
            snap=snapshot()
            pose=t(rec["pose_local"]).reshape(1,7).expand(n,-1).clone();pose[:,:3]+=o
            snap["pose"]=pose;snap["joints"]=t(rec["joint_pos"]).reshape(1,-1).expand(n,-1).clone()
            direct_mask=torch.zeros(n,dtype=torch.bool,device=device);direct_mask[:2]=True
            parents=[rec["state_id"]]*n
            seed=a.seed+10007*r
            valid,dp,dr,settle=restore(snap,direct_mask)
            direct,_=evaluate(root/"direct",valid,"policy_direct",parents,seed,settle,
                policy_ranker=ranker,rank_mask=[False,True]+[False]*4,attempt_budget=3,shared_direct=True)
            by={s["env"]:s for s in direct}
            ep=dict(source_state_id=rec["state_id"],lineage=rec.get("parent_state_id") or rec["state_id"],
                source_label=rec["label"],object_id=rec["object_id"],seed=seed,branches=[])
            order=read(root/"direct"/"policy_order.json")
            pc=None;gs=[];scores=[]
            try:
                pc=load_points(root/"direct"/"rgbd"/f"env_{envs[0]:06d}_wrist.npz")
                gs=read(root/"direct"/"eligible_candidates.json")["options"][str(envs[0])]
                if not order["shared_proposals"]:pc=None
                else:scores=score_grasps(ranker,pc,gs)
            except (OSError,ValueError,KeyError):pc=None
            def branch(name,i,st,feat=None,action=None,outcome=None):
                return dict(name=name,env=envs[i],state_id=st["state_id"] if st else None,
                    observed_label=st["label"] if st else None,physical_success=st["physical_success"] if st else None,
                    grasp_attempts=len(st.get("trials",[])) if st else 0,
                    trial_statuses=[x["status"] for x in st.get("trials",[])] if st else [],
                    feature=feat,action=action,budget_success=budget_outcome(st) if outcome is None else outcome)
            direct_feature=features(pc,scores,None) if pc is not None else None
            ep["shared_direct_proposals"]=order["shared_proposals"]
            ep["branches"].append(branch("graspnet_direct",0,by.get(envs[0])))
            ep["branches"].append(branch("fexec_direct",1,by.get(envs[1]),direct_feature))
            if pc is None:
                ep["status"]="NO_MATCHED_PREACTION_OBSERVATION";episodes.append(ep);save("RUNNING");continue
            pool=actions(pc)
            proposed=[(j,v,features(pc,scores,v)) for j,v in enumerate(pool) if v is not None]
            ep["proposed_pushes"]=len(proposed)
            ep["preaction_fexec_max"]=max(scores) if scores else None
            chosen=[]
            if mode=="collect":
                chosen=[(2+j,f"push_{j}",v,f) for j,v,f in proposed]
            else:
                # Select solely from pre-action observations, never from measured
                # direct/push outcomes. The direct arm is reused if selected.
                choices=[("direct",None,direct_feature)]+[(f"push_{j}",v,f) for j,v,f in proposed]
                scores_a=[action_score(action_model,f) for _,_,f in choices]
                best=int(np.argmax(scores_a));name,action,feat=choices[best]
                ep["learned_decision"]=dict(choice=name,score=scores_a[best],all_scores=scores_a)
                if proposed:
                    j,v,f=proposed[int(np.random.default_rng(seed).integers(len(proposed)))]
                    chosen.append((2,"random_push",v,f))
                if action is None:
                    ep["learned_reuses_direct"]=True
                else:chosen.append((3,"learned_push",action,feat))
            if chosen:
                requested=[None]*n
                commands=np.zeros((n,2,3),dtype=np.float32)
                for i,name,action,feat in chosen:
                    requested[i]=rec["state_id"];commands[i]=action
                object_motion_reference=None
                folder=root/"push";folder.mkdir(exist_ok=True)
                ok,shift,rot,settle=perturb(snap,requested,folder,np.random.default_rng(seed),
                    capture_before=True,fixed_actions=commands)
                trace=read(folder/"physical_transition_trace.json")
                after,_=evaluate(root/"after_push",ok,"policy_after_push",parents,seed,settle,
                    policy_ranker=ranker,rank_mask=[False,False]+[True]*4,attempt_budget=3)
                after_by={s["env"]:s for s in after}
                for i,name,action,feat in chosen:
                    st=after_by.get(envs[i])
                    outcome=budget_outcome(st) if bool(ok[i]) else 0 if trace["parent_restored"][i] else None
                    row=branch(name,i,st,feat,action,outcome)
                    row.update(parent_restored=bool(trace["parent_restored"][i]),transition_accepted=bool(ok[i]),
                        motion_completed=bool(trace["motion_completed"][i]),settled=bool(trace["settled"][i]),
                        shift_m=float(shift[i]),rotation_rad=float(rot[i]),peak_contact_n=trace["sampled_target_contact_peak_n"][i])
                    ep["branches"].append(row)
            ep["status"]="COMPLETE";episodes.append(ep);save("RUNNING")
        save("COMPLETE");print("RAL_FEXEC_MATCHED_POLICY_COMPLETE",len(episodes),flush=True);return 0
    online=None;history=[]
    if a.online:
        from types import SimpleNamespace
        from ral_isaac_online import Online
        api=SimpleNamespace(world_pose=world_pose,local_pose=local_pose,velocity=lambda:obj.data.root_vel_w[order].clone(),
            bounds=bounds,clearance=clearance,reset=reset,wait_settled=wait_settled,phase=phase,servo=servo,jaw=jaw,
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
        if a.tensor_ycb_test:return tensor_ycb_test()
        if a.foundation_test:return foundation_test()
        if getattr(a,"fexec_policy_spec",None) is not None:return fexec_policy_study()
        if a.experience_bank is not None:return experience_collect()
        if a.from_positive or a.action_spec:return from_positive_collect()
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
        if a.candidate_replay:
            def parked_motion(trial):
                # Independent diagnostic episode: same goals/controller, target
                # relocated on the table before motion. No close, lift or label.
                nonlocal object_motion_reference
                start=trial["counterfactual_replay_start"]
                b=trial["candidate"]
                gp=t(b["tcp_local"]).reshape(1,3)+o
                gq=quat_from_matrix(t(b["rotation"])).reshape(1,4)
                direction=t(b["approach"]).reshape(1,3)
                pre=gp-.10*direction
                pose0=t(start["object_pose_local"]).reshape(1,7)
                qstart=t(start["joints"])
                home=t(start["tcp_local"]).reshape(1,3)
                f=torch.linspace(0,1,21,device=device).reshape(-1,1)
                points=torch.cat((home+f*((pre-o)-home),pre-o+f*(gp-pre)),dim=0)[:,:2]
                def parking_clearance(local):
                    lo,hi=bounds(local)
                    # seen002 table contract: x=[.15,1.15], y=[-.4,.4].
                    supported=bool((lo[:,0]>=.165).all() and (hi[:,0]<=1.135).all()
                        and (lo[:,1]>=-.385).all() and (hi[:,1]<=.385).all())
                    gap=torch.maximum(lo[0,:2]-points,points-hi[0,:2]).clamp(min=0)
                    return supported,float(gap.norm(dim=1).min())
                choices=[]
                for x in (.98,1.03):
                    for y in (-.25,.25):
                        parked=pose0.clone();parked[:,0]=x;parked[:,1]=y
                        supported,gap=parking_clearance(parked)
                        if supported and gap>=.12:choices.append((gap,parked))
                if not choices:return dict(status="PARKING_GEOMETRY_REJECTED",diagnostic_only=True)
                _,parked=max(choices,key=lambda item:item[0])
                world=parked.clone();world[:,:3]+=o
                reset(world,qstart,settle=0)
                ready,settle=wait_settled(allmask)
                actual=local_pose()
                p,q,_=ctl.tcp_pose()
                dq=float((robot.data.joint_pos[:,ctl.arm_ids]-qstart[:,ctl.arm_ids]).abs().amax())
                dp=float((p-o-home).norm(dim=1).max())
                dr=float(orientation_error(q,t(start["tcp_quat"])).norm(dim=1).max())
                pose_dp=float((actual[:,:3]-parked[:,:3]).norm(dim=1).max())
                supported,gap=parking_clearance(actual)
                jaw_error=float((robot.data.joint_pos[:,ctl.jaw_ids]-qstart[:,ctl.jaw_ids]).abs().max())
                info=dict(diagnostic_only=True,physical_status=trial["status"],
                    parked_pose_local=cpu(actual),parked_aabb_xy_clearance_m=gap,
                    parked_pose_error_m=pose_dp,start_joint_error_rad=dq,
                    start_tcp_error_m=dp,start_tcp_rotation_error_rad=dr,
                    start_jaw_error_m=jaw_error,settled=bool(ready[0]))
                if not (bool(ready[0]) and supported and gap>=.12 and pose_dp<=.003
                        and dq<=.01 and dp<=.003 and dr<=.03 and jaw_error<=.003):
                    return dict(info,status="COUNTERFACTUAL_START_MISMATCH")
                object_motion_reference=world_pose().clone()
                live,d=grasp_phase("pregrasp",pre,gq,allmask.clone(),100)
                phases=[d]
                if bool(live[0]):
                    live,d=grasp_phase("approach",gp,gq,live,80)
                    phases.append(d)
                object_motion_reference=None
                compact=[]
                for d in phases:
                    compact.append(dict(phase=d["phase"],success=d["success"],
                        plan_success=d.get("plan_success"),steps=d["steps"],
                        planned_segments=d.get("planned_segments"),
                        endpoint_servo_steps=d.get("endpoint_servo_steps"),
                        final_position_error_m=d.get("final_position_error_m"),
                        final_rotation_error_rad=d.get("final_rotation_error_rad"),
                        peak_target_contact_forces_n=d.get("peak_target_contact_forces_n"),
                        max_object_displacement_m=d.get("max_object_displacement_m"),
                        failed_segments=[x for x in d.get("tracking_samples",[])
                            if x.get("segment_complete") and not x["success"][0]]))
                # Never call this full-arm collision-free: only target finger
                # force samples and parked AABB separation were checked.
                peak=max((max(d["peak_target_contact_forces_n"][0])
                    for d in compact if d["peak_target_contact_forces_n"] is not None),default=-1.)
                return dict(info,status=("CONTACT_DIAGNOSTIC_MISSING" if peak<0 else "TARGET_CONTACT_OBSERVED" if peak>.1 else
                    "PARKED_MOTION_COMPLETE" if bool(live[0]) and len(phases)==2 else "PARKED_MOTION_FAILED"),
                    peak_sampled_target_contact_n=peak,phases=compact)
            source=read(a.candidate_replay)
            cases=source.get("cases")
            if (source.get("protocol")!="ral_audited_candidate_replay_v1" or n!=1
                or source["object_id"]!=rows[0]["object_id"]
                or source["asset_sha256"]!=rows[0]["source_sha256"]
                or source["manifest_sha256"]!=manifest_hash
                or source["contract_sha256"]!=contract_hash
                or not isinstance(cases,list) or not cases
                or source.get("case_count",len(cases))!=len(cases)):
                raise ValueError("Audited candidate reference identity or case-count mismatch")
            if (not isinstance(cases[0],dict)
                or cases[0].get("case_id")!="positive_control"
                or (cases[0].get("source") or {}).get("kind")!="verified_positive_control"):
                raise ValueError("Candidate replay must start with the verified Positive control case")
            reports=[];control_gate_passed=None;control_gate_failed=False
            for k,rec in enumerate(cases):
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
                reports.append(dict(case=k,case_id=rec.get("case_id",f"case_{k:04d}"),
                    source=rec.get("source"),matched_pose=bool(matched[0]),
                    reset_position_error_m=float(dp[0]),reset_rotation_error_rad=float(dr[0]),
                    old_status=rec.get("old_status"),trial=trial,
                    settling=states[0].get("settling") if states else settle,
                    detail_file=str((folder/"trial_00.json").relative_to(a.out)) if trial else None))
                if k==0:
                    control_gate_passed=bool(matched[0]) and bool(trial) and trial.get("status")=="PHYSICAL_GRASP_SUCCESS" and bool(trial.get("physical_success"))
                    control_gate_failed=not control_gate_passed
                if getattr(a,"contact_counterfactual",False) and not control_gate_failed:
                    cf=dict(status="PHYSICAL_REPLAY_NOT_ELIGIBLE",diagnostic_only=True)
                    if trial and trial.get("counterfactual_replay_start") and trial["status"] in (
                            "PHYSICAL_GRASP_SUCCESS","TRACKING_FAILED_PREGRASP","TRACKING_FAILED_APPROACH"):
                        cf=parked_motion(trial)
                    reports[-1]["contact_counterfactual"]=cf
                    write(folder/"contact_counterfactual.json",cf)
                    print("RAL_CONTACT_COUNTERFACTUAL "+json.dumps(dict(case_id=reports[-1]["case_id"],status=cf["status"]),allow_nan=False),flush=True)
                status_counts={};failure_class_counts={};old_status_counts={}
                for report in reports:
                    observed=report.get("trial") or {}
                    status=observed.get("status") or ("RESET_MISMATCH" if not report["matched_pose"] else "NO_TRIAL_RESULT")
                    status_counts[status]=status_counts.get(status,0)+1
                    failure_class=observed.get("failure_class") or ("RESET" if not report["matched_pose"] else "UNKNOWN")
                    failure_class_counts[failure_class]=failure_class_counts.get(failure_class,0)+1
                    old=report.get("old_status") or "UNKNOWN_OLD_STATUS"
                    old_status_counts[old]=old_status_counts.get(old,0)+1
                result=dict(
                    protocol="ral_candidate_replay_audit_result_v1",
                    status="CONTROL_GATE_FAILED" if control_gate_failed else "COMPLETE" if len(reports)==len(cases) else "RUNNING",
                    controller=a.grasp_controller,
                    controller_revision=config.get("grasp_controller_revision"),
                    robot_dynamics=a.robot_dynamics,
                    object_id=source["object_id"],
                    input_protocol=source["protocol"],
                    input_file=str(a.candidate_replay.resolve()),
                    input_sha256=sha(a.candidate_replay),
                    case_count=len(cases),completed_cases=len(reports),
                    control_gate_passed=control_gate_passed,
                    remaining_cases_not_run=(len(cases)-len(reports)) if control_gate_failed else 0,
                    matched_pose_count=sum(bool(x["matched_pose"]) for x in reports),
                    physical_success_count=sum(bool((x.get("trial") or {}).get("physical_success")) for x in reports),
                    status_counts=status_counts,failure_class_counts=failure_class_counts,
                    old_status_counts=old_status_counts,
                    no_graspnet_inference=True,no_pushing=True,training=False,
                    graspnet_daemon_started=proc is not None,
                    formal_ready=False,cases=reports)
                write(a.out/"candidate_replay_result.json",result)
                if control_gate_failed:
                    result["exit_reason"]="CONTROL_GATE_FAILED"
                    write(a.out/"candidate_replay_result.json",result)
                    summary={k:result[k] for k in ("status","case_count","completed_cases","control_gate_passed","remaining_cases_not_run","physical_success_count","status_counts","failure_class_counts","graspnet_daemon_started","no_graspnet_inference","no_pushing","training")}
                    summary["exit_reason"]=result["exit_reason"]
                    print("RAL_CANDIDATE_REPLAY_SUMMARY "+json.dumps(summary,allow_nan=False),flush=True)
                    print("RAL_CANDIDATE_REPLAY_CONTROL_GATE_FAILED",flush=True)
                    return 3
            result["exit_reason"]="REPLAY_COMPLETED"
            result["graspnet_daemon_started"]=proc is not None
            write(a.out/"candidate_replay_result.json",result)
            summary={k:result[k] for k in ("status","case_count","completed_cases","control_gate_passed","remaining_cases_not_run","physical_success_count","status_counts","failure_class_counts","graspnet_daemon_started","no_graspnet_inference","no_pushing","training")}
            summary["exit_reason"]=result["exit_reason"]
            print("RAL_CANDIDATE_REPLAY_SUMMARY "+json.dumps(summary,allow_nan=False),flush=True)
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
        for r in range(a.rounds):
            commit=done_dir/f"round_{r:07d}.json"
            if commit.exists():continue
            import shutil
            if shutil.disk_usage(a.out).free < 5*1024**3:raise RuntimeError("Less than 5 GiB free; stop before writing incomplete RGB-D data")
            start=time.time();rng=np.random.default_rng(a.seed+10007*r)
            progress_context.update(round=r,batch=f"r{r:07d}_random")
            progress("random_release_and_settle")
            requested=allmask.clone()
            if online is not None and r%a.easy_recheck_every!=0:
                requested=torch.tensor([online.screen.get(row["object_id"],{}).get("status")!="NO_HARD_OBSERVED" for row in rows],dtype=torch.bool,device=device)
            if case.enabled and r<a.case_rounds:
                indices=[i for i in range(n) if bool(requested[i])]
                off=(r*a.case_envs)%max(len(indices),1)
                case.start(f"r{r:07d}_random",indices[off:]+indices[:off])
            valid,settle_report=drop(rng,r,requested)
            print("RAL_DISCOVERY_MASK",dict(round=r,requested=int(requested.sum()),settled=int(valid.sum()),easy_skipped=n-int(requested.sum())),flush=True)
            base=a.out/"batches"/f"r{r:07d}_random";base.mkdir(parents=True,exist_ok=True)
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
                folder=a.out/"batches"/f"r{r:07d}_ppo"
                progress_context["batch"]=folder.name
                progress("ppo_begin")
                children,online_result=online.train(r,history+states,folder,rng)
                case.close(children)
                states.extend(children);online.save(r)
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
        report=aggregate();report["status"]="FIRST_POSITIVE_NOT_FOUND" if a.first_positive else "COLLECTION_COMPLETE";write(a.out/"summary.json",report)
        return 0
    finally:
        print("RAL_BANK_VIDEO_FINALIZE_BEGIN",flush=True)
        try:case.close(reason="interrupted_or_finished")
        finally:
            print("RAL_BANK_VIDEO_FINALIZE_END",flush=True)
            try:
                if proc is not None and proc.poll() is None:
                    try:proc.stdin.write('{"stop":true}\n');proc.stdin.flush();proc.wait(timeout=10)
                    except Exception:proc.kill();proc.wait()
            finally:
                if log is not None:log.close()
                print("RAL_BANK_CLEANUP_COMPLETE",flush=True)
