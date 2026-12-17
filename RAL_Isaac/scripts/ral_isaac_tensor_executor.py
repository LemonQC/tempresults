"""Shared GPU tensor motion executor for SR5.

No per-environment Python motion loop or simulator state writes during motion.
Free-space transit: endpoint IK + sampled joint interpolation clearance.
Contact-sensitive phases: continuous Cartesian IK waypoints and endpoint servo.
Target contact and candidate-wide object motion are monitored, but this is not
a complete mesh collision planner.
"""
import math,time
import torch
from ral_isaac_sr5_control import orientation_error,quat_apply

class TensorExecutor:
    def __init__(self,robot,ctl,ik,origins,step,dt,contact_fn=None,object_pose_fn=None,object_reference_fn=None):
        self.robot=robot;self.ctl=ctl;self.ik=ik;self.o=origins;self.step=step;self.dt=dt
        self.contact_fn=contact_fn;self.object_pose_fn=object_pose_fn;self.object_reference_fn=object_reference_fn
        self.device=origins.device;self.n=len(origins)
        self.ids=torch.arange(self.n,device=self.device)
        self.lim=robot.data.soft_joint_pos_limits[:,ctl.arm_ids]
        self.finger=origins.new_tensor([[x,y,z] for x in (-.052,.052) for y in (-.012,.012) for z in (-.0385,.0165)])
        self.initial_plan_segments=48
        self.max_plan_segments=96
        self.max_plan_attempts=8
        self.endpoint_servo_steps=96
        self.contact_sample_stride=16
        self.object_motion_abort_m=.025
    def cpu(self,x):return x.detach().cpu().tolist()
    def clearance(self,p,q):
        return (quat_apply(q[:,None].expand(-1,8,-1),self.finger[None].expand(self.n,-1,-1))+p[:,None])[:,:,2].amin(1)
    def joints(self):return self.robot.data.joint_pos[:,self.ctl.arm_ids].clone()
    def near_equivalent(self,q,ref):
        wrapped=q+torch.round((ref-q)/(2*math.pi))*(2*math.pi)
        return torch.where((wrapped>=self.lim[...,0])&(wrapped<=self.lim[...,1]),wrapped,q)
    def choose_grasp_orientation(self,gp,gq,approach,active):
        """Choose either parallel-jaw symmetric orientation by full endpoint IK
        and sampled free-transit clearance, not by rotation angle alone."""
        from ral_isaac_sr5_control import quat_mul
        current=self.joints();pre=gp-.10*approach
        flip=gq.new_tensor([0.,0.,0.,1.]).expand_as(gq)
        alternatives=(gq,quat_mul(gq,flip));costs=[];valid=[]
        for q in alternatives:
            goal,ok,_,_,_=self.ik.solve(pre-self.o,q,current,active)
            goal=self.near_equivalent(goal,current)
            clear=torch.full((self.n,),float("inf"),device=self.device)
            for f in (0.,.125,.25,.375,.5,.625,.75,.875,1.):
                pp,qq,_=self.ik.fk(current+f*(goal-current),self.ids)
                clear=torch.minimum(clear,self.clearance(pp+self.o,qq))
            ok&=clear>=.002
            end,reach,_,_,_=self.ik.solve_near(gp-self.o,q,goal,ok)
            end=self.near_equivalent(end,goal)
            up=gp.clone();up[:,2]+=.10
            _,lift_ok,_,_,_=self.ik.solve_near(up-self.o,q,end,ok&reach)
            ok&=reach&lift_ok
            valid.append(ok)
            costs.append(torch.where(ok,(goal-current).norm(dim=1)+.3*(end-goal).norm(dim=1),torch.full_like(clear,1e6)))
        other=valid[1]&(~valid[0]|(costs[1]<costs[0]))
        return torch.where(other[:,None],alternatives[1],gq),valid[0]|valid[1],other
    def move(self,name,gp,gq,active,linear=True,trace_callback=None):
        start=time.monotonic();n=self.n;dev=self.device;cpu=self.cpu
        p0,q0,_=self.ctl.tcp_pose();p0=p0.clone();q0=q0.clone()
        current=self.joints()
        qg=torch.where((q0*gq).sum(1,keepdim=True)<0,-gq,gq)
        distance=(gp-p0).norm(dim=1);angle=orientation_error(qg,q0).norm(dim=1)
        need=torch.maximum((distance/.025).ceil(),(angle/.15).ceil())
        segments=max(1,min(self.initial_plan_segments,int(need[active].max()))) if linear and bool(active.any()) else 1
        plan_attempts=[];records=[];goals=[];planned=active.clone();attempt=0
        while True:
            attempt+=1
            planned=active.clone();prev=current.clone();previous_p=p0.clone()
            goals=[];attempt_records=[]
            for j in range(1,segments+1):
                f=j/segments
                p=p0+f*(gp-p0);q=(1-f)*q0+f*qg;q=q/q.norm(dim=1,keepdim=True).clamp_min(1e-9)
                solve=self.ik.solve_near if linear else self.ik.solve
                goal,ok,pe,ae,it=solve(p-self.o,q,prev,planned)
                goal=self.near_equivalent(goal,prev)
                branch=(goal-prev).abs().amax(1)
                clear=torch.full((n,),float("inf"),device=dev);err=torch.zeros_like(clear)
                samples=(.2,.4,.6,.8,1.) if linear else tuple(k/24 for k in range(1,25))
                for u in samples:
                    fp,fq,_=self.ik.fk(prev+u*(goal-prev),self.ids)
                    clear=torch.minimum(clear,self.clearance(fp+self.o,fq))
                    err=torch.maximum(err,((fp+self.o)-(previous_p+u*(p-previous_p))).norm(dim=1))
                prior=planned.clone()
                ik_fail=prior&~ok
                branch_fail=prior&ok&(branch>=.45) if linear else torch.zeros_like(prior)
                clearance_fail=prior&ok&(clear<.002)
                line_fail=prior&ok&(err>=.012) if linear else torch.zeros_like(prior)
                good=prior&ok&(clear>=.002)
                if linear:good&=(branch<.45)&(err<.012)
                attempt_records.append(dict(attempt=attempt,segment=j,ik_solved=cpu(ok),accepted=cpu(good),
                    joint_step_rad=cpu(branch),planned_min_finger_z_m=cpu(clear),planned_line_error_m=cpu(err),
                    ik_position_error_m=cpu(pe),ik_rotation_error_rad=cpu(ae),
                    reject_ik=cpu(ik_fail),reject_joint_branch=cpu(branch_fail),
                    reject_finger_clearance=cpu(clearance_fail),reject_cartesian_line=cpu(line_fail)))
                planned=good;goals.append((goal,p,q))
                prev=torch.where(good[:,None],goal,prev);previous_p=p
                if not bool(planned.any()):break
            records.extend(attempt_records)
            plan_attempts.append(dict(attempt=attempt,segments=segments,
                active_worlds=int(active.sum()),planned_worlds=int(planned.sum()),
                failed_worlds=int((active&~planned).sum()),max_plan_segments=self.max_plan_segments))
            if (not linear or bool((~active|planned).all()) or
                segments>=self.max_plan_segments or attempt>=self.max_plan_attempts):
                break
            segments=min(self.max_plan_segments,segments*2)

        live=planned.clone()
        minimum=torch.full((n,),float("inf"),device=dev)
        max_path=torch.zeros(n,device=dev)
        peak_contact=torch.zeros(n,device=dev)
        peak_contact_sides=torch.zeros((n,2),device=dev)
        first_contact_step=torch.full((n,),-1,dtype=torch.long,device=dev)
        contact_samples=[];tracking_samples=[]
        steps=0;endpoint_servo_steps=0
        object_start=(self.object_reference_fn().clone()
            if self.object_reference_fn is not None and self.object_reference_fn() is not None else
            self.object_pose_fn().clone() if self.object_pose_fn is not None else torch.zeros((n,7),device=dev))
        max_object_displacement=torch.zeros(n,device=dev)
        max_object_rotation_displacement=torch.zeros(n,device=dev)
        before_correction=torch.zeros(n,device=dev)

        def object_displacement():
            if self.object_pose_fn is None:return torch.zeros(n,device=dev)
            return (self.object_pose_fn()[:,:3]-object_start[:,:3]).norm(dim=1)

        def object_rotation_displacement():
            if self.object_pose_fn is None:return torch.zeros(n,device=dev)
            pose=self.object_pose_fn()
            return orientation_error(pose[:,3:7],object_start[:,3:7]).norm(dim=1)

        def sample_contacts(step_index,mask,displacement,rotation_displacement):
            nonlocal peak_contact,peak_contact_sides,first_contact_step
            if self.contact_fn is None or not bool(mask.any()):return
            forces=self.contact_fn(mask)
            peak_contact_sides=torch.maximum(peak_contact_sides,forces)
            peak_contact=torch.maximum(peak_contact,forces.amax(1))
            contacted=(forces>.1).any(1)
            first_contact_step=torch.where((first_contact_step<0)&contacted,
                torch.full_like(first_contact_step,step_index),first_contact_step)
            contact_samples.append(dict(step=step_index,forces_n=cpu(forces),
                object_displacement_m=cpu(displacement),
                object_rotation_displacement_rad=cpu(rotation_displacement)))

        for j,(goal,pp,qq) in enumerate(goals):
            if not bool(live.any()):break
            cur=self.joints();delta=goal-cur
            pstart,_,_=self.ctl.tcp_pose();pstart=pstart.clone()
            vec=pp-pstart;length2=vec.square().sum(1).clamp_min(1e-10)
            dur=(delta.abs().amax(1)*1.5/(.7*self.dt)).ceil().long().clamp(8,1200)
            dur=torch.where(live,dur,torch.zeros_like(dur))
            streak=torch.zeros(n,dtype=torch.long,device=dev)
            peak_segment_path=torch.zeros(n,device=dev)
            for k in range(int(dur.max())+100):
                p,q,_=self.ctl.tcp_pose();z=self.clearance(p,q)
                minimum=torch.minimum(minimum,z)
                f=((k+1)/dur.clamp_min(1)).clamp(0.,1.)[:,None];f=f*f*(3-2*f)
                reference=cur+f*delta
                live&=torch.isfinite(p).all(1)&torch.isfinite(q).all(1)&(z>=-.001)
                if linear:
                    along=((p-pstart)*vec).sum(1)/length2
                    err=(p-(pstart+along.clamp(0.,1.)[:,None]*vec)).norm(dim=1)
                    peak_segment_path=torch.maximum(peak_segment_path,err)
                    max_path=torch.maximum(max_path,err)
                    live&=err<.012
                self.robot.set_joint_position_target(
                    torch.where(live[:,None],reference,self.joints()),joint_ids=self.ctl.arm_ids)
                self.step();steps+=1
                p,q,_=self.ctl.tcp_pose();z=self.clearance(p,q)
                minimum=torch.minimum(minimum,z)
                live&=torch.isfinite(p).all(1)&torch.isfinite(q).all(1)&(z>=-.001)
                if linear:
                    along=((p-pstart)*vec).sum(1)/length2
                    post_err=(p-(pstart+along.clamp(0.,1.)[:,None]*vec)).norm(dim=1)
                    peak_segment_path=torch.maximum(peak_segment_path,post_err)
                    max_path=torch.maximum(max_path,post_err)
                    live&=post_err<.012
                pe=(p-pp).norm(dim=1);ae=orientation_error(qq,q).norm(dim=1)
                hit=live&(k+1>=dur)&(pe<.004)&(ae<.04)
                streak=torch.where(hit,streak+1,torch.zeros_like(streak))
                displacement=object_displacement()
                rotation_displacement=object_rotation_displacement()
                max_object_displacement=torch.maximum(max_object_displacement,displacement)
                max_object_rotation_displacement=torch.maximum(max_object_rotation_displacement,rotation_displacement)
                if steps%self.contact_sample_stride==0:
                    sample_contacts(steps,live,displacement,rotation_displacement)
                if name in ("pregrasp","approach"):
                    live&=displacement<=self.object_motion_abort_m
                if trace_callback is not None and k%4==0:trace_callback(name,steps,live)
                if k%16==0:
                    tracking_samples.append(dict(segment=j+1,step=steps,controller="tensor_joint_interpolation",
                        position_error_m=cpu(pe),rotation_error_rad=cpu(ae),path_error_m=cpu(peak_segment_path),
                        reference=cpu(reference),actual=cpu(self.joints()),
                        joint_position_error_rad=cpu(reference-self.joints()),
                        velocity_radps=cpu(self.robot.data.joint_vel[:,self.ctl.arm_ids]),
                        estimated_computed_effort_nm=cpu(self.robot.data.computed_torque[:,self.ctl.arm_ids]),
                        estimated_applied_effort_nm=cpu(self.robot.data.applied_torque[:,self.ctl.arm_ids])))
                if k%4==3 and bool((~live|(streak>=3)).all()):break

            reached_initial=live&(streak>=3)
            correction_live=live&~reached_initial
            correction_streak=torch.zeros(n,dtype=torch.long,device=dev)
            correction_steps=0
            before_correction=(self.ctl.tcp_pose()[0]-pp).norm(dim=1)
            for c in range(self.endpoint_servo_steps):
                if not bool(correction_live.any()):break
                p,q,offset=self.ctl.tcp_pose()
                ep=pp-p;er=orientation_error(qq,q)
                pe=ep.norm(dim=1);ae=er.norm(dim=1);z=self.clearance(p,q)
                path_error=torch.zeros(n,device=dev)
                if linear:
                    along=((p-pstart)*vec).sum(1)/length2
                    nearest=pstart+along.clamp(0.,1.)[:,None]*vec
                    path_error=(p-nearest).norm(dim=1)
                    max_path=torch.maximum(max_path,path_error)
                valid=torch.isfinite(p).all(1)&torch.isfinite(q).all(1)&torch.isfinite(pe)&torch.isfinite(ae)&(z>=-.001)
                if linear:valid&=path_error<.012
                correction_live&=valid
                displacement=object_displacement()
                max_object_displacement=torch.maximum(max_object_displacement,displacement)
                if name in ("pregrasp","approach"):
                    correction_live&=displacement<=self.object_motion_abort_m
                hit=correction_live&(pe<.004)&(ae<.04)
                correction_streak=torch.where(hit,correction_streak+1,torch.zeros_like(correction_streak))
                pending=correction_live&(correction_streak<3)
                if not bool(pending.any()):break
                jac=self.ctl.jacobian(offset);jt=jac.transpose(1,2)
                solution,info=torch.linalg.solve_ex(
                    jac@jt+.05**2*self.ctl.eye,
                    torch.cat((ep*.20,er*.15),1).unsqueeze(-1))
                dq=(jt@solution).squeeze(-1)
                solve_ok=(info==0)&torch.isfinite(dq).all(1)
                correction_live&=(~pending|solve_ok)
                pending=correction_live&(correction_streak<3)
                current=self.joints()
                proposed=current+torch.nan_to_num(dq,nan=0.,posinf=0.,neginf=0.).clamp(-.008,.008)
                proposed=torch.maximum(torch.minimum(proposed,self.lim[...,1]),self.lim[...,0])
                commanded=torch.where(pending[:,None],proposed,current)
                self.robot.set_joint_position_target(commanded,joint_ids=self.ctl.arm_ids)
                self.step();steps+=1;correction_steps+=1;endpoint_servo_steps+=1
                p1,q1,_=self.ctl.tcp_pose();post_z=self.clearance(p1,q1)
                minimum=torch.minimum(minimum,post_z)
                correction_live&=torch.isfinite(p1).all(1)&torch.isfinite(q1).all(1)&(post_z>=-.001)
                if linear:
                    post_along=((p1-pstart)*vec).sum(1)/length2
                    post_nearest=pstart+post_along.clamp(0.,1.)[:,None]*vec
                    post_path=(p1-post_nearest).norm(dim=1)
                    max_path=torch.maximum(max_path,post_path)
                    correction_live&=post_path<.012
                if correction_steps%16==0 or c==self.endpoint_servo_steps-1:
                    tracking_samples.append(dict(segment=j+1,step=steps,controller="tensor_damped_least_squares_endpoint_correction",
                        position_error_m=cpu((p1-pp).norm(dim=1)),
                        rotation_error_rad=cpu(orientation_error(qq,q1).norm(dim=1)),
                        command=cpu(commanded),joint_position_error_rad=cpu(commanded-self.joints()),
                        path_error_m=cpu(max_path),reference=cpu(pp),actual=cpu(self.joints()),
                        velocity_radps=cpu(self.robot.data.joint_vel[:,self.ctl.arm_ids]),
                        estimated_computed_effort_nm=cpu(self.robot.data.computed_torque[:,self.ctl.arm_ids]),
                        estimated_applied_effort_nm=cpu(self.robot.data.applied_torque[:,self.ctl.arm_ids])))
                displacement=object_displacement()
                rotation_displacement=object_rotation_displacement()
                max_object_displacement=torch.maximum(max_object_displacement,displacement)
                max_object_rotation_displacement=torch.maximum(max_object_rotation_displacement,rotation_displacement)
                if steps%self.contact_sample_stride==0:
                    sample_contacts(steps,correction_live,displacement,rotation_displacement)
                if name in ("pregrasp","approach"):
                    correction_live&=displacement<=self.object_motion_abort_m
            corrected=correction_live&(correction_streak>=3)
            live&=(reached_initial|corrected)

        p,q,_=self.ctl.tcp_pose();pe=(p-gp).norm(dim=1);ae=orientation_error(gq,q).norm(dim=1)
        result=live&(pe<.006)&(ae<.05)&(self.clearance(p,q)>=-.001)
        final_displacement=object_displacement()
        final_rotation_displacement=object_rotation_displacement()
        return result,dict(phase=name,controller="tensor_cartesian" if linear else "tensor_free_transit",
            steps=steps,success=cpu(result),plan_success=cpu(planned),plan_records=records,
            plan_attempts=plan_attempts,planned_segments=segments,endpoint_servo_steps=endpoint_servo_steps,
            tracking_samples=tracking_samples,
            min_finger_z_m=cpu(torch.where(torch.isfinite(minimum),minimum,torch.zeros_like(minimum))),
            min_finger_z_observed=steps>0,max_path_error_m=cpu(max_path),
            final_position_error_m=cpu(pe),final_rotation_error_rad=cpu(ae),
            target_local=cpu(gp-self.o),actual_local=cpu(p-self.o),
            peak_sampled_target_contact_n=cpu(peak_contact),
            peak_target_contact_forces_n=cpu(peak_contact_sides),
            first_target_contact_step=cpu(first_contact_step),contact_samples=contact_samples,
            object_displacement_m=cpu(final_displacement),
            object_rotation_displacement_rad=cpu(final_rotation_displacement),
            max_object_displacement_m=cpu(max_object_displacement),
            max_object_rotation_displacement_rad=cpu(max_object_rotation_displacement),
            object_motion_abort_threshold_m=self.object_motion_abort_m,
            endpoint_error_before_correction_m=cpu(before_correction),
            wall_seconds=time.monotonic()-start)