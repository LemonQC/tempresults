"""Shared GPU tensor motion executor for SR5.

No per-environment Python control loop or simulator state writes during motion.
Free-space transit: endpoint IK + sampled joint interpolation clearance.
Contact-sensitive phases: continuous Cartesian IK waypoints.
This is a table-clearance planner, not a complete mesh collision planner.
"""
import math,time
import torch
from ral_isaac_sr5_control import orientation_error,quat_apply

class TensorExecutor:
    def __init__(self,robot,ctl,ik,origins,step,dt):
        self.robot=robot;self.ctl=ctl;self.ik=ik;self.o=origins;self.step=step;self.dt=dt
        self.device=origins.device;self.n=len(origins)
        self.ids=torch.arange(self.n,device=self.device)
        self.lim=robot.data.soft_joint_pos_limits[:,ctl.arm_ids]
        self.finger=origins.new_tensor([[x,y,z] for x in (-.052,.052) for y in (-.012,.012) for z in (-.0385,.0165)])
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
    def plan_move(self,name,p0,q0,current,gp,gq,active,linear=True,record_details=True):
        """Build the exact joint-space/table-clearance path used by move(), without stepping physics."""
        n=self.n;dev=self.device
        prev=current.clone();planned=active.clone()
        qg=torch.where((q0*gq).sum(1,keepdim=True)<0,-gq,gq)
        distance=(gp-p0).norm(dim=1);angle=orientation_error(qg,q0).norm(dim=1)
        need=torch.maximum((distance/.025).ceil(),(angle/.15).ceil())
        segments=max(1,min(48,int(need[active].max()))) if linear and bool(active.any()) else 1
        goals=[];records=[];previous_p=p0.clone()
        min_clearance=torch.full((n,),float("inf"),device=dev)
        max_path_error=torch.zeros(n,device=dev)
        max_joint_step=torch.zeros(n,device=dev)
        for j in range(1,segments+1):
            f=j/segments
            p=p0+f*(gp-p0);q=(1-f)*q0+f*qg;q=q/q.norm(dim=1,keepdim=True).clamp_min(1e-9)
            solve=self.ik.solve_near if linear else self.ik.solve
            attempted=planned.clone()
            goal,ok,pe,ae,it=solve(p-self.o,q,prev,attempted)
            goal=self.near_equivalent(goal,prev)
            branch=(goal-prev).abs().amax(1)
            clear=torch.full((n,),float("inf"),device=dev);err=torch.zeros_like(clear)
            samples=(.2,.4,.6,.8,1.) if linear else tuple(k/24 for k in range(1,25))
            for u in samples:
                fp,fq,_=self.ik.fk(prev+u*(goal-prev),self.ids)
                clear=torch.minimum(clear,self.clearance(fp+self.o,fq))
                err=torch.maximum(err,((fp+self.o)-(previous_p+u*(p-previous_p))).norm(dim=1))
            min_clearance=torch.minimum(min_clearance,torch.where(attempted,clear,torch.full_like(clear,float("inf"))))
            max_path_error=torch.maximum(max_path_error,torch.where(attempted,err,torch.zeros_like(err)))
            max_joint_step=torch.maximum(max_joint_step,torch.where(attempted,branch,torch.zeros_like(branch)))
            good=attempted&ok&(clear>=.002)
            if linear:good&=(branch<.45)&(err<.012)
            if record_details:
                records.append(dict(segment=j,ik_solved=self.cpu(ok),accepted=self.cpu(good),joint_step_rad=self.cpu(branch),
                    planned_min_finger_z_m=self.cpu(clear),planned_line_error_m=self.cpu(err),
                    ik_position_error_m=self.cpu(pe),ik_rotation_error_rad=self.cpu(ae)))
            planned=good;goals.append((goal,p,q));prev=torch.where(good[:,None],goal,prev);previous_p=p
            if not bool(planned.any()):break
        return dict(goals=goals,records=records,planned=planned,final_joints=prev,segments=segments,
            min_clearance=min_clearance,max_path_error=max_path_error,max_joint_step=max_joint_step)

    def choose_grasp_orientation_path(self,gp,gq,approach,active):
        """Choose jaw symmetry using the same pregrasp, approach and lift path planner as physical execution."""
        from ral_isaac_sr5_control import quat_mul
        current=self.joints();p0,q0,_=self.ctl.tcp_pose();p0=p0.clone();q0=q0.clone()
        flip=gq.new_tensor([0.,0.,0.,1.]).expand_as(gq)
        alternatives=(gq,quat_mul(gq,flip));plans=[];valid=[];costs=[]
        pre=gp-.10*approach;up=gp.clone();up[:,2]+=.10
        for q in alternatives:
            pplan=self.plan_move("pregrasp",p0,q0,current,pre,q,active,linear=False,record_details=False)
            aplan=self.plan_move("approach",pre,q,pplan["final_joints"],gp,q,pplan["planned"],linear=True,record_details=False)
            lplan=self.plan_move("lift",gp,q,aplan["final_joints"],up,q,aplan["planned"],linear=True,record_details=False)
            ok=lplan["planned"]
            cost=(pplan["final_joints"]-current).norm(dim=1)
            cost+=(aplan["final_joints"]-pplan["final_joints"]).norm(dim=1)
            cost+=.3*(lplan["final_joints"]-aplan["final_joints"]).norm(dim=1)
            plans.append(dict(pregrasp=pplan,approach=aplan,lift=lplan))
            valid.append(ok);costs.append(torch.where(ok,cost,torch.full_like(cost,1e6)))
        other=valid[1]&(~valid[0]|(costs[1]<costs[0]))
        chosen=torch.where(other[:,None],alternatives[1],alternatives[0])
        ok=valid[0]|valid[1]
        phases={}
        for name in ("pregrasp","approach","lift"):
            a0=plans[0][name];a1=plans[1][name]
            phases[name]=dict(
                passed=self.cpu(torch.where(other,a1["planned"],a0["planned"])),
                min_clearance_m=self.cpu(torch.where(other,a1["min_clearance"],a0["min_clearance"])),
                max_joint_step_rad=self.cpu(torch.where(other,a1["max_joint_step"],a0["max_joint_step"])),
                max_path_error_m=self.cpu(torch.where(other,a1["max_path_error"],a0["max_path_error"])),
                segments=self.cpu(torch.where(other,torch.full((self.n,),a1["segments"],device=self.device),
                    torch.full((self.n,),a0["segments"],device=self.device))))
        chosen_clear=torch.stack([torch.where(other,plans[1][k]["min_clearance"],plans[0][k]["min_clearance"]) for k in ("pregrasp","approach","lift")]).amin(0)
        diagnostics=dict(phases=phases,path_preflight_passed=self.cpu(ok),symmetry_flipped=self.cpu(other),
            min_clearance_m=self.cpu(chosen_clear),
            total_joint_travel_rad=self.cpu(torch.where(other,costs[1],costs[0])))
        return chosen,ok,other,diagnostics

    def move(self,name,gp,gq,active,linear=True,trace_callback=None):
        start=time.monotonic();n=self.n;dev=self.device;cpu=self.cpu
        p0,q0,_=self.ctl.tcp_pose();p0=p0.clone();q0=q0.clone()
        current=self.joints()
        plan=self.plan_move(name,p0,q0,current,gp,gq,active,linear=linear)
        goals=plan["goals"];records=plan["records"];planned=plan["planned"];segments=plan["segments"]
        live=planned.clone();minimum=torch.full((n,),float("inf"),device=dev);max_path=torch.zeros(n,device=dev)
        steps=0
        for j,(goal,pp,qq) in enumerate(goals):
            if not bool(live.any()):break
            cur=self.joints();delta=goal-cur
            pstart,_,_=self.ctl.tcp_pose();pstart=pstart.clone()
            vec=pp-pstart;length2=vec.square().sum(1).clamp_min(1e-10)
            dur=(delta.abs().amax(1)*1.5/(.7*self.dt)).ceil().long().clamp(8,1200)
            dur=torch.where(live,dur,torch.zeros_like(dur));streak=torch.zeros(n,dtype=torch.long,device=dev)
            for k in range(int(dur.max())+100):
                p,q,_=self.ctl.tcp_pose();z=self.clearance(p,q);minimum=torch.minimum(minimum,z)
                f=((k+1)/dur.clamp_min(1)).clamp(0.,1.)[:,None];f=f*f*(3-2*f)
                reference=cur+f*delta
                live&=torch.isfinite(p).all(1)&torch.isfinite(q).all(1)&(z>=-.001)
                if linear:
                    along=((p-pstart)*vec).sum(1)/length2
                    err=(p-(pstart+along.clamp(0.,1.)[:,None]*vec)).norm(dim=1)
                    max_path=torch.maximum(max_path,err);live&=err<.012
                self.robot.set_joint_position_target(torch.where(live[:,None],reference,self.joints()),joint_ids=self.ctl.arm_ids)
                self.step();steps+=1
                p,q,_=self.ctl.tcp_pose();pe=(p-pp).norm(dim=1);ae=orientation_error(qq,q).norm(dim=1)
                hit=live&(k+1>=dur)&(pe<.004)&(ae<.04)
                streak=torch.where(hit,streak+1,torch.zeros_like(streak))
                if trace_callback is not None and k%4==0:trace_callback(name,steps,live)
                if k%4==3 and bool((~live|(streak>=3)).all()):break
            live&=streak>=3
        p,q,_=self.ctl.tcp_pose();pe=(p-gp).norm(dim=1);ae=orientation_error(gq,q).norm(dim=1)
        result=live&(pe<.006)&(ae<.05)&(self.clearance(p,q)>=-.001)
        return result,dict(phase=name,controller="tensor_cartesian" if linear else "tensor_free_transit",
            steps=steps,success=cpu(result),plan_success=cpu(planned),plan_records=records,planned_segments=segments,
            min_finger_z_m=cpu(torch.where(torch.isfinite(minimum),minimum,torch.zeros_like(minimum))),
            min_finger_z_observed=steps>0,max_path_error_m=cpu(max_path),final_position_error_m=cpu(pe),
            final_rotation_error_rad=cpu(ae),target_local=cpu(gp-self.o),actual_local=cpu(p-self.o),
            wall_seconds=time.monotonic()-start)
