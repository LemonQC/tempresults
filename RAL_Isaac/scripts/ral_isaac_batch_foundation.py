"""Actual GPU physics stress test, independent of cameras and GraspNet.
Every world physically closes, lifts, holds, opens and releases a rigid cuboid.
No object/robot state writes during the trial; only episode initialization.
No force labels: pose retention, jaw opening and release are measured here.
"""
import math,time,json
import torch
from ral_isaac_sr5_control import quat_apply,quat_inv,quat_mul,orientation_error
from ral_isaac_tensor_executor import TensorExecutor
from ral_isaac_manifest import write

@torch.no_grad()
def run(a,sim,robot,obj,ctl,step,ri,order,o,dt,ik):
    n=len(o);dev=o.device;allmask=torch.ones(n,dtype=torch.bool,device=dev)
    qhome=robot.data.default_joint_pos.clone()
    homep,homeq,_=ctl.tcp_pose();homep=homep.clone();homeq=homeq.clone()
    gen=torch.Generator(device=dev);gen.manual_seed(a.seed)
    step_count=0
    def tick():
        nonlocal step_count
        step();step_count+=1
    exe=TensorExecutor(robot,ctl,ik,o,tick,dt)
    def cpu(x):return x.detach().cpu().tolist()
    def jaw(v,active=None):
        x=torch.full((n,2),v,device=dev)
        if active is not None:x=torch.where(active[:,None],x,torch.full_like(x,.04))
        ctl.command_jaws(x)
    def pose():return obj.data.root_pose_w[order].clone()
    def init():
        # Independent workspace positions and orientations, upright stable boxes.
        r=torch.rand((n,3),device=dev,generator=gen)
        p=o.clone();p[:,0]+=.56+(r[:,0]-.5)*.12;p[:,1]+=(r[:,1]-.5)*.14;p[:,2]=.034
        th=(r[:,2]-.5)*math.pi/3
        yaw=torch.stack((torch.cos(th/2),torch.zeros_like(th),torch.zeros_like(th),torch.sin(th/2)),1)
        x=obj.data.root_pose_w.clone();x[order]=torch.cat((p,yaw),1)
        robot.reset();obj.reset()
        robot.write_joint_state_to_sim(qhome,torch.zeros_like(qhome));robot.set_joint_position_target(qhome)
        obj.write_root_pose_to_sim(x);obj.write_root_velocity_to_sim(torch.zeros_like(obj.data.root_vel_w))
        robot.write_data_to_sim();obj.write_data_to_sim();sim.forward();robot.update(dt);obj.update(dt)
        anchor=pose();streak=torch.zeros(n,dtype=torch.long,device=dev)
        for k in range(800):
            tick();pp=pose();vel=obj.data.root_vel_w[order];tcp,qq,_=ctl.tcp_pose()
            good=(vel[:,:3].norm(dim=1)<.01)&(vel[:,3:].norm(dim=1)<.08)&((pp[:,:3]-anchor[:,:3]).norm(dim=1)<.002)&(orientation_error(pp[:,3:7],anchor[:,3:7]).norm(dim=1)<.035)
            good&=((tcp-homep).norm(dim=1)<.006)&(orientation_error(homeq,qq).norm(dim=1)<.05)&(robot.data.joint_vel[:,ctl.arm_ids].abs().amax(1)<.05)
            streak=torch.where(good,streak+1,torch.zeros_like(streak))
            anchor=torch.where((streak==0)[:,None],pp,anchor)
            if k%8==7 and bool((streak>=160).all()):break
        return streak>=160,pose(),yaw
    def progress(stage,**kw):
        print("RAL_BATCH_FOUNDATION",json.dumps(dict(stage=stage,worlds=n,physics_ticks=step_count,**kw)),flush=True)
    summary=dict(protocol="sr5_tensor_physical_stress_v1",status="RUNNING",worlds=n,physical_gpu=True,cameras=False,graspnet=False,
        fixture_mm=[45,40,60],seed=a.seed,rounds_requested=a.rounds,rounds=[],formal_ready=False,
        grasp_evidence="actual lift and relative hold, jaw gap, physical release; no contact-force measurement")
    start_all=time.monotonic()
    for r in range(a.rounds):
        start=time.monotonic();ticks0=step_count
        ready,p0,yaw=init()
        progress("settled",round=r,ready=int(ready.sum()))
        gp=p0[:,:3].clone();gp[:,2]+=.010
        # Use box yaw and calibrated top-down TCP orientation.
        gq=quat_mul(yaw,homeq)
        pre=gp.clone();pre[:,2]+=.10
        live,d1=exe.move("pregrasp",pre,gq,ready,linear=False);prego=live.clone()
        progress("pregrasp",round=r,success=int(live.sum()))
        live,d2=exe.move("approach",gp,gq,live,linear=True)
        displacement=(pose()[:,:3]-p0[:,:3]).norm(dim=1)
        live&=displacement<=.025;approached=live.clone()
        progress("approach",round=r,success=int(live.sum()))
        for k in range(160):
            jaw(.04*max(0.,1.-(k+1)/80.),live);tick()
        gap=robot.data.joint_pos[:,ctl.jaw_ids].clone()
        live&=(gap>.003).all(1)&(gap<.039).all(1);closed=live.clone()
        lift=gp.clone();lift[:,2]+=.10
        live,d3=exe.move("lift",lift,gq,live,linear=True);lift_motion=live.clone()
        streak=torch.zeros(n,dtype=torch.long,device=dev);rel0=None;peak_slip=torch.zeros(n,device=dev)
        for k in range(80):
            tick();p,q,_=ctl.tcp_pose();x=pose();rel=quat_apply(quat_inv(q),x[:,:3]-p)
            if rel0 is None:rel0=rel.clone()
            slip=(rel-rel0).norm(dim=1);peak_slip=torch.maximum(peak_slip,slip)
            good=live&(x[:,2]-p0[:,2]>=.06)&(slip<.012)
            streak=torch.where(good,streak+1,torch.zeros_like(streak))
        lifted=pose();held=live&(streak>=40)
        progress("lift_hold",round=r,success=int(held.sum()))
        jaw(.04)
        for _ in range(160):tick()
        released=held&((lifted[:,2]-pose()[:,2])>.04)
        success=held&released
        seconds=time.monotonic()-start
        def compact(d):
            return {k:v for k,v in d.items() if k not in ("plan_records","target_local","actual_local")}
        row=dict(round=r,requested=n,ready=int(ready.sum()),pregrasp=int(prego.sum()),approach=int(approached.sum()),closed=int(closed.sum()),lift_motion=int(lift_motion.sum()),
            held=int(held.sum()),released=int(released.sum()),success=int(success.sum()),wall_seconds=seconds,
            physics_ticks=step_count-ticks0,world_steps_per_second=n*(step_count-ticks0)/max(seconds,1e-6),
            phase=[compact(d1),compact(d2),compact(d3)],failed_env_ids=cpu(ri[~success]),
            lift_m=cpu(lifted[:,2]-p0[:,2]),hold_steps=cpu(streak),peak_slip_m=cpu(peak_slip),jaw_pos_m=cpu(gap),success_mask=cpu(success))
        summary["rounds"].append(row)
        summary.update(rounds_completed=r+1,requested=n*(r+1),success=sum(x["success"] for x in summary["rounds"]),
                       physics_ticks=step_count,wall_seconds=time.monotonic()-start_all)
        summary["success_rate"]=summary["success"]/summary["requested"]
        write(a.out/"batch_foundation_summary.json",summary)
        write(a.out/f"batch_round_{r:03d}.json",row)
        progress("round_complete",round=r,success=row["success"],seconds=seconds)
    summary["status"]="COMPLETE";summary["pass"]=summary["success_rate"]>=.99
    write(a.out/"batch_foundation_summary.json",summary)
    progress("complete",success=summary["success"],requested=summary["requested"],success_rate=summary["success_rate"],passed=summary["pass"])
    return 0 if summary["pass"] else 2
