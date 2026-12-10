"""Privileged-state physical PPO pilot, not a formal RAL result.
Object state writes are confined to episode resets. A terminal success requires
actual target-filtered bilateral contact, lift and sustained hold. The bounded
terminal verifier replays object-relative GraspNet candidates from M3; it does
not run online GraspNet or prove that other grasps are impossible.
"""
import json, math, time, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from isaaclab.utils.math import quat_from_matrix, matrix_from_quat
from ral_isaac_manifest import write
from ral_isaac_sr5_control import quat_apply, quat_inv, quat_mul, orientation_error
from ral_isaac_primitives import assemble

class ActorCritic(nn.Module):
    def __init__(self,n):
        super().__init__()
        def net(out):
            return nn.Sequential(nn.Linear(n,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,out))
        self.actor=net(6);self.critic=net(1);self.logstd=nn.Parameter(torch.full((6,),-.5))
        nn.init.orthogonal_(self.actor[-1].weight,.01);nn.init.zeros_(self.actor[-1].bias)
    def dist(self,x):
        return Normal(self.actor(x),self.logstd.clamp(-3.,1.).exp().expand(x.shape[0],-1))
    def value(self,x):return self.critic(x).squeeze(-1)
    @staticmethod
    def logp(d,z):
        return (d.log_prob(z)-2*(math.log(2.)-z-torch.nn.functional.softplus(-2*z))).sum(-1)

def run_training(a,sim,robot,obj,ctl,step,contacts,ri,order,o,lo,hi,row,dt,visual_cameras=None):
    torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)
    device=robot.device;n=len(ri)
    def t(x):return torch.as_tensor(x,dtype=torch.float32,device=device)
    def serial(x):return x.detach().cpu().tolist()
    def pose():return obj.data.root_pose_w[order].clone()
    def local_pose():
        x=pose();x[:,:3]-=o;return x
    def stable():
        x=local_pose();v=obj.data.root_vel_w[order]
        return torch.isfinite(x).all(1)&torch.isfinite(v).all(1)&(x[:,0]>.18)&(x[:,0]<1.05)&(x[:,1].abs()<.32)&(x[:,2]>-.03)&(x[:,2]<.32)&(v[:,:3].norm(dim=-1)<.03)&(v[:,3:].norm(dim=-1)<.2)
    all_mask=torch.ones(n,dtype=torch.bool,device=device)
    data=json.loads(a.bank.read_text())
    if data.get("protocol")!="ral_m3_pilot_positive_bank_v1":raise RuntimeError("Wrong M3 bank protocol")
    positives=[]
    for r in data["records"]:
        if r["object_id"]!=row["object_id"] or not r["physical_success"] or r["lift_m"]<.06 or r["hold_steps"]<40:continue
        p=t(r["before"]);g=t(r["candidate"]["tcp"]);q=quat_from_matrix(t(r["candidate"]["rotation"]))
        offset=quat_apply(quat_inv(p[3:7]),g-p[:3]);relq=quat_mul(quat_inv(p[3:7]),q)
        origin=t([round((float(p[0])-.56)/2.5)*2.5,round(float(p[1])/2.5)*2.5,0.])
        p[:3]-=origin
        if not (.18<float(p[0])<1.05 and abs(float(p[1]))<.32):raise RuntimeError("M3 world origin conversion failed")
        positives.append(dict(pose=serial(p),grasp_offset=serial(offset),grasp_quat=serial(relq),source="M3:"+r["job"]+":"+str(r["env"])))
    if not positives:raise RuntimeError("No physical positives for selected object")
    init_bank_count=len(positives)
    finger=t([[x,y,z] for x in (-.052,.052) for y in (-.012,.012) for z in (-.0385,.0165)])
    tool=t([[x,y,z] for x in (-.0575,.0575) for y in (-.035,.035) for z in (-.1085,.0165)])
    corners=t([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])-t([.56,0.,.35])
    def envelope():
        x=pose()
        pts=quat_apply(x[:,None,3:7].expand(-1,8,-1),corners[None].expand(n,-1,-1))+x[:,None,:3]
        return pts.amin(1),pts.amax(1)
    def clearance(p,q,pts=tool):
        return (quat_apply(q[:,None].expand(-1,len(pts),-1),pts[None].expand(n,-1,-1))+p[:,None])[:,:,2].amin(1)
    qhome=robot.data.default_joint_pos.clone()
    lim=robot.data.soft_joint_pos_limits[:,ctl.arm_ids]
    targets=qhome[:,ctl.arm_ids].clone()
    downq=quat_from_matrix(t([[0.,-1.,0.],[-1.,0.,0.],[0.,0.,-1.]]).expand(n,-1,-1))
    def jaws(x):
        ctl.command_jaws(torch.full((n,2),x,device=device))
    @torch.no_grad()
    def reset(states):
        nonlocal targets
        ctl.reset();q=qhome.clone()
        robot.write_joint_state_to_sim(q,torch.zeros_like(q))
        robot.set_joint_position_target(q);robot.write_data_to_sim()
        x=obj.data.root_pose_w.clone();p=t(states).clone();p[:,:3]+=o;p[:,2]+=.003
        x[order]=p
        obj.write_root_pose_to_sim(x);obj.write_root_velocity_to_sim(torch.zeros_like(obj.data.root_vel_w));obj.reset();obj.write_data_to_sim()
        for s in contacts.values():s.reset()
        sim.forward();robot.update(dt);obj.update(dt)
        targets=qhome[:,ctl.arm_ids].clone()
        for _ in range(240):step()
    @torch.no_grad()
    def drive(gp,gq,active):
        nonlocal targets
        p,q,off=ctl.tcp_pose();ep=gp-p;er=orientation_error(gq,q)
        j=ctl.jacobian(off);jt=j.transpose(1,2)
        error=torch.cat((ep*.20,er*.15),-1)
        # solve_ex permits detecting a singular/nonfinite batch without throwing
        solved,info=torch.linalg.solve_ex(j@jt+.05**2*ctl.eye,error.unsqueeze(-1))
        dq=(jt@solved).squeeze(-1)
        valid=torch.isfinite(dq).all(1)&torch.isfinite(ep).all(1)&torch.isfinite(er).all(1)&(info==0)
        cur=robot.data.joint_pos[:,ctl.arm_ids]
        proposal=targets+torch.nan_to_num(dq,nan=0.,posinf=0.,neginf=0.).clamp(-.008,.008)
        proposal=torch.maximum(torch.minimum(proposal,cur+.08),cur-.08)
        proposal=torch.maximum(torch.minimum(proposal,lim[...,1]),lim[...,0])
        targets=torch.where((active&valid)[:,None],proposal,cur)
        robot.set_joint_position_target(targets,joint_ids=ctl.arm_ids);step()
        return valid,ep.norm(dim=-1),er.norm(dim=-1)
    @torch.no_grad()
    def phase(gp,gq,active,waypoints=80):
        p,q,_=ctl.tcp_pose()
        tr=assemble([(p.clone(),q.clone()),(gp,gq)],[waypoints])
        idx=torch.zeros(n,dtype=torch.long,device=device);age=torch.zeros_like(idx);ids=torch.arange(n,device=device)
        bad=~active.clone();done=torch.zeros_like(bad)
        for k in range(waypoints*18+400):
            goal=tr[ids,idx];valid,pe,er=drive(goal[:,:3],goal[:,3:],~bad)
            bad|=(~valid|(age>400)|(pe>.10))&~done
            reached=(pe<.006)&(er<.05)&~bad
            done|=reached&(idx==waypoints-1)
            adv=reached&(idx<waypoints-1);idx+=adv.long();age=torch.where(adv,torch.zeros_like(age),age+1)
            if bool((bad|done).all()):break
        return done&~bad
    def forces():
        ff=[]
        for i in range(n):
            env=int(ri[i]);f=[]
            for side in ("left","right"):
                sensor=contacts[env,side];sensor.update(dt,force_recompute=True);mat=sensor.data.force_matrix_w
                if mat is None or mat.numel()==0:raise RuntimeError("Target contact sensor not initialized")
                f.append(mat.norm(dim=-1).max())
            ff.append(torch.stack(f))
        return torch.stack(ff)
    def gravity(q):
        return quat_apply(quat_inv(q),t([0.,0.,1.]).expand(q.shape[0],-1))
    def distance(x):
        # Distance to SET of known success orientations, expressed as support
        # direction in object coordinates. No reference XY or fixed target.
        refs=t([r["pose"][3:7] for r in positives])
        return (gravity(x[:,3:7])[:,None]-gravity(refs)[None]).norm(dim=-1).amin(1)
    @torch.no_grad()
    def retreat(active):
        p,q,_=ctl.tcp_pose();p=p.clone();p[:,2]=torch.maximum(p[:,2],torch.full_like(p[:,2],.26))
        return phase(p,q.clone(),active,65)
    @torch.no_grad()
    def verify(active):
        # Actual physical replay, no reset or attachment between state and lift.
        active=retreat(active)
        jaws(.04)
        for _ in range(100):step()
        before=local_pose();active&=stable()
        x=pose();p,q,_=ctl.tcp_pose();gp=p.clone();gq=q.clone()
        selected=torch.full((n,),-1,dtype=torch.long,device=device)
        best=torch.full((n,),-1e6,device=device)
        for j,b in enumerate(positives):
            qq=quat_mul(x[:,3:7],t(b["grasp_quat"]).expand(n,-1))
            pp=x[:,:3]+quat_apply(x[:,3:7],t(b["grasp_offset"]).expand(n,-1))
            direction=quat_apply(qq,t([0.,0.,1.]).expand(n,-1))
            # Symmetric fingers: choose closer equivalent wrist orientation.
            alt=quat_mul(qq,t([0.,0.,0.,1.]).expand(n,-1))
            qq=torch.where(((alt*q).sum(-1).abs()>(qq*q).sum(-1).abs())[:,None],alt,qq)
            score=-direction[:,2]-.10*orientation_error(qq,q).norm(dim=-1)
            feasible=(direction[:,2]<-.45)&(clearance(pp,qq,finger)>.004)&(pp[:,2]<.30)&active
            take=feasible&(score>best);best=torch.where(take,score,best)
            gp=torch.where(take[:,None],pp,gp);gq=torch.where(take[:,None],qq,gq)
            selected=torch.where(take,torch.full_like(selected,j),selected)
        candidate=selected>=0;active&=candidate
        if bool(active.any()):
            direction=quat_apply(gq,t([0.,0.,1.]).expand(n,-1))
            pre=gp-.10*direction
            active=phase(pre,gq,active,100)
            active=phase(gp,gq,active,80)
            drift=(local_pose()[:,:3]-before[:,:3]).norm(dim=-1)
            active&=drift<.025
            for k in range(160):
                opening=.04*max(0.,1.-(k+1)/80.)
                ctl.command_jaws(torch.where(active[:,None],torch.full((n,2),opening,device=device),torch.full((n,2),.04,device=device)));step()
            active&=(forces()>.1).all(1)
            lift=gp.clone();lift[:,2]+=.10
            active=phase(lift,gq,active,100)
        run=torch.zeros(n,dtype=torch.long,device=device);rel0=None
        if bool(active.any()):
            for k in range(80):
                step();now,rot,_=ctl.tcp_pose();x=pose()
                rel=quat_apply(quat_inv(rot),x[:,:3]-now)
                if rel0 is None:rel0=rel.clone()
                good=active&(x[:,2]-before[:,2]>=.06)&((rel-rel0).norm(dim=-1)<.012)&(forces()>.1).all(1)
                run=torch.where(good,run+1,torch.zeros_like(run))
        success=active&(run>=40)
        # State that preceded the physical grasp, not the lifted state.
        return success,before,gp,gq,selected,run
    def add_positive(before,gp,gq,success,source):
        for i in torch.where(success)[0].cpu().tolist():
            p=before[i].clone();world=p[:3]+o[i]
            off=quat_apply(quat_inv(p[3:7]),gp[i]-world);qq=quat_mul(quat_inv(p[3:7]),gq[i])
            # Preserve pose/relative grasp, deduplicate near-identical orientations
            # and grasp transforms, keeping initial bank entries untouched.
            if any(float((gravity(p[None,3:7])[0]-gravity(t(b["pose"][3:7])[None])[0]).norm())<.035 and float((off-t(b["grasp_offset"])).norm())<.008 for b in positives):continue
            if len(positives)<256:
                positives.append(dict(pose=serial(p),grasp_offset=serial(off),grasp_quat=serial(qq),source=source))
    @torch.no_grad()
    def setup_contact(active,random_side=True,margin=.024):
        mn,mx=envelope();center=(mn+mx)*.5
        sign=t(rng.choice([-1.,1.],size=n)) if random_side else torch.ones(n,device=device)
        near=center.clone();near[:,1]=torch.where(sign>0,mn[:,1]-margin,mx[:,1]+margin)
        near[:,2]=torch.maximum(mx[:,2]-.020,torch.full_like(center[:,2],.045))
        high=near.clone();high[:,2]=torch.maximum(mx[:,2]+.12,torch.full_like(center[:,2],.25))
        jaws(0.)
        for _ in range(100):step()
        active=phase(high,downq,active,80);active=phase(near,downq,active,70)
        return active,sign,near
    # Recheck the M3 reference in the exact training scene before starting.
    seed_states=[positives[i%len(positives)]["pose"] for i in range(n)]
    reset(seed_states)
    seed_ok,_,_,_,_,_=verify(all_mask.clone())
    write(a.out/"seed_replay.json",dict(physical_success=serial(seed_ok),count=int(seed_ok.sum()),worlds=n,bank_count=init_bank_count))
    print("RAL_PPO_SEED_REPLAY",int(seed_ok.sum()),"/",n,flush=True)
    if not bool(seed_ok.any()):raise RuntimeError("No M3 reference replay succeeded in training physics")
    pool=[]
    @torch.no_grad()
    def collect_pool():
        for rnd in range(a.pool_rounds):
            seed_states=[positives[int(x)]["pose"] for x in rng.integers(init_bank_count,size=n)]
            reset(seed_states);start=local_pose()
            active,sign,near=setup_contact(stable(),margin=.045)
            # Continuous physical perturbation of a successful-state seed.
            end=near.clone();end[:,1]+=sign*t(rng.uniform(.055,.14,n));end[:,0]+=t(rng.uniform(-.025,.025,n))
            active=phase(end,downq,active,95);active=retreat(active)
            print("RAL_PPO_REVERSE_PHYSICS",rnd,"tracked",int(active.sum()),flush=True)
            for _ in range(160):step()
            x=local_pose();delta=(x[:,:3]-start[:,:3]).norm(dim=-1)
            rot=orientation_error(x[:,3:7],start[:,3:7]).norm(dim=-1)
            valid=stable()&active&((delta>.015)|(rot>.12))
            for i in torch.where(valid)[0].cpu().tolist():
                pool.append(dict(pose=serial(x[i]),kind="physical_reverse",shift=float(delta[i]),rotation=float(rot[i]),direct=None))
            # Independent random orientation initialization, explicitly not reverse.
            q=t(rng.normal(size=(n,4)));q=q/q.norm(dim=-1,keepdim=True)
            pts=quat_apply(q[:,None].expand(-1,8,-1),corners[None].expand(n,-1,-1))
            ps=t([[.56,0.,.10] for _ in range(n)]);ps[:,2]=.08-pts[:,:,2].amin(1)
            reset(serial(torch.cat((ps,q),-1)))
            x=local_pose()
            for i in torch.where(stable())[0].cpu().tolist():pool.append(dict(pose=serial(x[i]),kind="random_drop",direct=None))
        if not pool:raise RuntimeError("No stable reverse or random starts")
        # Direct-grasp replay audit. Failure means bounded verifier failure,
        # not proof of universal ungraspability.
        for begin in range(0,len(pool),n):
            items=pool[begin:begin+n];states=[b["pose"] for b in items]
            reset(states+[states[0]]*(n-len(states)))
            ok,_,_,_,chosen,_=verify(stable())
            print("RAL_PPO_DIRECT_AUDIT",begin,"success",int(ok[:len(items)].sum()),"of",len(items),flush=True)
            for i,b in enumerate(items):b["direct"]=bool(ok[i]);b["direct_candidate"]=int(chosen[i])
        write(a.out/"initial_pool.json",dict(records=pool,reverse_count=sum(b["kind"]=="physical_reverse" for b in pool),direct_replay_failures=sum(not b["direct"] for b in pool)))
    collect_pool()
    print("RAL_PPO_POOL_READY",len(pool),"reverse",sum(b["kind"]=="physical_reverse" for b in pool),"bounded_direct_fail",sum(not b["direct"] for b in pool),flush=True)
    def sample_pool():
        rr=[b for b in pool if b["kind"]=="physical_reverse"];randoms=[b for b in pool if b["kind"]=="random_drop"]
        chosen=[]
        for i in range(n):
            subset=(rr if rng.random()<.7 else randoms) or rr or randoms
            hard=[b for b in subset if not b["direct"]]
            if hard and rng.random()<.85:subset=hard
            chosen.append(subset[int(rng.integers(len(subset)))])
        return chosen
    def observe(last):
        x=local_pose();p,q,_=ctl.tcp_pose();v=obj.data.root_vel_w[order]
        # Privileged object pose/velocity only for first simulation pilot.
        state=torch.cat((x[:,:3],gravity(x[:,3:7]),x[:,3:7],v,p-o,p-pose()[:,:3],q,robot.data.joint_pos[:,ctl.arm_ids],robot.data.joint_vel[:,ctl.arm_ids],last),-1)
        return torch.nan_to_num(state,nan=0.,posinf=0.,neginf=0.).clamp(-10.,10.)
    model=ActorCritic(observe(torch.zeros((n,6),device=device)).shape[1]).to(device)
    optim=torch.optim.Adam(model.parameters(),lr=3e-4)
    visual=None
    if a.visual:
        from ral_isaac_visual_student import VisualRollout
        visual=VisualRollout(a,sim,robot,ctl,ri,o,visual_cameras,dt)
    first=0;history=[];total_samples=0
    if a.resume:
        ck=torch.load(a.resume,map_location=device,weights_only=False)
        if ck["object_id"]!=row["object_id"]:raise RuntimeError("Resume object mismatch")
        model.load_state_dict(ck["model"]);optim.load_state_dict(ck["optimizer"]);first=ck["update"]+1
        positives=ck["positives"];history=ck.get("history",[])
        total_samples=sum(x.get("ppo_samples",0) for x in history)
        if visual is not None and "visual_model" in ck:visual.restore(ck)
    def checkpoint(update):
        ck=dict(update=update,object_id=row["object_id"],model=model.state_dict(),optimizer=optim.state_dict(),positives=positives,history=history,formal_ready=False)
        if visual is not None:ck.update(visual.checkpoint())
        tmp=a.out/"latest.tmp";torch.save(ck,tmp);tmp.replace(a.out/"latest.pt")
        write(a.out/"online_positive_bank.json",dict(protocol="ral_m4_replay_positive_pilot_v1",formal_ready=False,records=positives))
    write(a.out/"training_config.json",dict(object_id=row["object_id"],worlds=n,updates=a.updates,horizon=a.horizon,substeps=a.substeps,seed=a.seed,initial_bank_count=init_bank_count,reverse_fraction=.7,obs="privileged teacher; dual-view RGB-D PointNet-GRU student" if visual else "privileged state only",visual_points=a.visual_points if visual else 0,visual_archive=a.visual_archive if visual else None,action="free 6DoF TCP increments",terminal="physical object-relative candidate replay; not online GraspNet",formal_ready=False))
    for upd in range(first,a.updates):
        ts=time.time();chosen=sample_pool();reset([b["pose"] for b in chosen])
        alive,_,_=setup_contact(stable())
        start_valid=alive.clone()
        # The setup is an approach only. Record its displacement separately.
        start=local_pose();base=t([b["pose"] for b in chosen]);setup_shift=(start[:,:3]-base[:,:3]).norm(dim=-1)
        alive&=setup_shift<.025;start_valid=alive.clone()
        last=torch.zeros((n,6),device=device);buf=[];touch_motion=torch.zeros(n,device=device)
        frames=[];teacher=[];executed=[];supervision=[]
        for k in range(a.horizon):
            with torch.no_grad():
                ob=observe(last);d=model.dist(ob);z=d.sample();act=z.tanh();lp=model.logp(d,z);val=model.value(ob)
                if visual is not None:
                    frames.append(visual.capture(last));teacher.append(d.mean.tanh().clone());executed.append(act.clone());supervision.append(ob.clone())
                p,q,_=ctl.tcp_pose();prev=local_pose();old_d=distance(prev)
                gp=p+act[:,:3]*.012
                rv=act[:,3:]*.10;angle=rv.norm(dim=-1,keepdim=True);dq=torch.cat((torch.cos(angle/2),rv*torch.sin(angle/2)/angle.clamp_min(1e-8)),1)
                gq=quat_mul(dq,q)
                gp[:,0]=torch.maximum(torch.minimum(gp[:,0],o[:,0]+1.0),o[:,0]+.20)
                gp[:,1]=torch.maximum(torch.minimum(gp[:,1],o[:,1]+.32),o[:,1]-.32)
                gp[:,2]=gp[:,2].clamp(.035,.30)
                gp[:,2]+=(.008-clearance(gp,gq)).clamp_min(0.)
                mask=alive.clone()
                for _ in range(a.substeps):
                    valid,_,_=drive(gp,gq,alive);alive&=valid
                new=local_pose();moved=(new[:,:3]-prev[:,:3]).norm(dim=-1)
                touch_motion+=moved
                # No XY target. Potential difference to the whole positive set;
                # final physical success dominates the shaping term.
                reward=(old_d-distance(new))*1.5-.005*act.square().sum(-1)
                inside=torch.isfinite(new).all(1)&(new[:,0]>.17)&(new[:,0]<1.08)&(new[:,1].abs()<.35)&(new[:,2]>-.04)
                alive&=inside;reward=torch.where(mask,reward-2.*(~alive).float(),torch.zeros_like(reward))
                buf.append((ob,z,lp,val,reward,mask,alive.clone()))
                last=act
        print("RAL_PPO_ROLLOUT",upd,"valid",int(start_valid.sum()),"terminal",int(alive.sum()),flush=True)
        terminal_visual=visual.capture(last) if visual is not None else None
        with torch.no_grad():
            success,before,gp,gq,selected,hold=verify(alive)
            # Physical terminal success, not orientation distance.
            buf[-1][4].add_(success.float()*10.)
            direct_fail=torch.tensor([not b["direct"] for b in chosen],device=device)
            rescue=success&direct_fail&start_valid
            rews=torch.stack([b[4] for b in buf]);vals=torch.stack([b[3] for b in buf]);adv=torch.zeros_like(rews);gae=torch.zeros(n,device=device)
            for k in reversed(range(a.horizon)):
                nextv=vals[k+1] if k+1<a.horizon else torch.zeros_like(gae)
                cont=buf[k][6].float() if k+1<a.horizon else torch.zeros_like(gae)
                gae=rews[k]+.99*nextv*cont-vals[k]+.99*.95*cont*gae;adv[k]=gae
            returns=adv+vals
            obs=torch.cat([b[0] for b in buf]);lat=torch.cat([b[1] for b in buf]);oldlp=torch.cat([b[2] for b in buf])
            mask=torch.cat([b[5] for b in buf]);idx=torch.where(mask)[0];adv=adv.flatten();returns=returns.flatten()
            if len(idx)>1:adv=(adv-adv[idx].mean())/adv[idx].std(unbiased=False).clamp_min(1e-6)
        losses=[]
        for epoch in range(4):
            for ids in idx[torch.randperm(len(idx),device=device)].split(256):
                if not len(ids):continue
                d=model.dist(obs[ids]);lp=model.logp(d,lat[ids]);ratio=(lp-oldlp[ids]).clamp(-20,20).exp()
                pl=-torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids]).mean()
                vl=(model.value(obs[ids])-returns[ids]).square().mean()
                loss=pl+.5*vl-.001*d.entropy().sum(-1).mean()
                if not torch.isfinite(loss):raise RuntimeError("Nonfinite PPO loss")
                optim.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),.5);optim.step();losses.append(float(loss.detach()))
        with torch.no_grad():add_positive(before,gp,gq,success,"PPO_update_"+str(upd))
        rec=dict(update=upd,worlds=n,valid_rollouts=int(start_valid.sum()),ppo_samples=int(len(idx)),loss=float(np.mean(losses)) if losses else None,
                 mean_return=float(rews.sum(0).mean()),physical_success=int(success.sum()),bounded_replay_rescues=int(rescue.sum()),
                 initial_direct_fail=int((direct_fail&start_valid).sum()),reverse_starts=sum(b["kind"]=="physical_reverse" for b in chosen),
                 mean_object_motion_m=float(touch_motion.mean()),bank_count=len(positives),wall_seconds=time.time()-ts)
        total_samples+=len(idx);rec["cumulative_ppo_samples"]=total_samples
        if visual is not None:
            rec.update(visual.train_archive(upd,frames,teacher,executed,rews,torch.stack([b[5] for b in buf]),success,row["object_id"],[b["kind"] for b in chosen],torch.stack(supervision),terminal_visual))
        history.append(rec)
        write(a.out/"training_progress.json",dict(status="TRAINING_PILOT",formal_ready=False,latest=rec,history=history))
        with (a.out/"train.jsonl").open("a") as f:f.write(json.dumps(rec)+"\n")
        print("RAL_PPO_UPDATE",json.dumps(rec),flush=True)
        if (upd+1)%a.checkpoint_every==0 or upd==first or upd+1==a.updates:checkpoint(upd)
        if not len(idx):raise RuntimeError("No valid PPO transitions; inspect setup")
    write(a.out/"summary.json",dict(status="PPO_PILOT_COMPLETE",formal_ready=False,updates=len(history),last=history[-1] if history else None,bank_count=len(positives)))
    return 0
