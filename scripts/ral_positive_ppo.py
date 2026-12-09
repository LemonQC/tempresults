#!/usr/bin/env python3
"""Positive-only graspability recovery pilot, two matched SR5 MJWarp PPO runs.

Use physical GraspNet successes as an unordered reference set. Never train a
negative classifier or use failed-grasp labels to select initial states.
One frozen shared GPU pool, one common near-object initialization and one
held-out evaluation manifest. Random and adaptive reverse+random PPO differ
only in initialization sampling. Success during training is a POSE-SET PROXY,
not a physical grasp. Actual Top-10 grasp verification is a separate stage.

Existing CPU/GPU physics, SR5 servo profile, collision monitor and PPO network
are reused. No new packages. No fixed reference-pose assignment.
"""
import argparse
from collections import deque
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from scipy.spatial.transform import Rotation
from ral_reverse_ppo import Task, ActorCritic
from ral_reverse_bank import model_signature
from ral_upstream_env_v4 import quatmat
from ral_sr5_v9_grasp_audit import dump, serial

PROTOCOL="positive_set_recovery_v1"

def duration(seconds):
    if seconds is None:return "--:--:--"
    n=max(0,int(round(seconds)))
    return f"{n//3600:02d}:{(n%3600)//60:02d}:{n%60:02d}"
def read(p):
    return json.loads(Path(p).read_text())

def save_npz(path,**data):
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,**data)
    tmp.replace(path)

def load_data(path):
    with np.load(path,allow_pickle=False) as f:z={k:f[k].copy() for k in f.files}
    if str(z["provider"].item())!="graspnet_topk_rgbd_physical_sr5_v1":
        raise RuntimeError("Expected physically verified GraspNet dataset")
    if not (len(z["qpos"])==len(z["labels"])==len(z["phase"])==len(z["split"])==len(z["integration_state"])):
        raise RuntimeError("Dataset array lengths differ")
    if not np.isfinite(z["qpos"]).all():raise RuntimeError("nonfinite dataset")
    return z

def pose_dist(q,refs,free):
    """Returns scaled pose error for every reference and in-set proxy."""
    p=torch.cdist(q[:,free:free+3],refs[:,free:free+3])
    a=q[:,free+3:free+7];b=refs[:,free+3:free+7]
    a=a/a.norm(dim=1,keepdim=True).clamp_min(1e-8)
    b=b/b.norm(dim=1,keepdim=True).clamp_min(1e-8)
    r=2*torch.acos((a@b.T).abs().clamp(0,1))
    return p,r

class RecoveryTask(Task):
    def __init__(self,a,z,cfg):
        self.data=z
        # Old Task supplies verified native/GPU model identity and passive gate.
        # Its goal buffer is never used by the recovery policy/reward.
        train=z["split"]=="train"
        discover=z["phase"]=="discover"
        pos=np.flatnonzero(train&(z["labels"]==1))
        if not len(pos):raise RuntimeError("No successful training grasp states")
        base=dict(scene=z["scene"],signature=z["signature"],corners=z["corners"],
                  support=z["support"],goals=z["qpos"][pos],
                  positions=z["qpos"][train&discover,int(z["free"]):int(z["free"])+3])
        super().__init__(a,base,dict(pos_tol=a.pos_tol,rot_tol=a.rot_tol))
        self.refs=self.e.t(z["qpos"][pos])
        self.source_refs=pos
        self.rotation_tol=np.radians(a.rot_tol)
        self.origin=self.e.object_pos().clone()
        self.origin_rot=self.e.Q[:,self.free+3:self.free+7].clone()
        self.start_kind=torch.zeros(self.n,dtype=torch.long,device=self.device)
        self.start_level=torch.zeros_like(self.start_kind)
        self.level=0
        self.level_rates=deque(maxlen=a.curriculum_window)
        self.cohort_passes=0
        self.rng=np.random.default_rng(a.seed+109)
        self.ref_tensor=None

    def measure(self,q):
        p,r=pose_dist(q,self.refs,self.free)
        # A continuous distance to the UNION, not to one assigned pose.
        d=torch.sqrt((p/self.a.pos_tol)**2+(r/self.rotation_tol)**2)
        inside=((p<=self.a.pos_tol)&(r<=self.rotation_tol)).any(1)
        best=d.argmin(1)
        ii=torch.arange(len(q),device=q.device)
        return d[ii,best],inside,p[ii,best],r[ii,best]

    @torch.no_grad()
    def random_drops(self,count,seed):
        return self.e.sample_states(self.z,count,seed)

    @torch.no_grad()
    def reverse_drops(self,count,seed):
        """Reset-only SE(3) perturbations. No grasp checks or negative labels."""
        e=self.e;z=self.data;rng=np.random.default_rng(seed)
        q=np.tile(e.home_state.cpu().numpy(),(count,1))
        ref=self.refs.cpu().numpy()[rng.integers(len(self.refs),size=count)]
        free=self.free
        base=ref[:,free:free+7]
        level=np.arange(count)%3;rng.shuffle(level)
        low=np.array([5.,30.,90.])[level];high=np.array([30.,90.,180.])[level]
        xy=np.array([.015,.035,.05])[level]
        axis=rng.normal(size=(count,3))
        axis/=np.linalg.norm(axis,axis=1,keepdims=True).clip(1e-12)
        R=(Rotation.from_rotvec(axis*np.radians(rng.uniform(low,high))[:,None])*
           Rotation.from_quat(base[:,[4,5,6,3]])).as_matrix()
        box=z["corners"];support=z["support"]
        pts=np.einsum("kij,nj->kni",R,box)
        table=e.table.cpu().numpy();half=e.size.cpu().numpy()
        lower=table[:2]-half[:2]+.025-pts[:,:,:2].min(1)
        upper=table[:2]+half[:2]-.025-pts[:,:,:2].max(1)
        # Match the local working envelope of global random initialization.
        origin=self.z["positions"]
        lower=np.maximum(lower,origin[:,:2].min(0)-.04)
        upper=np.minimum(upper,origin[:,:2].max(0)+.04)
        ok=(lower<=upper).all(1)
        q[:,free:free+2]=np.minimum(np.maximum(base[:,:2]+rng.uniform(-1,1,(count,2))*xy[:,None],lower),upper)
        q[:,free+2]=e.tablez-np.einsum("ki,ni->kn",R[:,2,:],support).min(1)+rng.uniform(.01,.03,count)
        q[:,free+3:free+7]=Rotation.from_matrix(R).as_quat()[:,[3,0,1,2]]
        q[:,e.jaw_np]=.04
        return q[ok]

    @torch.no_grad()
    def near(self,qs):
        """One identical reset mechanism for both modes and held-out tests.

        No object edits: use the original settled object pose, solve a downward
        TCP above its visible-volume bounding box, and pass a passive gate.
        This is reset-only privileged geometry, not a learned approach policy.
        """
        if not len(qs):return qs,np.empty(0,dtype=int),dict(ik=0,stable=0)
        e=self.e;q=e.t(qs).clone()
        R=quatmat(q[:,self.free+3:self.free+7])
        pts=e.corners@R.transpose(1,2)+q[:,None,self.free:self.free+3]
        p=pts.mean(1);p[:,2]=pts[:,:,2].amax(1)+self.a.near_height
        selected=q[:,e.qa].clone()
        best=torch.full((len(q),),float("inf"),device=e.device)
        for yaw in (0.,np.pi/2,np.pi,-np.pi/2):
            rot=Rotation.from_euler("z",yaw).as_matrix()@np.diag([1.,-1.,-1.])
            j,ok,_,_=e.chain.ik(p,e.t(rot).expand(len(q),3,3).contiguous(),
                               e.home.expand(len(q),6).contiguous(),iterations=150)
            cost=(j-e.home).square().sum(1)
            take=ok&torch.isfinite(j).all(1)&(cost<best)
            selected=torch.where(take[:,None],j,selected)
            best=torch.where(take,cost,best)
        q[:,e.qa]=selected;q[:,e.jaw]=.04
        inds=torch.isfinite(best).nonzero().flatten().cpu().numpy()
        if not len(inds):return qs[:0],inds,dict(ik=0,stable=0)
        arr=q[inds].cpu().numpy().copy()
        keep,checks=self.gate(arr)
        return arr[keep],inds[keep],dict(ik=len(inds),stable=len(keep),
                                        rejected_after_ik=len(inds)-len(keep),checks=checks)

    def prepare(self,out):
        z=self.data;e=self.e;a=self.a
        train=z["split"]=="train";test=z["split"]=="test"
        # All successful TRAIN states (including success after perturbation)
        # are eligible. No test positives are allowed into the reference set.
        # Keep original physically verified positives; test GPU stability once.
        keep,ref_checks=self.gate(z["qpos"][self.source_refs])
        self.source_refs=self.source_refs[keep]
        self.refs=e.t(z["qpos"][self.source_refs])
        if len(self.refs)<a.min_refs:
            dump(out/"pool_report.json",dict(status="INSUFFICIENT_GPU_STABLE_POSITIVES",
                source_positives=int((train&(z["labels"]==1)).sum()),
                accepted=len(self.refs),checks=ref_checks))
            raise RuntimeError("Too few stable reference states")
        pools={};meta={}
        for mode,phase in (("random","discover"),("reverse","perturb")):
            # Source labels (positive, negative, or unknown) are not queried.
            # All actually settled source states are allowed into this pool.
            ix=np.flatnonzero(train&(z["phase"]==phase))
            source=z["qpos"][ix]
            if a.extra_drops:
                raw=(self.random_drops if mode=="random" else self.reverse_drops)(a.extra_drops,a.seed+(1000 if mode=="random" else 2000))
                settled=e.settle(raw) if len(raw) else np.empty((0,e.m.nq),np.float32)
            else:raw=settled=np.empty((0,e.m.nq),np.float32)
            qs=np.concatenate((source,settled),axis=0)
            ids=np.r_[ix,np.full(len(settled),-1,dtype=int)]
            if not len(qs):
                raise RuntimeError("empty "+mode+" pool")
            # Exclude proxy-trivial starts for BOTH modes, without looking at
            # physical negative labels. This is not a graspability classifier.
            with torch.no_grad():
                dist,inside,_,_=self.measure(e.t(qs))
            candidate=(~inside).cpu().numpy()
            near,ni,info=self.near(qs[candidate])
            ii=np.flatnonzero(candidate)[ni]
            if len(near):
                d=self.measure(e.t(near))[0].cpu().numpy()
                order=np.argsort(d,kind="stable")
                near=near[order];d=d[order];ii=ii[order]
            else:d=np.empty(0)
            pools[mode]=near
            pools[mode+"_difficulty"]=d
            pools[mode+"_source_id"]=ids[ii]
            meta[mode]=dict(source=len(source),generated=len(raw),settled_generated=len(settled),
                            nontrivial_proxy=int(candidate.sum()),near_ik=info["ik"],
                            accepted=len(near),near_gate=info,
                            difficulty_quantiles=np.quantile(d,[0,.25,.5,.75,1]).tolist() if len(d) else [])
        # Test is an independent random placement split, never a perturbed
        # training state. Keep every test state with feasible identical near reset.
        eval_ids=np.flatnonzero(test&(z["phase"]=="discover"))
        eval_q,ind,info=self.near(z["qpos"][eval_ids])
        eval_ids=eval_ids[ind]
        pools.update(eval=eval_q,eval_source_id=eval_ids,
                     refs=self.refs.cpu().numpy(),ref_source_id=self.source_refs)
        report=dict(status="READY" if min(len(pools["random"]),len(pools["reverse"]))>=a.min_pool and len(eval_q)>=a.min_eval else "INSUFFICIENT_SHARED_POOL",
            protocol=PROTOCOL,provider=str(z["provider"].item()),
            scene=str(z["scene"].item()),reference_count=len(self.refs),
            reference_source_ids=self.source_refs,reference_gpu_checks=ref_checks,
            pools=meta,test=dict(source=int(test.sum()),near_ik=info["ik"],
                                accepted=len(eval_q),source_ids=eval_ids,near_gate=info),
            note="Single frozen pool; source labels only used for successful references; proxy-trivial starts excluded geometrically")
        dump(out/"pool_report.json",report)
        save_npz(out/"frozen_pool.npz",**pools,signature=z["signature"],scene=z["scene"])
        print("RAL_RECOVERY_POOL",json.dumps(dict(status=report["status"],references=len(self.refs),
            random=len(pools["random"]),reverse=len(pools["reverse"]),test=len(eval_q),
            random_difficulty=meta["random"]["difficulty_quantiles"],
            reverse_difficulty=meta["reverse"]["difficulty_quantiles"]),default=serial),flush=True)
        if report["status"]!="READY":raise RuntimeError("Shared pool below pilot minimum; see pool_report.json")
        self.install(pools)

    def install(self,p):
        self.refs=self.e.t(p["refs"]);self.source_refs=p["ref_source_id"]
        self.random=self.e.t(p["random"]);self.reverse=self.e.t(p["reverse"])
        self.rev_diff=np.asarray(p["reverse_difficulty"])
        self.eval_q=p["eval"];self.eval_ids=p["eval_source_id"]
        if min(len(self.random),len(self.reverse),len(self.eval_q),len(self.refs))==0:
            raise RuntimeError("Incomplete frozen pool")

    @torch.no_grad()
    def reset_states(self,mask,q,kind):
        e=self.e
        if not bool(mask.any()):return
        e.reset(mask,q)
        self.origin.copy_(torch.where(mask[:,None],e.object_pos(),self.origin))
        self.origin_rot.copy_(torch.where(mask[:,None],e.Q[:,self.free+3:self.free+7],self.origin_rot))
        self.age.masked_fill_(mask,0);self.hold.masked_fill_(mask,0)
        self.touch.masked_fill_(mask,False);self.last.masked_fill_(mask[:,None],0.)
        self.start_kind.copy_(torch.where(mask,kind,self.start_kind))
        self.start_level.masked_fill_(mask,self.level)
        e.jaw_target.masked_fill_(mask[:,None],0.)

    def begin_mode(self,mode):
        self.mode=mode;self.level=0;self.level_rates.clear();self.cohort_passes=0
        self.rng=np.random.default_rng(self.a.seed+109)
        self.restart(self.all)

    @torch.no_grad()
    def restart(self,mask):
        k=int(mask.sum())
        if not k:return
        # A random component provides non-local coverage throughout.
        # Reverse stages expand by sorted empirical nearest-set distance.
        frac=(.25,.50,1.)[self.level]
        count=max(1,int(np.ceil(frac*len(self.reverse))))
        use=self.rng.random(k)<self.a.reverse_fraction if self.mode=="reverse" else np.zeros(k,dtype=bool)
        r=self.e.t(self.rng.integers(len(self.random),size=k),torch.long)
        v=self.e.t(self.rng.integers(count,size=k),torch.long)
        flag=self.e.t(use,torch.bool)
        xs=torch.where(flag[:,None],self.reverse[v],self.random[r])
        q=self.e.Q.clone();q[mask]=xs
        kind=self.start_kind.clone();kind[mask]=flag.long()
        self.reset_states(mask,q,kind)

    def update_curriculum(self,done,succ,rev):
        if self.mode!="reverse" or self.a.curriculum_gate!="legacy":return
        # Training proxy-success controller, not a physical grasp measurement.
        vals=succ[done&rev&(self.start_level==self.level)].detach().cpu().numpy()
        self.level_rates.extend(vals.tolist())
        if self.level<2 and len(self.level_rates)>=self.a.curriculum_window and np.mean(self.level_rates)>=self.a.advance_rate:
            self.level+=1;self.level_rates.clear()
            print("RAL_RECOVERY_LEVEL",self.level,flush=True)

    def obs(self):
        e=self.e;q=e.Q[:,e.qa];p,R,_=e.chain.fk(q)
        obj=e.object_pos();rot=quatmat(e.Q[:,self.free+3:self.free+7])
        mid=e.GX[:,e.fingers].mean(1)
        size=(e.corners.amax(0)-e.corners.amin(0))/.1
        d,_,_,_=self.measure(e.Q)
        # No assigned goal, no negative labels, no mode indicator.
        x=torch.cat((q/np.pi,e.V[:,e.va]/3.,p/.5,R.flatten(1),
              (obj-mid)/.15,obj/.5,rot.flatten(1),
              e.V[:,e.ov:e.ov+6],size.expand(self.n,3),
              d[:,None].clamp(0,10)/5.,self.last,
              self.touch[:,None].float(),self.hold[:,None].float()/max(1.,.5/self.dt),
              self.age[:,None].float()/self.a.horizon),1)
        return torch.nan_to_num(x,nan=0.,posinf=10.,neginf=-10.).clamp(-10,10)

    def reach(self):
        return (self.e.geometry().mean(1)-self.e.GX[:,self.e.fingers].mean(1)).norm(dim=1)

    @torch.no_grad()
    def step(self,u,live):
        e=self.e;a=self.a
        d0,_,_,_=self.measure(e.Q);reach0=self.reach();touch0=self.touch.clone()
        q=e.Q[:,e.qa].clone();_,_,J=e.chain.fk(q)
        delta=torch.cat((u[:,:3]*a.pos_step,u[:,3:]*a.rot_step),1)
        W=e.t([1,1,1,.25,.25,.25]);JW=J*W[None,:,None]
        mat=JW@JW.transpose(-1,-2)+.025**2*e.chain.I6
        sol=torch.linalg.solve_ex(mat,(delta*W)[...,None],check_errors=False).result
        dq=torch.nan_to_num((JW.transpose(-1,-2)@sol).squeeze(-1)).clamp(-.15,.15)
        ref=(q+dq).maximum(e.chain.lo).minimum(e.chain.hi)
        e.jaw_target.zero_()
        nf,col,touch,_=e.physics(ref,e.substeps//e.chunk,live)
        self.touch|=touch&live;self.age+=live.long()
        self.last.copy_(torch.where(live[:,None],u,self.last))
        d1,inside,_,_=self.measure(e.Q)
        v=e.V[:,e.ov:e.ov+6]
        invalid=live&(nf|col|~e.inside()|~e.finite())
        moved=(e.object_pos()-self.origin).norm(dim=1)>=.004
        oq=e.Q[:,self.free+3:self.free+7];oq=oq/oq.norm(dim=1,keepdim=True).clamp_min(1e-8)
        q0=self.origin_rot/self.origin_rot.norm(dim=1,keepdim=True).clamp_min(1e-8)
        moved|=2*torch.acos((oq*q0).sum(1).abs().clamp(0,1))>=np.radians(3.)
        ready=live&~invalid&inside&self.touch&moved&(v[:,:3].norm(dim=1)<.015)&(v[:,3:].norm(dim=1)<.10)
        self.hold.copy_(torch.where(ready,self.hold+1,torch.zeros_like(self.hold)))
        success=ready&(self.hold>=int(np.ceil(.5/self.dt)))
        timeout=live&~invalid&~success&(self.age>=a.horizon)
        done=invalid|success|timeout
        # Same potential, cost, contact bonus and action controller for BOTH.
        # The terminal 5-point bonus is proxy recovery, NOT a grasp result.
        reward=(d0-d1).clamp(-2,2)+.4*((reach0-self.reach())/.10).clamp(-1,1)
        reward+=.15*(self.touch&~touch0).float()-.01-.005*u.square().sum(1)
        reward=torch.where(invalid,-4.,reward+5.*success.float())
        return torch.where(live,torch.nan_to_num(reward,nan=-4.),0.),done,success,invalid,timeout

@torch.no_grad()
def evaluate(task,net,out):
    out.mkdir(parents=True,exist_ok=True)
    e=task.e;rows=[];starts=[];ends=[];trace_batches=[]
    for k in range(0,len(task.eval_q),task.n):
        batch=task.eval_q[k:k+task.n];n=len(batch)
        pad=np.concatenate([batch,np.repeat(batch[:1],task.n-n,axis=0)])
        task.reset_states(task.all,e.t(pad),torch.zeros_like(task.age))
        active=torch.arange(task.n,device=e.device)<n
        total=torch.zeros(task.n,device=e.device)
        first=task.measure(e.Q)[0].detach().cpu().numpy()
        trace=[pad[:n].copy()];rr=[None]*n;terminal=pad[:n].copy()
        for _ in range(task.a.horizon):
            _,u,_,_=net.sample(task.obs(),deterministic=True)
            rew,done,succ,bad,timeout=task.step(u,active);total+=rew
            d,inside,pe,re=task.measure(e.Q)
            for j in (done&active).nonzero().flatten().tolist():
                terminal[j]=e.Q[j].detach().cpu().numpy().copy()
                rr[j]=dict(eval_source_id=int(task.eval_ids[k+j]),
                           proxy_recovered=bool(succ[j]),inside_reference_neighborhood=bool(inside[j]),
                           invalid=bool(bad[j]),timeout=bool(timeout[j]),touched=bool(task.touch[j]),
                           steps=int(task.age[j]),reward=float(total[j]),
                           initial_distance=float(first[j]),final_distance=float(d[j]),
                           nearest_position_error_m=float(pe[j]),
                           nearest_rotation_error_deg=float(np.degrees(float(re[j]))))
            active&=~done
            frame=e.Q[:n].detach().cpu().numpy().copy()
            for j,x in enumerate(rr):
                if x is not None:frame[j]=terminal[j]
            trace.append(frame)
            if not bool(active.any()):break
        if any(x is None for x in rr):raise RuntimeError("incomplete evaluation")
        rows.extend(rr);starts.extend(batch);ends.extend(terminal)
        # Pad to same length for video utility; freeze terminal frames.
        while len(trace)<task.a.horizon+1:trace.append(trace[-1].copy())
        trace_batches.append(np.stack(trace))
    for row,q0,q1 in zip(rows,starts,ends):
        free=task.free
        dp=float(np.linalg.norm(q1[free:free+3]-q0[free:free+3]))
        qa=q0[free+3:free+7].astype(float);qb=q1[free+3:free+7].astype(float)
        qa/=max(np.linalg.norm(qa),1e-12);qb/=max(np.linalg.norm(qb),1e-12)
        dr=float(np.degrees(2*np.arccos(np.clip(abs(qa@qb),0,1))))
        row.update(position_change_m=dp,rotation_change_deg=dr,
                   effective_motion=bool(row["touched"] and (dp>=.004 or dr>=3.)))
    save_npz(out/"eval_poses.npz",start_qpos=np.asarray(starts),end_qpos=np.asarray(ends),
             eval_source_id=task.eval_ids)
    save_npz(out/"eval_trace.npz",qpos=np.concatenate(trace_batches,axis=1),dt=np.array(task.dt),
             scene=task.data["scene"],eval_source_id=task.eval_ids)
    rep=dict(episodes=len(rows),proxy_recovered=sum(r["proxy_recovered"] for r in rows),
             touched=sum(r["touched"] for r in rows),invalid=sum(r["invalid"] for r in rows),
             effective_motion=sum(r["effective_motion"] for r in rows),
             mean_initial_distance=float(np.mean([r["initial_distance"] for r in rows])),
             mean_final_distance=float(np.mean([r["final_distance"] for r in rows])),
             results=rows)
    dump(out/"eval_summary.json",rep)
    print("RAL_RECOVERY_EVAL",json.dumps({k:v for k,v in rep.items() if k!="results"}),flush=True)
    return rep

def cohort_gate(task,net,out,update):
    """Full deterministic episode per eligible training reverse reset.

    Independent evaluation states do not enter the curriculum decision.
    Full cohort denominator includes all timeouts/invalid terminations.
    This intentionally measures proxy recovery, not graspability.
    """
    old_q,old_ids=task.eval_q,task.eval_ids
    level=task.level
    count=max(1,int(np.ceil((.25,.50,1.)[level]*len(task.reverse))))
    try:
        task.eval_q=task.reverse[:count].detach().cpu().numpy().copy()
        task.eval_ids=np.arange(count,dtype=np.int64)
        rep=evaluate(task,net,out)
    finally:
        task.eval_q,task.eval_ids=old_q,old_ids
    rate=rep["proxy_recovered"]/rep["episodes"]
    eligible=rate>=task.a.advance_rate
    task.cohort_passes=task.cohort_passes+1 if eligible else 0
    passes=task.cohort_passes
    advanced=level<2 and passes>=2
    if advanced:
        task.level+=1;task.cohort_passes=0
        print("RAL_RECOVERY_LEVEL",task.level,flush=True)
    item=dict(update=update,level_before=level,level_after=task.level,
              cohort_count=count,successes=rep["proxy_recovered"],
              rate=rate,threshold=task.a.advance_rate,
              consecutive_passes=passes,required_passes=2,advanced=advanced,
              touched=rep["touched"],effective_motion=rep["effective_motion"],
              invalid=rep["invalid"],source="eligible_training_reverse_pool")
    dump(out/"curriculum_gate.json",item)
    print("RAL_COHORT_GATE",json.dumps(item),flush=True)
    return item

def train(task,mode,out):
    a=task.a;e=task.e
    out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(a.seed);np.random.seed(a.seed)
    task.begin_mode(mode)
    net=ActorCritic(task.obs().shape[1]).to(e.device)
    opt=torch.optim.Adam(net.parameters(),lr=a.lr,eps=1e-5)
    recent=deque(maxlen=100);history=[]
    running=torch.zeros(task.n,device=e.device)
    started=time.monotonic();recent_time=deque(maxlen=10);eval_times=[];evaluations=[]
    total_eval_seconds=0.
    total_steps=task.n*a.steps*a.updates
    print(f"RAL_TRAIN_START {mode} envs={task.n} updates={a.updates} steps/update={a.steps} transitions={total_steps:,} ETA=warming_up",flush=True)
    for update in range(a.updates):
        tick=time.monotonic()
        X=[];Z=[];L=[];V=[];R=[];D=[]
        n_done=n_success=n_invalid=n_touch=n_reverse=n_reverse_success=0
        for rollout_step in range(a.steps):
            with torch.no_grad():
                x=task.obs();z0,u,lp,val=net.sample(x)
                rew,done,succ,bad,_=task.step(u,task.all)
                rev=task.start_kind==1
                n_done+=int(done.sum());n_success+=int(succ.sum())
                n_invalid+=int(bad.sum());n_touch+=int((done&task.touch).sum())
                n_reverse+=int((done&rev).sum());n_reverse_success+=int((succ&rev).sum())
                running+=rew;recent.extend(running[done].tolist());running.masked_fill_(done,0.)
                X.append(x);Z.append(z0);L.append(lp);V.append(val);R.append(rew);D.append(done)
                task.update_curriculum(done,succ,rev)
                task.restart(done)
            if update==0 and ((rollout_step+1)%8==0 or rollout_step+1==a.steps):
                print(f"RAL_WARMUP {mode} rollout={rollout_step+1}/{a.steps} elapsed={duration(time.monotonic()-started)} ETA=after_first_update",flush=True)
        with torch.no_grad():
            last=net.value(task.obs());adv=torch.zeros_like(last);A=[]
            for t in reversed(range(a.steps)):
                cont=(~D[t]).float();nextv=last if t==a.steps-1 else V[t+1]
                delta=R[t]+.99*nextv*cont-V[t]
                adv=delta+.99*.95*cont*adv;A.append(adv)
            A=torch.stack(A[::-1]);ret=A+torch.stack(V)
            adv=A.flatten();adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
            x=torch.cat(X);z0=torch.cat(Z);oldlp=torch.cat(L);returns=ret.flatten()
        losses=[]
        for _ in range(a.epochs):
            for ids in torch.randperm(len(x),device=e.device).split(a.minibatch):
                dist=net.distribution(x[ids]);new=net.logp(dist,z0[ids])
                ratio=(new-oldlp[ids]).clamp(-20,20).exp()
                actor=-torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids]).mean()
                critic=.5*(net.value(x[ids])-returns[ids]).square().mean()
                loss=actor+.5*critic-.002*dist.entropy().sum(-1).mean()
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),.5);opt.step()
                losses.append(float(loss.detach()))
        row=dict(mode=mode,update=update,transitions=(update+1)*task.n*a.steps,episodes=n_done,
            proxy_recovered=n_success,invalid=n_invalid,episodes_touched=n_touch,
            reverse_episodes=n_reverse,reverse_proxy_recovered=n_reverse_success,
            curriculum_level=task.level if mode=="reverse" else None,
            mean_episode_reward=float(np.mean(recent)) if recent else None,mean_loss=float(np.mean(losses)))
        if (update+1)%20==0 or update+1==a.updates:
            torch.save(dict(model=net.state_dict(),obs_dim=x.shape[1],update=update),out/"policy.pt")
        # Periodic deterministic evaluation reuses the GPU worlds to avoid a
        # second MJWarp allocation. Both arms restart at identical evaluation
        # boundaries; unfinished training episodes are explicitly counted.
        if a.eval_every and (update+1)%a.eval_every==0 and update+1<a.updates:
            tick_eval=time.monotonic()
            ep=out/"checkpoints"/f"update_{update+1:05d}"
            ep.mkdir(parents=True,exist_ok=False)
            torch.save(dict(model=net.state_dict(),obs_dim=x.shape[1],update=update),ep/"policy.pt")
            pending=int((task.age>0).sum())
            report=evaluate(task,net,ep)
            gate=None
            if mode=="reverse" and a.curriculum_gate=="cohort":
                gate=cohort_gate(task,net,ep/"training_cohort",update+1)
                row["curriculum_level"]=task.level
                row["curriculum_gate"]=gate
            task.restart(task.all);running.zero_()
            eval_seconds=time.monotonic()-tick_eval
            eval_times.append(eval_seconds);total_eval_seconds+=eval_seconds
            item=dict(update=update+1,transitions=row["transitions"],evaluation_seconds=eval_seconds,
                      interrupted_training_episodes=pending,**{k:v for k,v in report.items() if k!="results"})
            if gate is not None:item["curriculum_gate"]=gate
            evaluations.append(item);dump(out/"checkpoint_evaluations.json",evaluations)
            print("RAL_CHECKPOINT_EVAL",json.dumps(item),flush=True)
            row["checkpoint_eval"]=item
        else:eval_seconds=0.
        seconds=time.monotonic()-tick-eval_seconds;recent_time.append(seconds)
        elapsed=time.monotonic()-started;mean_s=float(np.mean(recent_time));remain=mean_s*(a.updates-update-1)
        # In the first mode, the second run is estimated at the current measured rate.
        pending_eval=sum(1 for j in range(update+2,a.updates) if a.eval_every and j%a.eval_every==0)
        eval_estimate=float(np.mean(eval_times)) if eval_times else 0.
        remain+=pending_eval*eval_estimate
        other_eval=(a.updates-1)//a.eval_every if a.eval_every else 0
        overall_remain=remain+(mean_s*a.updates+other_eval*eval_estimate if mode=="random" else 0.)
        overall_done=(update+1)+(a.updates if mode=="reverse" else 0)
        row.update(elapsed_s=elapsed,update_s=seconds,steps_per_second=row["transitions"]/max(elapsed,1e-6),
            rolling_steps_per_second=task.n*a.steps/max(mean_s,1e-6),eta_mode_s=remain,
            eta_both_training_s=overall_remain,overall_training_progress=overall_done/(2*a.updates),
            cuda_peak_allocated_gib=torch.cuda.max_memory_allocated(e.device)/2**30)
        history.append(row);dump(out/"training_history.json",history)
        print("RAL_RECOVERY_PPO",json.dumps(row),flush=True)
        pct=100*row["overall_training_progress"];filled=int(pct/5)
        bar="#"*filled+"-"*(20-filled)
        print(f"RAL_PROGRESS [{bar}] {pct:5.1f}% | {mode} {update+1}/{a.updates} | "
              f"{row['transitions']:,}/{total_steps:,} steps | {row['rolling_steps_per_second']:.0f} steps/s | "
              f"elapsed {duration(elapsed)} | ETA mode {duration(remain)} | ETA both training {duration(overall_remain)} | "
              f"VRAM peak(torch) {row['cuda_peak_allocated_gib']:.2f} GiB | level={row['curriculum_level']} | recovered={n_success}/{n_done} | "
              f"touch={n_touch}/{n_done}",flush=True)
    print(f"RAL_TRAIN_DONE {mode} elapsed={duration(time.monotonic()-started)}; starting held-out rollout evaluation (not in training ETA)",flush=True)
    rep=evaluate(task,net,out)
    return dict(mode=mode,transitions=task.n*a.steps*a.updates,
            episodes=sum(r["episodes"] for r in history),proxy_recovered=sum(r["proxy_recovered"] for r in history),
            touched=sum(r["episodes_touched"] for r in history),invalid=sum(r["invalid"] for r in history),
            final_curriculum_level=task.level if mode=="reverse" else None,
            eval={k:v for k,v in rep.items() if k!="results"})

def physical_verify(dataset,root,cfg):
    """Grasp each independent initial state and each valid policy terminal pose.

    Same checkpoint, camera and physical evaluator as collection. A CPU home
    reset is explicit; this is a standardized terminal-state transfer, not
    continuous real robot execution. Never turn unknown into negative.
    """
    import mujoco as mj
    from ral_graspnet_physical import GraspNetProvider, GraspNetAudit
    from ral_reverse_bank import pose_gap
    z=load_data(dataset);a=SimpleNamespace(**cfg)
    a.strict_settle_only=True;a.push_distance=.09
    provider=GraspNetProvider(a)
    expected=cfg.get("graspnet",{})
    if provider.identity["checkpoint_sha256"]!=expected.get("checkpoint_sha256"):
        raise RuntimeError("GraspNet checkpoint changed")
    cpu=GraspNetAudit(Path(str(z["scene"].item())),a,provider)
    if cpu.signature!=str(z["signature"].item()):raise RuntimeError("Verification physics differs")
    with np.load(root/"frozen_pool.npz",allow_pickle=False) as f:pool={k:f[k].copy() for k in f.files}
    ids=pool["eval_source_id"];folder=root/"physical";folder.mkdir(exist_ok=False)
    def compact(r):
        label=int(r["label"])
        return dict(status=r["status"],grasp_success=True if label==1 else False if label==0 else None,
                    candidates=r["available_candidates"],attempts=r["executed"])
    def direct(i):
        try:return compact(cpu.evaluate_grasp(z["integration_state"][i],folder/"direct"/f"state_{i:04d}"))
        except Exception as exc:return dict(status="AUDIT_ERROR",grasp_success=None,error=str(exc))
    def final(q,ff):
        ff.mkdir(parents=True,exist_ok=True)
        cpu.branch_state=None;cpu.active_diag=None;cpu.stage=None;cpu.reset()
        cpu.d.qpos[cpu.free:cpu.free+7]=q[cpu.free:cpu.free+7];cpu.d.qvel[:]=0.
        mj.mj_forward(cpu.m,cpu.d)
        status,state=cpu.settle_until(ff,"transfer")
        if state is None:return dict(status="TRANSFER_"+status,grasp_success=None)
        cpu.restore(state);dp,dr=pose_gap(cpu.d.qpos,q,cpu.free)
        if dp>.003 or dr>3.:return dict(status="TRANSFER_DRIFT",grasp_success=None,
                                        transfer_position_m=dp,transfer_rotation_deg=dr)
        r=compact(cpu.evaluate_grasp(state,ff/"grasp"))
        r.update(transfer_position_m=dp,transfer_rotation_deg=dr);return r
    direct_rows={}
    for i in ids:
        direct_rows[int(i)]=direct(int(i))
        dump(folder/"direct.json",direct_rows)
        print("RAL_RECOVERY_DIRECT",int(i),direct_rows[int(i)],flush=True)
    all_runs=[]
    for mode in ("random","reverse"):
        ev=read(root/mode/"eval_summary.json")["results"]
        with np.load(root/mode/"eval_poses.npz",allow_pickle=False) as f:
            end=f["end_qpos"].copy()
            if not np.array_equal(f["eval_source_id"],ids):raise RuntimeError("evaluation manifest differs")
            if not np.allclose(f["start_qpos"],pool["eval"],rtol=0,atol=1e-7):raise RuntimeError("evaluation starts differ")
        if len(ev)!=len(ids):raise RuntimeError("evaluation incomplete")
        rows=[]
        for j,i in enumerate(ids):
            i=int(i);rec=ev[j]
            if rec["eval_source_id"]!=i:raise RuntimeError("evaluation row mismatch")
            d=direct_rows[i]
            # Direct-first deployment never needs to manipulate a known good
            # state. Still measure forced policy terminal states independently
            # for diagnostics, including timeouts that miss the pose proxy.
            try:
                f=dict(status="INVALID_POLICY",grasp_success=False) if rec["invalid"] else final(end[j],folder/mode/f"state_{i:04d}")
            except Exception as exc:
                f=dict(status="AUDIT_ERROR",grasp_success=None,error=str(exc))
            dpass=d["grasp_success"];fpass=f["grasp_success"]
            success=True if dpass is True or fpass is True else False if dpass is False and fpass is False else None
            rows.append(dict(**rec,direct=d,terminal=f,direct_first_success=success))
            dump(folder/(mode+"_results.json"),rows)
            print("RAL_RECOVERY_PHYSICAL",mode,i,dict(direct=dpass,terminal=fpass,proxy=rec["proxy_recovered"]),flush=True)
        fails=[r for r in rows if r["direct"]["grasp_success"] is False]
        summary=dict(mode=mode,episodes=len(rows),
            direct_successes=sum(r["direct"]["grasp_success"] is True for r in rows),
            direct_unknown=sum(r["direct"]["grasp_success"] is None for r in rows),
            direct_failed_episodes=len(fails),
            terminal_successes=sum(r["terminal"]["grasp_success"] is True for r in rows),
            terminal_unknown=sum(r["terminal"]["grasp_success"] is None for r in rows),
            rescued=sum(r["terminal"]["grasp_success"] is True for r in fails),
            rescue_unknown=sum(r["terminal"]["grasp_success"] is None for r in fails),
            direct_first_successes=sum(r["direct_first_success"] is True for r in rows),
            direct_first_unknown=sum(r["direct_first_success"] is None for r in rows),
            proxy_recovered=sum(r["proxy_recovered"] for r in rows),results=rows)
        summary["rescue_rate"]=summary["rescued"]/len(fails) if fails else None
        all_runs.append(summary);dump(folder/"summary.json",dict(protocol="top10_physical_after_terminal_pose_transfer",runs=all_runs))
    cpu.close_renderer()
    print("RAL_RECOVERY_PHYSICAL_SUMMARY",json.dumps([{k:v for k,v in r.items() if k!="results"} for r in all_runs]),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stage",choices=("prepare","train","verify","all"),default="all")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--envs",type=int,default=32)
    p.add_argument("--updates",type=int,default=100)
    p.add_argument("--eval-every",type=int,default=0,help="Periodic deterministic development evaluation; 0 disables")
    p.add_argument("--steps",type=int,default=32)
    p.add_argument("--horizon",type=int,default=100)
    p.add_argument("--epochs",type=int,default=4)
    p.add_argument("--minibatch",type=int,default=256)
    p.add_argument("--seed",type=int,default=31)
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--extra-drops",type=int,default=96)
    p.add_argument("--settle-seconds",type=float,default=6.)
    p.add_argument("--min-refs",type=int,default=3)
    p.add_argument("--min-pool",type=int,default=4)
    p.add_argument("--min-eval",type=int,default=3)
    p.add_argument("--pos-tol",type=float,default=.025)
    p.add_argument("--rot-tol",type=float,default=20.)
    p.add_argument("--near-height",type=float,default=.055)
    p.add_argument("--reverse-fraction",type=float,default=.7)
    p.add_argument("--curriculum-window",type=int,default=80)
    p.add_argument("--curriculum-gate",choices=("legacy","cohort"),default="legacy")
    p.add_argument("--advance-rate",type=float,default=.60)
    p.add_argument("--pos-step",type=float,default=.03)
    p.add_argument("--rot-step",type=float,default=.08)
    p.add_argument("--servo-profile",choices=["retuned"],default="retuned")
    p.add_argument("--collision-mode",choices=["interaction","official","strict"],default="interaction")
    p.add_argument("--deep-contact-m",type=float,default=.008)
    p.add_argument("--no-graph",action="store_true")
    a=p.parse_args()
    if min(a.envs,a.updates,a.steps,a.horizon,a.epochs,a.minibatch,a.min_refs,a.min_pool,a.min_eval,a.curriculum_window)<1:
        p.error("positive counts required")
    if a.eval_every<0 or a.extra_drops<0 or min(a.pos_tol,a.rot_tol,a.near_height,a.settle_seconds)<=0 or not 0<a.reverse_fraction<1 or not 0<a.advance_rate<=1:
        p.error("invalid sampling settings")
    if a.curriculum_gate=="cohort" and a.eval_every<1:p.error("cohort gate requires --eval-every >= 1")
    cfg=read(a.dataset.parent.parent/"config.json")
    manifest=dict(protocol=PROTOCOL,dataset=str(a.dataset.resolve()),
        dataset_sha256=hashlib.sha256(a.dataset.read_bytes()).hexdigest(),
        collection_config=cfg,settings={k:v for k,v in vars(a).items() if k not in ("dataset","out","stage")})
    a.out.mkdir(parents=True,exist_ok=True)
    config=a.out/"config.json"
    if a.stage in ("train","verify"):
        if not config.exists() or not (a.out/"frozen_pool.npz").exists():raise RuntimeError("Run prepare first")
        old=read(config)
        # Prepared pools depend on physical/sampling settings, but not on the
        # number of training worlds or optimizer update budget. Keep original
        # prepare manifest immutable. Record actual train settings separately.
        runtime_keys={"envs","updates","steps","minibatch","eval_every","curriculum_gate"}
        def pool_identity(m):
            return {**m,"settings":{k:v for k,v in m["settings"].items() if k not in runtime_keys}}
        if pool_identity(old)!=pool_identity(manifest):raise RuntimeError("Frozen pool settings or dataset changed; prepare a new pool")
        train_manifest={**manifest,"frozen_pool_sha256":hashlib.sha256((a.out/"frozen_pool.npz").read_bytes()).hexdigest(),
                        "prepare_settings":old["settings"]}
        train_config=a.out/"train_config.json"
        if a.stage=="verify":
            if not train_config.exists() or read(train_config)!=train_manifest:
                raise RuntimeError("Verification requires the same actual training arguments and frozen pool")
        else:
            if any((a.out/m).exists() for m in ("random","reverse")):raise RuntimeError("Existing run; preserve previous evidence")
            if train_config.exists() and read(train_config)!=train_manifest:raise RuntimeError("Existing training manifest differs; preserve evidence or use a new run")
            dump(train_config,train_manifest)
            print("RAL_TRAIN_CONFIG",json.dumps(dict(prepare_envs=old["settings"]["envs"],train_envs=a.envs,
                   updates=a.updates,steps=a.steps,transitions_per_mode=a.envs*a.updates*a.steps,
                   frozen_pool_sha256=train_manifest["frozen_pool_sha256"])),flush=True)
    else:
        if config.exists():raise RuntimeError("Use fresh output directory (or --stage train/verify)")
        dump(config,manifest)
    if a.stage=="verify":
        physical_verify(a.dataset,a.out,cfg);return 0
    z=load_data(a.dataset)
    torch.manual_seed(a.seed);np.random.seed(a.seed)
    task=RecoveryTask(a,z,cfg)
    if a.stage in ("prepare","all"):task.prepare(a.out)
    else:
        with np.load(a.out/"frozen_pool.npz",allow_pickle=False) as f:pool={k:f[k].copy() for k in f.files}
        if str(pool["signature"].item())!=str(z["signature"].item()) or str(pool["scene"].item())!=str(z["scene"].item()):
            raise RuntimeError("frozen pool identity mismatch")
        if read(a.out/"pool_report.json")["status"]!="READY":raise RuntimeError("pool not ready")
        task.install(pool)
    if a.stage=="prepare":return 0
    if a.stage=="all":
        dump(a.out/"train_config.json",{**manifest,"frozen_pool_sha256":hashlib.sha256((a.out/"frozen_pool.npz").read_bytes()).hexdigest(),"prepare_settings":manifest["settings"]})
    if any((a.out/m).exists() for m in ("random","reverse")):raise RuntimeError("Existing run; preserve previous evidence")
    rows=[]
    for mode in ("random","reverse"):
        rows.append(train(task,mode,a.out/mode))
        dump(a.out/"summary.json",dict(protocol=PROTOCOL,runs=rows,physical_verified=False))
    print("RAL_RECOVERY_TRAIN_SUMMARY",json.dumps(rows),flush=True)
    # Prefer --stage verify as a separate process on single GPU; all is useful
    # for a tiny smoke run. Release the training environment first.
    if a.stage=="all":
        del task
        import gc;gc.collect();torch.cuda.empty_cache()
        physical_verify(a.dataset,a.out,cfg)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
