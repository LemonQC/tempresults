#!/usr/bin/env python3
"""Overnight positive-experience exploration, SR5 / 2048 MJWarp worlds.
No fixed target pose. Actual training-only grasp checks create new positive
references and terminal rewards; tight verified-pose matches are a separate
proxy, not physical grasps. CPU home-reset pose transfer is not continuous
execution. No negative classifier, no test leakage. Stop at update boundary.
"""
import argparse
from collections import deque
from datetime import datetime
import hashlib
import json
import math
import multiprocessing as mp
import faulthandler
from pathlib import Path
from types import SimpleNamespace
import time
import numpy as np
import torch
from torch import nn
import mujoco as mj
from ral_positive_ppo import RecoveryTask,ActorCritic,load_data,pose_dist,evaluate,save_npz,duration
from ral_reverse_bank import pose_gap
from ral_direct_first_audit import RecordedAudit,compact
from ral_graspnet_physical import GraspNetProvider

def read(p):return json.loads(Path(p).read_text())
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    def default(v):
        if isinstance(v,np.ndarray):return v.tolist()
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v).__name__)
    t=p.with_suffix(p.suffix+".tmp")
    t.write_text(json.dumps(x,default=default,indent=2,allow_nan=False)+"\n")
    t.replace(p)
def checkpoint(p,net,opt,update,task):
    tmp=p.with_suffix(".tmp.pt")
    torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),obs_dim=net.actor[0].in_features,
                    update=update,level=task.level),tmp);tmp.replace(p)

class DiscoveryTask(RecoveryTask):
    def __init__(self,a,z,cfg):
        super().__init__(a,z,cfg)
        self.stable_hold=torch.zeros_like(self.age)
        self.proxy_paid=torch.zeros_like(self.all)
        self.checked=torch.zeros_like(self.all)
        self.event_ready=torch.zeros_like(self.all)
        self.proxy_event=torch.zeros_like(self.all)
        self.known_event=torch.zeros_like(self.all)
        self.evaluating=False
    @torch.no_grad()
    def reset_states(self,mask,q,kind):
        super().reset_states(mask,q,kind)
        self.stable_hold.masked_fill_(mask,0)
        self.proxy_paid.masked_fill_(mask,False)
        self.checked.masked_fill_(mask,False)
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
        still=live&~invalid&self.touch&moved&(v[:,:3].norm(dim=1)<.015)&(v[:,3:].norm(dim=1)<.10)
        self.stable_hold.copy_(torch.where(still,self.stable_hold+1,torch.zeros_like(self.stable_hold)))
        stable=still&(self.stable_hold>=int(np.ceil(.3/self.dt)))
        self.event_ready.copy_(stable&~self.checked)
        self.hold.copy_(torch.where(stable&inside,self.hold+1,torch.zeros_like(self.hold)))
        proxy=stable&inside&(self.hold>=int(np.ceil(.3/self.dt)))
        first_proxy=proxy&~self.proxy_paid
        self.proxy_paid|=first_proxy
        self.proxy_event.copy_(first_proxy)
        # Tight neighborhood of a verified reference: reuse knowledge as an
        # explicitly approximate terminal reward. Never call this actual grasp.
        p,r=pose_dist(e.Q,self.refs,self.free)
        known=stable&((p<=a.known_pos)&(r<=np.radians(a.known_rot))).any(1)
        self.known_event.copy_(known)
        # Evaluation uses the same known-reference stopping criterion but no
        # training verifier, reward injection, or mutation of the knowledge bank.
        success=known
        timeout=live&~invalid&~success&(self.age>=a.horizon)
        done=invalid|success|timeout
        # Geometry only guides exploration. Actual interaction cost is charged
        # per time step and commanded motion. Critic estimates expected return.
        reward=a.shape_weight*(d0-d1).clamp(-2,2)
        reward+=.4*((reach0-self.reach())/.10).clamp(-1,1)
        reward+=.15*(self.touch&~touch0).float()+a.proxy_bonus*first_proxy.float()
        reward-=a.step_cost+a.motion_cost*u.square().sum(1)
        reward=torch.where(invalid,-4.,reward+a.known_bonus*known.float())
        return torch.where(live,torch.nan_to_num(reward,nan=-4.),0.),done,success,invalid,timeout

class LocalVerifier:
    def __init__(self,a,z,cfg,out):
        self.a=a;self.out=out;self.scene=str(z["scene"].item())
        args=SimpleNamespace(**cfg);args.strict_settle_only=True;args.push_distance=.09
        self.provider=GraspNetProvider(args)
        if self.provider.identity["checkpoint_sha256"]!=cfg["graspnet"]["checkpoint_sha256"]:
            raise RuntimeError("GraspNet checkpoint mismatch")
        self.cpu=RecordedAudit(Path(self.scene),args,self.provider);self.cpu.scene_path=self.scene
        if self.cpu.signature!=str(z["signature"].item()):raise RuntimeError("CPU/GPU signature mismatch")
        self.rows=[];self.checked=[];self.new_refs=[]
    def close(self):self.cpu.close_renderer()
    def verify(self,q,update,world,source,index):
        cpu=self.cpu;folder=self.out/"verified"/f"check_{index:05d}"
        folder.mkdir(parents=True,exist_ok=False)
        rec=dict(update=int(update),world=int(world),source=source,status="UNKNOWN",grasp_success=None)
        q=np.asarray(q,dtype=np.float64).copy()
        np.save(folder/"candidate_qpos.npy",q)
        try:
            cpu.branch_state=None;cpu.active_diag=None;cpu.stage=None;cpu.reset()
            cpu.d.qpos[cpu.free:cpu.free+7]=q[cpu.free:cpu.free+7];cpu.d.qvel[:]=0.
            mj.mj_forward(cpu.m,cpu.d)
            status,state=cpu.settle_until(folder,"transfer")
            if state is None:rec["status"]="TRANSFER_"+status
            else:
                cpu.restore(state);dp,dr=pose_gap(cpu.d.qpos,q,cpu.free)
                rec.update(transfer_position_m=dp,transfer_rotation_deg=dr)
                if dp>.003 or dr>3.:rec["status"]="TRANSFER_DRIFT"
                else:
                    verified_q=cpu.d.qpos.copy()
                    result=cpu.evaluate_grasp(state,folder/"grasp")
                    rec.update(compact(result,folder/"grasp",self.out))
                    if rec["grasp_success"] is True:
                        np.save(folder/"verified_qpos.npy",verified_q)
                        self.new_refs.append(verified_q)
        except Exception as exc:
            rec.update(status="AUDIT_ERROR",error=str(exc),grasp_success=None)
            if "out of memory" in str(exc).lower():raise
        return rec

def verification_worker(conn,a,z,cfg,out):
    # Spawn, never fork an initialized CUDA/Warp process.
    faulthandler.enable(all_threads=True)
    v=None
    try:
        v=LocalVerifier(a,z,cfg,out)
        conn.send(("READY",None))
        while True:
            msg=conn.recv()
            if msg is None:break
            q,update,world,source,index=msg
            result=v.verify(q,update,world,source,index)
            conn.send(("RESULT",result))
    except EOFError:
        pass
    except Exception as exc:
        try:conn.send(("ERROR",repr(exc)))
        except (OSError,EOFError):pass
        raise
    finally:
        if v is not None:v.close()
        conn.close()

class Verifier:
    """Parent owns statistics and PPO; native grasp crashes stay in worker."""
    def __init__(self,a,z,cfg,out):
        self.a=a;self.z=z;self.cfg=cfg;self.out=out
        self.rows=[];self.checked=[];self.new_refs=[]
        self.ctx=mp.get_context("spawn")
        self.proc=None;self.conn=None;self.worker_checks=0
        self.consecutive_errors=0
    def close(self):
        if self.conn is not None:
            try:self.conn.send(None)
            except (OSError,EOFError):pass
            self.conn.close();self.conn=None
        if self.proc is not None:
            self.proc.join(10)
            if self.proc.is_alive():self.proc.terminate();self.proc.join(5)
            if self.proc.is_alive():self.proc.kill();self.proc.join()
            self.proc=None
    def receive(self,timeout):
        if not self.conn.poll(timeout):
            raise TimeoutError("grasp worker timeout")
        return self.conn.recv()
    def start(self):
        self.close()
        self.conn,child=self.ctx.Pipe()
        self.proc=self.ctx.Process(target=verification_worker,
            args=(child,self.a,self.z,self.cfg,self.out))
        self.proc.start();child.close();self.worker_checks=0
        tag,payload=self.receive(self.a.worker_timeout)
        if tag!="READY":raise RuntimeError("grasp worker initialization: "+str(payload))
    def verify(self,q,update,world,source):
        index=len(self.rows)
        q=np.asarray(q,dtype=np.float64).copy()
        rec=dict(update=int(update),world=int(world),source=source,
                 status="WORKER_UNKNOWN",grasp_success=None)
        try:
            if self.proc is None or not self.proc.is_alive() or self.worker_checks>=self.a.worker_recycle:
                self.start()
            self.conn.send((q,update,world,source,index))
            tag,payload=self.receive(self.a.worker_timeout)
            if tag!="RESULT":raise RuntimeError("grasp worker: "+str(payload))
            rec=payload
            self.worker_checks+=1;self.consecutive_errors=0
            if rec["grasp_success"] is True:
                verified=self.out/"verified"/f"check_{index:05d}"/"verified_qpos.npy"
                self.new_refs.append(np.load(verified,allow_pickle=False))
        except (OSError,EOFError,TimeoutError,RuntimeError) as exc:
            if self.proc is not None:self.proc.join(.3)
            code=self.proc.exitcode if self.proc is not None else None
            rec.update(status="WORKER_CRASH_OR_TIMEOUT",grasp_success=None,
                       worker_exitcode=code,error=repr(exc))
            self.consecutive_errors+=1
            print("RAL_WORKER_RECOVER",json.dumps(rec),flush=True)
            self.close()
        self.checked.append(q);self.rows.append(rec)
        write(self.out/"verification_history.json",self.rows)
        print("RAL_DISCOVERY_VERIFY",json.dumps(rec),flush=True)
        if self.consecutive_errors>=3:
            raise RuntimeError("Three consecutive grasp worker failures; stop rather than silently train without actual feedback")
        return rec
    def diverse(self,task,indices,limit):
        if not len(indices):return []
        q=task.e.Q[indices].detach().cpu().numpy()
        d=task.measure(task.e.t(q))[0].detach().cpu().numpy()
        # Alternate closest and novel candidates. Select spatially distinct
        # candidates within this batch and avoid repeatedly auditing same pose.
        order=np.argsort(d)
        order=np.ravel(np.column_stack((order[:len(order)//2],order[::-1][:len(order)//2]))) if len(order)>1 else order
        if len(q)%2 and len(q)>1:order=np.r_[order,np.argsort(d)[len(q)//2]]
        chosen=[];poses=[]
        previous=self.checked[-512:]
        for j in order:
            x=q[j]
            if any((lambda gap:gap[0]<.004 and gap[1]<4.)(pose_gap(x,y,task.free)) for y in poses):continue
            # Rechecks of exact same pose are unnecessary for discovering new
            # reference states. A small bounded recent cache is not a label model.
            if any((lambda gap:gap[0]<.003 and gap[1]<3.)(pose_gap(x,y,task.free)) for y in previous):continue
            chosen.append((int(indices[j]),x));poses.append(x)
            if len(chosen)>=limit:break
        return chosen

def add_refs(task,verifier,out):
    new=verifier.new_refs;verifier.new_refs=[]
    if not new:return 0
    old=task.refs.detach().cpu().numpy()
    add=[]
    for q in new:
        if len(old)+len(add)>=task.a.max_refs:break
        if any((lambda g:g[0]<.005 and g[1]<5.)(pose_gap(q,r,task.free)) for r in list(old)+add):continue
        add.append(q)
    if not add:return 0
    task.refs=task.e.t(np.concatenate((old,np.asarray(add)),axis=0))
    task.new_for_resets.extend(add)
    # Do not force manipulation on resets already inside a tight verified
    # neighborhood. Retain a nonempty pool even if the proxy covers almost all.
    for key in ("random","reverse"):
        arr=getattr(task,key)
        p,r=pose_dist(arr,task.refs,task.free)
        keep=~((p<=task.a.known_pos)&(r<=np.radians(task.a.known_rot))).any(1)
        if int(keep.sum())>=4:setattr(task,key,arr[keep])
    # Reorder by current empirical distance, not the perturbation parent.
    d=task.measure(task.reverse)[0].detach().cpu().numpy()
    order=np.argsort(d,kind="stable")
    task.reverse=task.reverse[task.e.t(order,torch.long)]
    task.rev_diff=d[order]
    save_npz(out/"positive_bank.npz",refs=task.refs.detach().cpu().numpy(),
             original_count=np.array(task.original_refs),scene=task.data["scene"],signature=task.data["signature"])
    print("RAL_DISCOVERY_BANK",json.dumps(dict(added=len(add),size=len(task.refs))),flush=True)
    return len(add)

def expand_resets(task,out,update):
    if not task.new_for_resets or len(task.reverse)>=task.a.max_reverse:return 0
    e=task.e;old=task.refs
    try:
        task.refs=e.t(np.asarray(task.new_for_resets))
        raw=task.reverse_drops(task.a.new_drops,task.a.seed+100000+update)
    finally:task.refs=old
    task.new_for_resets.clear()
    settled=e.settle(raw) if len(raw) else raw
    if not len(settled):return 0
    near,_,_=task.near(settled)
    if not len(near):return 0
    p,r=pose_dist(e.t(near),task.refs,task.free)
    near=near[(~((p<=task.a.known_pos)&(r<=np.radians(task.a.known_rot))).any(1)).cpu().numpy()]
    if not len(near):return 0
    prior=task.reverse.detach().cpu().numpy();accepted=[]
    for q in near:
        if len(prior)+len(accepted)>=task.a.max_reverse:break
        if any((lambda g:g[0]<.005 and g[1]<5.)(pose_gap(q,r,task.free)) for r in list(prior)+accepted):continue
        accepted.append(q)
    if not accepted:return 0
    task.reverse=e.t(np.concatenate((prior,np.asarray(accepted)),axis=0))
    d=task.measure(task.reverse)[0].detach().cpu().numpy();order=np.argsort(d,kind="stable")
    task.reverse=task.reverse[e.t(order,torch.long)];task.rev_diff=d[order]
    save_npz(out/"dynamic_reset_pool.npz",reverse=task.reverse.detach().cpu().numpy(),
             difficulty=task.rev_diff,random=task.random.detach().cpu().numpy())
    print("RAL_DISCOVERY_RESETS",json.dumps(dict(added=len(accepted),size=len(task.reverse))),flush=True)
    return len(accepted)

def evaluate_frozen(task,net,out):
    task.evaluating=True
    try:return evaluate(task,net,out)
    finally:task.evaluating=False

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True);p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--until",required=True)
    p.add_argument("--warmstart",type=Path);p.add_argument("--resume-from",type=Path)
    p.add_argument("--worker-timeout",type=float,default=240.);p.add_argument("--worker-recycle",type=int,default=20)
    p.add_argument("--envs",type=int,default=2048)
    p.add_argument("--updates",type=int,default=10000);p.add_argument("--eval-every",type=int,default=25)
    p.add_argument("--verify-every",type=int,default=10);p.add_argument("--verify-count",type=int,default=4)
    p.add_argument("--max-checks",type=int,default=800)
    p.add_argument("--max-refs",type=int,default=256);p.add_argument("--max-reverse",type=int,default=256)
    p.add_argument("--new-drops",type=int,default=24);p.add_argument("--reserve-minutes",type=float,default=10.)
    p.add_argument("--known-pos",type=float,default=.005);p.add_argument("--known-rot",type=float,default=5.)
    p.add_argument("--shape-weight",type=float,default=.35);p.add_argument("--proxy-bonus",type=float,default=1.)
    p.add_argument("--known-bonus",type=float,default=3.);p.add_argument("--actual-bonus",type=float,default=10.)
    p.add_argument("--step-cost",type=float,default=.01);p.add_argument("--motion-cost",type=float,default=.005)
    a=p.parse_args()
    if a.resume_from and a.warmstart:p.error("choose resume or warmstart, not both")
    if a.worker_recycle<1 or a.worker_timeout<=0:p.error("invalid worker settings")
    deadline=datetime.fromisoformat(a.until)
    if deadline.tzinfo is None:p.error("--until needs explicit UTC offset")
    end=deadline.timestamp();stop=end-a.reserve_minutes*60
    if stop<=time.time():p.error("deadline too close or in past")
    if min(a.envs,a.updates,a.eval_every,a.verify_every,a.verify_count,a.max_refs,a.max_reverse,a.new_drops,a.max_checks)<1:p.error("positive counts required")
    base=read(a.base/"config.json");cfg=base["collection_config"]
    z=load_data(a.dataset)
    if hashlib.sha256(a.dataset.read_bytes()).hexdigest()!=base["dataset_sha256"]:
        raise RuntimeError("dataset differs from prepared pool")
    # Inherit model/control settings from frozen experiment, override only
    # training/knowledge parameters. No test labels are used in training.
    for k,v in base["settings"].items():
        if not hasattr(a,k):setattr(a,k,v)
    a.minibatch=a.envs;a.curriculum_gate="cohort";a.seed=31
    resume=None;start_update=0;start_transitions=0;source_envs=None;source_minibatch=None
    if a.resume_from:
        src=a.resume_from
        cfg0=read(src/"config.json")
        if cfg0["dataset_sha256"]!=base["dataset_sha256"] or cfg0["pool_sha256"]!=hashlib.sha256((a.base/"frozen_pool.npz").read_bytes()).hexdigest():
            raise RuntimeError("resume dataset/pool hash mismatch")
        source_envs=int(cfg0["settings"]["envs"]);source_minibatch=int(cfg0["settings"]["minibatch"])
        for k in ("steps","horizon","known_pos","known_rot","shape_weight","proxy_bonus","known_bonus","actual_bonus","step_cost","motion_cost","lr","epochs"):
            if cfg0["settings"].get(k)!=getattr(a,k):raise RuntimeError("resume setting mismatch: "+k)
        resume=torch.load(src/"reverse"/"policy.pt",map_location="cpu",weights_only=True)
        start_update=int(resume["update"])
        if start_update<1 or start_update>=a.updates:raise RuntimeError("invalid resume update")
        oldhistory=read(src/"reverse"/"training_history.json")
        match=[r for r in oldhistory if int(r["update"])+1==start_update]
        if len(match)!=1:raise RuntimeError("resume checkpoint/history mismatch")
        start_transitions=int(match[0]["transitions"])
        if source_envs!=a.envs or source_minibatch!=a.minibatch:
            print("RAL_RESUME_BATCH_CHANGE",json.dumps(dict(old_envs=source_envs,new_envs=a.envs,old_minibatch=source_minibatch,new_minibatch=a.minibatch,start_transitions=start_transitions)),flush=True)
        with np.load(src/"positive_bank.npz",allow_pickle=False) as f:resume_bank={k:f[k].copy() for k in f.files}
        with np.load(src/"dynamic_reset_pool.npz",allow_pickle=False) as f:resume_pool={k:f[k].copy() for k in f.files}
        if str(resume_bank["signature"].item())!=str(z["signature"].item()) or len(resume_bank["refs"])!=match[0]["bank_size"]:
            raise RuntimeError("bank/checkpoint mismatch; preserve source and recover a matching snapshot")
        if any(not np.isfinite(resume_pool[k]).all() or not len(resume_pool[k]) for k in ("random","reverse","difficulty")):
            raise RuntimeError("invalid resumed pool")
        if len(resume_pool["reverse"])!=len(resume_pool["difficulty"]):raise RuntimeError("pool difficulty mismatch")
        print("RAL_RESUME_SOURCE",str(src),"update",start_update,"bank",len(resume_bank["refs"]),"pool",len(resume_pool["reverse"]),flush=True)
    a.out.mkdir(parents=True,exist_ok=False)
    out=a.out/"reverse";out.mkdir()
    with np.load(a.base/"frozen_pool.npz",allow_pickle=False) as f:pool={k:f[k].copy() for k in f.files}
    if str(pool["signature"].item())!=str(z["signature"].item()) or str(pool["scene"].item())!=str(z["scene"].item()):
        raise RuntimeError("pool identity mismatch")
    if not np.all((z["split"][pool["ref_source_id"]]=="train")&(z["labels"][pool["ref_source_id"]]==1)):
        raise RuntimeError("reference leakage")
    if not np.all(z["split"][pool["eval_source_id"]]=="test"):raise RuntimeError("test manifest mismatch")
    save_npz(a.out/"frozen_pool.npz",**pool)
    write(a.out/"config.json",dict(protocol="dynamic_positive_cost_v1",deadline=a.until,
          pool_sha256=hashlib.sha256((a.base/"frozen_pool.npz").read_bytes()).hexdigest(),
          dataset_sha256=base["dataset_sha256"],settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}))
    torch.manual_seed(a.seed);np.random.seed(a.seed)
    task=DiscoveryTask(a,z,cfg);task.install(pool);task.original_refs=len(task.refs);task.new_for_resets=[]
    if resume is not None:
        task.refs=task.e.t(resume_bank["refs"]);task.original_refs=int(resume_bank["original_count"])
        task.random=task.e.t(resume_pool["random"]);task.reverse=task.e.t(resume_pool["reverse"]);task.rev_diff=resume_pool["difficulty"]
    # Initial exploration retains full mixed distribution rather than
    # artificially waiting for a very narrow exact-neighborhood success rate.
    task.begin_mode("reverse");task.level=2;task.restart(task.all)
    net=ActorCritic(task.obs().shape[1]).to(task.device)
    if a.warmstart:
        old=torch.load(a.warmstart,map_location=task.device,weights_only=True)["model"]
        # Actor warm-start, critic restarts because reward semantics changed.
        net.load_state_dict({k:v for k,v in old.items() if k.startswith("actor.") or k=="logstd"},strict=False)
        print("RAL_DISCOVERY_WARMSTART",str(a.warmstart),flush=True)
    opt=torch.optim.Adam(net.parameters(),lr=a.lr,eps=1e-5)
    if resume is not None:
        net.load_state_dict(resume["model"]);opt.load_state_dict(resume["optimizer"])
        task.rng=np.random.default_rng(a.seed+109+start_update);task.restart(task.all)
        torch.manual_seed(a.seed+start_update)
    verifier=Verifier(a,z,cfg,a.out)
    recent=deque(maxlen=100);history=[];evaluations=[];rolling=deque(maxlen=10)
    running=torch.zeros(task.n,device=task.device);started=time.time()
    completed=start_update;last_eval=None
    if resume is not None:
        write(a.out/"resume_source.json",dict(source=str(a.resume_from),checkpoint_update=start_update,checkpoint_transitions=start_transitions,source_envs=source_envs,new_envs=a.envs,source_minibatch=source_minibatch,new_minibatch=a.minibatch,source_history_last_update=int(oldhistory[-1]["update"])+1,bank_size=len(task.refs),reverse_pool=len(task.reverse),note="Model and optimizer restored; new reset states/RNG; discarded partial rollout and uncommitted verification. Source evidence retained separately."))
        checkpoint(out/"policy.pt",net,opt,start_update,task)
        save_npz(a.out/"dynamic_reset_pool.npz",reverse=task.reverse.detach().cpu().numpy(),difficulty=task.rev_diff,random=task.random.detach().cpu().numpy())
    save_npz(a.out/"positive_bank.npz",refs=task.refs.detach().cpu().numpy(),original_count=np.array(task.original_refs),
             scene=z["scene"],signature=z["signature"])
    try:
        for update in range(start_update+1,a.updates+1):
            if time.time()>=stop:break
            tick=time.time();X=[];Z=[];L=[];V=[];R=[];D=[]
            ep=touches=badn=knownn=actualn=proxies=checks=0
            for t in range(a.steps):
                with torch.no_grad():
                    x=task.obs();z0,u,lp,val=net.sample(x)
                    rew,done,succ,bad,timeout=task.step(u,task.all)
                    knownn+=int(succ.sum());proxies+=int(task.proxy_event.sum())
                    if update%a.verify_every==0 and t==a.steps-1 and time.time()<stop-60 and len(verifier.rows)<a.max_checks:
                        inds=(task.event_ready&~bad&~succ).nonzero().flatten().detach().cpu().numpy()
                        for world,q in verifier.diverse(task,inds,min(a.verify_count,a.max_checks-len(verifier.rows))):
                            if time.time()>=stop-60:break
                            task.checked[world]=True
                            rec=verifier.verify(q,update,world,"training_rollout_stable_contact")
                            checks+=1
                            if rec["grasp_success"] is True:
                                rew[world]+=a.actual_bonus;done[world]=True;succ[world]=True;actualn+=1
                    ep+=int(done.sum());touches+=int((done&task.touch).sum());badn+=int(bad.sum())
                    running+=rew;recent.extend(running[done].tolist());running.masked_fill_(done,0.)
                    X.append(x);Z.append(z0);L.append(lp);V.append(val);R.append(rew);D.append(done)
                    task.restart(done)
            with torch.no_grad():
                last=net.value(task.obs());adv=torch.zeros_like(last);A=[]
                for t in reversed(range(a.steps)):
                    cont=(~D[t]).float();nv=last if t==a.steps-1 else V[t+1]
                    adv=R[t]+.99*nv*cont-V[t]+.99*.95*cont*adv;A.append(adv)
                A=torch.stack(A[::-1]);returns=(A+torch.stack(V)).flatten();adv=A.flatten()
                adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
                x=torch.cat(X);z0=torch.cat(Z);oldlp=torch.cat(L)
            losses=[]
            for _ in range(a.epochs):
                for ids in torch.randperm(len(x),device=task.device).split(a.minibatch):
                    dist=net.distribution(x[ids]);new=net.logp(dist,z0[ids])
                    ratio=(new-oldlp[ids]).clamp(-20,20).exp()
                    actor=-torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids]).mean()
                    critic=.5*(net.value(x[ids])-returns[ids]).square().mean()
                    loss=actor+.5*critic-.002*dist.entropy().sum(-1).mean()
                    opt.zero_grad(set_to_none=True);loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(),.5);opt.step();losses.append(float(loss.detach()))
            # Do not change reference potential within a collected PPO batch.
            added=add_refs(task,verifier,a.out)
            # Bank version change alters observations; reset unfinished
            # episodes at the same boundary, not mid-rollout.
            interrupted=0
            if added:
                interrupted=int((task.age>0).sum());task.restart(task.all);running.zero_()
            completed=update
            rolling.append(time.time()-tick)
            row=dict(mode="reverse",update=update-1,transitions=start_transitions+(update-start_update)*task.n*a.steps,
                     segment_transitions=(update-start_update)*task.n*a.steps,envs=task.n,minibatch=a.minibatch,
                     episodes=ep,episodes_touched=touches,invalid=badn,proxy_recovered=knownn,
                     proxy_neighborhood_events=proxies,actual_grasp_success=actualn,actual_grasp_checks=checks,
                     bank_size=len(task.refs),new_references=added,reverse_pool=len(task.reverse),
                     interrupted_training_episodes=interrupted,curriculum_level=task.level,
                     mean_episode_reward=float(np.mean(recent)) if recent else None,mean_loss=float(np.mean(losses)),
                     elapsed_s=time.time()-started,rolling_steps_per_second=task.n*a.steps/max(1e-6,float(np.mean(rolling))),
                     eta_both_training_s=min(max(0,stop-time.time()),max(0,a.updates-update)*float(np.mean(rolling))),overall_training_progress=update/a.updates)
            history.append(row);write(out/"training_history.json",history)
            print("RAL_DISCOVERY_PPO",json.dumps(row),flush=True)
            print(f"RAL_PROGRESS update={update} steps={row['transitions']:,} SPS={row['rolling_steps_per_second']:.0f} "
                  f"remaining={duration(row['eta_both_training_s'])} refs={len(task.refs)} checks={len(verifier.rows)} "
                  f"actual={sum(r['grasp_success'] is True for r in verifier.rows)} known={knownn}/{ep} touch={touches}/{ep}",flush=True)
            if update%a.eval_every==0 and time.time()<stop-60:
                folder=out/"checkpoints"/f"update_{update:05d}";folder.mkdir(parents=True)
                checkpoint(folder/"policy.pt",net,opt,update,task)
                rep=evaluate_frozen(task,net,folder)
                item=dict(update=update,transitions=row["transitions"],bank_size=len(task.refs),
                          **{k:v for k,v in rep.items() if k!="results"})
                evaluations.append(item);write(out/"checkpoint_evaluations.json",evaluations)
                print("RAL_CHECKPOINT_EVAL",json.dumps(item),flush=True)
                if time.time()<stop-120:expand_resets(task,a.out,update)
                task.restart(task.all);running.zero_()
            if update%5==0 or added:
                checkpoint(out/"policy.pt",net,opt,update,task)
                save_npz(a.out/"dynamic_reset_pool.npz",reverse=task.reverse.detach().cpu().numpy(),
                         difficulty=task.rev_diff,random=task.random.detach().cpu().numpy())
        checkpoint(out/"policy.pt",net,opt,completed,task)
        # Reserve time for deterministic final rollout and final artifact save.
        if time.time()<end:
            last_eval=evaluate_frozen(task,net,out)
        save_npz(a.out/"dynamic_reset_pool.npz",reverse=task.reverse.detach().cpu().numpy(),
                 difficulty=task.rev_diff,random=task.random.detach().cpu().numpy())
        summary=dict(protocol="dynamic_positive_cost_v1",updates=completed,transitions=start_transitions+(completed-start_update)*task.n*a.steps,
                     segment_transitions=(completed-start_update)*task.n*a.steps,envs=task.n,minibatch=a.minibatch,
                     initial_refs=task.original_refs,final_refs=len(task.refs),reverse_pool=len(task.reverse),
                     resume_update=start_update,resume_transitions=start_transitions,segment_updates=completed-start_update,
                     verification_checks=len(verifier.rows),actual_verified_success=sum(r["grasp_success"] is True for r in verifier.rows),
                     verification_unknown=sum(r["grasp_success"] is None for r in verifier.rows),
                     deadline=a.until,finished_at=datetime.now().astimezone().isoformat(),
                     eval={k:v for k,v in last_eval.items() if k!="results"} if last_eval else None,
                     limitations="training physical rewards use CPU pose transfer; tight known-positive hits are proxy; test never updates bank; no explicit per-goal learned cost model; full mixed initialization")
        write(a.out/"summary.json",summary);print("RAL_DISCOVERY_SUMMARY",json.dumps(summary),flush=True)
    except KeyboardInterrupt:
        # Existing last completed checkpoint is safer than serializing a partially updated optimizer.
        print("RAL_DISCOVERY_INTERRUPTED",completed,flush=True)
    finally:verifier.close()
    return 0

if __name__=="__main__":raise SystemExit(main())
