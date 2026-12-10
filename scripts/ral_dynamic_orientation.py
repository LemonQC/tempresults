#!/usr/bin/env python3
"""Orientation-only positive experience PPO, shared SR5 implementation for 4090/3090.
Absolute XYZ is not a goal. Pure reverse reset sampling; staged difficulty.
Orientation proximity is only a proxy; physical checks still use full pose.
No assumed object symmetries, no test leakage, no continuous grasp claim.
"""
import argparse
from collections import deque
from datetime import datetime
import hashlib
import json
import math
import shutil
import multiprocessing as mp
import faulthandler
from pathlib import Path
from types import SimpleNamespace
import time
import numpy as np
import torch
from torch import nn
import mujoco as mj
from ral_positive_ppo import RecoveryTask,ActorCritic,load_data,evaluate,save_npz,duration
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
                    update=update,level=task.level,
                    refs=task.refs.detach().cpu(),reverse=task.reverse.detach().cpu(),
                    random=task.random.detach().cpu(),difficulty=torch.as_tensor(task.rev_diff),
                    original_refs=task.original_refs,reward_version=task.a.reward_version,
                    pending_refs=torch.as_tensor(np.asarray(task.new_for_resets))),tmp);tmp.replace(p)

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
        self.initial_outside=torch.zeros_like(self.all)
        self.initial_broad_outside=torch.zeros_like(self.all)

    def measure(self,q):
        # SO(3) geodesic to the verified orientation set. XYZ is diagnostic only.
        f=self.free
        x=q[:,f+3:f+7]; y=self.refs[:,f+3:f+7]
        x=x/x.norm(dim=1,keepdim=True).clamp_min(1e-8)
        y=y/y.norm(dim=1,keepdim=True).clamp_min(1e-8)
        angles=2*torch.acos((x@y.T).abs().clamp(0,1))
        r,idx=angles.min(1)
        p=(q[:,f:f+3]-self.refs[idx,f:f+3]).norm(dim=1)
        return r/self.rotation_tol,r<=self.rotation_tol,p,r

    @torch.no_grad()
    def refresh_reverse(self):
        d=np.concatenate([self.measure(self.reverse[i:i+self.n])[0].cpu().numpy()
                          for i in range(0,len(self.reverse),self.n)])
        order=np.argsort(d,kind="stable")
        self.reverse=self.reverse[self.e.t(order,torch.long)]
        self.rev_diff=d[order]
        # Never train on already-near orientation resets.
        self.eligible=np.flatnonzero(self.rev_diff>np.radians(self.a.known_rot)/self.rotation_tol)
        return len(self.eligible)

    @torch.no_grad()
    def restart(self,mask):
        k=int(mask.sum())
        if not k:return
        if not len(self.eligible):
            raise RuntimeError("No outside-orientation reverse resets; inspect orientation coverage, not XYZ.")
        count=max(1,int(np.ceil((.25,.50,1.)[self.level]*len(self.eligible))))
        ids=self.eligible[self.rng.integers(count,size=k)]
        q=self.e.Q.clone();q[mask]=self.reverse[self.e.t(ids,torch.long)]
        kind=self.start_kind.clone();kind[mask]=1
        self.reset_states(mask,q,kind)

    @torch.no_grad()
    def reset_states(self,mask,q,kind):
        super().reset_states(mask,q,kind)
        self.stable_hold.masked_fill_(mask,0)
        self.proxy_paid.masked_fill_(mask,False)
        self.checked.masked_fill_(mask,False)
        r=self.measure(q)[3]
        self.initial_outside.copy_(torch.where(mask,r>np.radians(self.a.known_rot),self.initial_outside))
        self.initial_broad_outside.copy_(torch.where(mask,r>self.rotation_tol,self.initial_broad_outside))
    @torch.no_grad()
    def step(self,u,live):
        e=self.e;a=self.a
        # Evaluation includes the original independent cohort. Already-near
        # starts are not recovery successes; skip manipulation on those rows.
        skipped=live&~self.initial_outside
        live=live&self.initial_outside
        d0,_,_,_=self.measure(e.Q);reach0=self.reach()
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
        d1,inside,_,r1=self.measure(e.Q)
        v=e.V[:,e.ov:e.ov+6]
        invalid=live&(nf|col|~e.inside()|~e.finite())
        moved=(e.object_pos()-self.origin).norm(dim=1)>=.004
        oq=e.Q[:,self.free+3:self.free+7];oq=oq/oq.norm(dim=1,keepdim=True).clamp_min(1e-8)
        q0=self.origin_rot/self.origin_rot.norm(dim=1,keepdim=True).clamp_min(1e-8)
        rotated=2*torch.acos((oq*q0).sum(1).abs().clamp(0,1))>=np.radians(3.)
        moved|=rotated
        still=live&~invalid&self.touch&moved&(v[:,:3].norm(dim=1)<.015)&(v[:,3:].norm(dim=1)<.10)
        self.stable_hold.copy_(torch.where(still,self.stable_hold+1,torch.zeros_like(self.stable_hold)))
        stable=still&(self.stable_hold>=int(np.ceil(.3/self.dt)))
        self.event_ready.copy_(stable&~self.checked)
        self.hold.copy_(torch.where(stable&inside,self.hold+1,torch.zeros_like(self.hold)))
        proxy=stable&rotated&self.initial_broad_outside&inside&(self.hold>=int(np.ceil(.3/self.dt)))
        first_proxy=proxy&~self.proxy_paid
        self.proxy_paid|=first_proxy
        self.proxy_event.copy_(first_proxy)
        # Tight neighborhood of a verified reference: reuse knowledge as an
        # explicitly approximate terminal reward. Never call this actual grasp.
        known=stable&rotated&(r1<=np.radians(a.known_rot))
        self.known_event.copy_(known)
        # Evaluation uses the same known-reference stopping criterion but no
        # training verifier, reward injection, or mutation of the knowledge bank.
        success=known
        timeout=live&~invalid&~success&(self.age>=a.horizon)
        done=invalid|success|timeout|skipped
        # Geometry only guides exploration. Actual interaction cost is charged
        # per time step and commanded motion. Critic estimates expected return.
        reward=a.shape_weight*(d0-d1).clamp(-2,2)
        reward+=.4*((reach0-self.reach())/.10).clamp(-1,1)
        # Contact and broad orientation entry are diagnostics/eligibility only.
        # No reward for merely touching the object or crossing the broad gate.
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
    # Keep the full physical reset archive; sample only orientation-eligible rows.
    task.refresh_reverse()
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
    r=task.measure(e.t(near))[3]
    near=near[(r>np.radians(task.a.known_rot)).cpu().numpy()]
    if not len(near):return 0
    prior=task.reverse.detach().cpu().numpy();accepted=[]
    for q in near:
        if len(prior)+len(accepted)>=task.a.max_reverse:break
        if any((lambda g:g[0]<.005 and g[1]<5.)(pose_gap(q,r,task.free)) for r in list(prior)+accepted):continue
        accepted.append(q)
    if not accepted:return 0
    task.reverse=e.t(np.concatenate((prior,np.asarray(accepted)),axis=0))
    task.refresh_reverse()
    save_npz(out/"dynamic_reset_pool.npz",reverse=task.reverse.detach().cpu().numpy(),
             difficulty=task.rev_diff,random=task.random.detach().cpu().numpy())
    print("RAL_DISCOVERY_RESETS",json.dumps(dict(added=len(accepted),size=len(task.reverse))),flush=True)
    return len(accepted)

def evaluate_frozen(task,net,out):
    task.evaluating=True
    try:
        rep=evaluate(task,net,out)
        outside=[r for r in rep["results"] if r["initial_distance"]>np.radians(task.a.known_rot)/task.rotation_tol]
        rep.update(initial_orientation_near=len(rep["results"])-len(outside),
                   recovery_eligible=len(outside),
                   eligible_proxy_recovered=sum(r["proxy_recovered"] for r in outside),
                   eligible_proxy_rate=sum(r["proxy_recovered"] for r in outside)/len(outside) if outside else None,
                   distance_metric="SO3_geodesic_over_rot_tol")
        write(out/"eval_summary.json",rep)
        return rep
    finally:task.evaluating=False

def continue_archive(run,start,history,evaluations,verification,cfg0):
    archive=run/"continuation_archive"/f"update_{start:05d}_{time.time_ns()}"
    archive.mkdir(parents=True)
    for rel in ("config.json","summary.json","reverse/training_history.json",
                "reverse/checkpoint_evaluations.json","verification_history.json","orientation_preflight.json"):
        src=run/rel
        if src.exists():
            dst=archive/rel;dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,dst)
    policy=run/"reverse"/"policy.pt"
    if policy.exists():shutil.copy2(policy,archive/"policy.pt")
    for p in (run/"reverse"/"checkpoints").glob("update_*"):
        if p.is_dir() and p.name[7:].isdigit() and int(p.name[7:])>start:
            dst=archive/"checkpoints"/p.name;dst.parent.mkdir(exist_ok=True)
            shutil.move(str(p),str(dst))
    for p in (run/"verified").glob("check_*"):
        if p.is_dir() and p.name[6:].isdigit() and int(p.name[6:])>=len(verification):
            dst=archive/"verified"/p.name;dst.parent.mkdir(exist_ok=True)
            shutil.move(str(p),str(dst))
    for rel in ("summary.json","reverse/eval_summary.json","reverse/eval_poses.npz","reverse/eval_trace.npz"):
        src=run/rel
        if src.exists():
            dst=archive/"previous_final"/rel;dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.move(str(src),str(dst))
    write(run/"reverse"/"training_history.json",history)
    write(run/"reverse"/"checkpoint_evaluations.json",evaluations)
    write(run/"verification_history.json",verification)
    return str(archive)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True);p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--until",required=True)
    p.add_argument("--machine",required=True,choices=("4090","3090"))
    p.add_argument("--warmstart",type=Path);p.add_argument("--resume-from",type=Path)
    p.add_argument("--continue-in-place",action="store_true",help="Resume the last committed update in --out; preserve prior history and archive uncommitted tail")
    p.add_argument("--migrate-absolute",action="store_true",help="Explicitly transfer the old absolute-pose actor and bank to the orientation-only objective")
    p.add_argument("--stage1-updates",type=int,default=100)
    p.add_argument("--stage2-updates",type=int,default=250)
    p.add_argument("--min-orientation-resets",type=int,default=64)
    p.add_argument("--worker-timeout",type=float,default=240.);p.add_argument("--worker-recycle",type=int,default=20)
    p.add_argument("--envs",type=int,default=2048)
    p.add_argument("--updates",type=int,default=10000);p.add_argument("--eval-every",type=int,default=25)
    p.add_argument("--verify-every",type=int,default=10);p.add_argument("--verify-count",type=int,default=4)
    p.add_argument("--max-checks",type=int,default=800)
    p.add_argument("--max-refs",type=int,default=256);p.add_argument("--max-reverse",type=int,default=256)
    p.add_argument("--new-drops",type=int,default=24);p.add_argument("--reserve-minutes",type=float,default=10.)
    p.add_argument("--known-pos",type=float,default=.005);p.add_argument("--known-rot",type=float,default=15.)
    p.add_argument("--shape-weight",type=float,default=.35)
    p.add_argument("--known-bonus",type=float,default=3.);p.add_argument("--actual-bonus",type=float,default=10.)
    p.add_argument("--step-cost",type=float,default=.01);p.add_argument("--motion-cost",type=float,default=.005)
    a=p.parse_args()
    if a.resume_from or a.warmstart:p.error("Use --continue-in-place with the same run directory")
    if a.migrate_absolute and not a.continue_in_place:p.error("--migrate-absolute requires --continue-in-place")
    if not (0<a.stage1_updates<a.stage2_updates) or a.min_orientation_resets<1 or not (0<a.known_rot<180):p.error("invalid orientation curriculum settings")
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
    a.minibatch=a.envs;a.curriculum_gate="orientation_fixed_schedule";a.seed=31
    a.reverse_fraction=1.0
    a.distance_metric="orientation_geodesic"
    a.reward_version="orientation_simple_v3"
    a.contact_bonus=0.0;a.proxy_bonus=0.0
    a.train_reset_mode="reverse_only"
    if not a.known_rot<a.rot_tol: p.error("known_rot must be below broad rot_tol")
    gpu_name=torch.cuda.get_device_name(torch.device(a.device))
    if a.machine not in gpu_name:raise RuntimeError(f"Machine mismatch: requested {a.machine}, actual {gpu_name}")
    a.gpu_name=gpu_name
    resume=None;start_update=0;start_transitions=0
    oldhistory=[];old_evals=[];old_verify=[];segments=[];cfg0=None
    reward_changed=False;elapsed_offset=0.;resume_pending=[];curriculum_origin=0
    if a.continue_in_place:
        src=a.out
        cfg0=read(src/"config.json")
        protocol=cfg0.get("protocol");absolute=protocol=="dynamic_positive_cost_v1"
        if protocol not in ("dynamic_orientation_cost_v2","dynamic_orientation_cost_v3","dynamic_positive_cost_v1") or (absolute and not a.migrate_absolute):
            raise RuntimeError("Absolute-pose migration requires explicit --migrate-absolute; other protocols unsupported.")
        old=cfg0["settings"]
        if (not absolute or old.get("machine") is not None) and old.get("machine")!=a.machine:raise RuntimeError("resume machine mismatch")
        if cfg0["dataset_sha256"]!=base["dataset_sha256"] or cfg0["pool_sha256"]!=hashlib.sha256((a.base/"frozen_pool.npz").read_bytes()).hexdigest():
            raise RuntimeError("resume dataset/pool hash mismatch")
        shared=("envs","minibatch","steps","horizon","rot_tol","shape_weight","known_bonus","actual_bonus","step_cost","motion_cost","lr","epochs","max_refs","max_reverse","verify_every","verify_count","eval_every","new_drops","pos_step","rot_step","servo_profile","collision_mode","deep_contact_m")
        for k in shared+(() if absolute else ("known_rot","stage1_updates","stage2_updates")):
            if old.get(k)!=getattr(a,k):raise RuntimeError("resume setting mismatch: "+k)
        resume=torch.load(src/"reverse"/"policy.pt",map_location="cpu",weights_only=True)
        reward_changed=absolute or resume.get("reward_version", "orientation_simple_v3" if protocol=="dynamic_orientation_cost_v3" else "orientation_v2")!=a.reward_version
        start_update=int(resume["update"])
        curriculum_origin=start_update if absolute else int(cfg0.get("curriculum_origin_update",0))
        if start_update<1 or start_update>=a.updates:raise RuntimeError("No completed checkpoint or target --updates already reached")
        all_history=read(src/"reverse"/"training_history.json")
        oldhistory=[row for row in all_history if int(row["update"])<start_update]
        if len(oldhistory)!=start_update or any(int(row["update"])!=j for j,row in enumerate(oldhistory)):
            raise RuntimeError("resume checkpoint/history mismatch")
        old_reward="absolute_pose_v1" if absolute else "orientation_v2" if protocol=="dynamic_orientation_cost_v2" else "orientation_simple_v3"
        for row in oldhistory:row.setdefault("reward_version",old_reward)
        last=oldhistory[-1];start_transitions=int(last["transitions"]);elapsed_offset=float(last["elapsed_s"])
        ep=src/"reverse"/"checkpoint_evaluations.json";vp=src/"verification_history.json"
        old_evals=[x for x in (read(ep) if ep.exists() else []) if int(x["update"])<=start_update]
        for row in old_evals:row.setdefault("distance_metric","absolute_xyz_SO3" if absolute else "SO3_geodesic_over_rot_tol")
        old_verify=[x for x in (read(vp) if vp.exists() else []) if int(x["update"])<=start_update]
        segments=cfg0.get("continuation_segments",[])
        if all(k in resume for k in ("refs","reverse","random","difficulty","original_refs")):
            resume_bank=dict(refs=resume["refs"].numpy(),original_count=int(resume["original_refs"]))
            resume_pool={k:resume[k].numpy() for k in ("random","reverse","difficulty")}
            if "pending_refs" in resume:resume_pending=list(resume["pending_refs"].numpy())
        else:
            # Legacy v2/v3 checkpoints did not embed the bank. Only use a
            # matching saved bank; fail closed on an interrupted bank update.
            with np.load(src/"positive_bank.npz",allow_pickle=False) as f:
                if str(f["signature"].item())!=str(z["signature"].item()):raise RuntimeError("bank signature mismatch")
                resume_bank={k:f[k].copy() for k in f.files}
            with np.load(src/"dynamic_reset_pool.npz",allow_pickle=False) as f:resume_pool={k:f[k].copy() for k in f.files}
            if any(int(x["update"])>=start_update and int(x.get("new_references",0)) for x in all_history):
                raise RuntimeError("Legacy checkpoint has later bank mutations; do not overwrite run")
        if len(resume_bank["refs"])!=int(last["bank_size"]):
            raise RuntimeError("bank/checkpoint mismatch; preserve source")
        if any(not np.isfinite(resume_pool[k]).all() or not len(resume_pool[k]) for k in ("random","reverse","difficulty")):
            raise RuntimeError("invalid resumed pool")
        if not np.isfinite(resume_bank["refs"]).all() or len(resume_pool["reverse"])!=len(resume_pool["difficulty"]):
            raise RuntimeError("invalid reference bank or pool difficulty")
        print("RAL_CONTINUE_SOURCE",json.dumps(dict(machine=a.machine,update=start_update,
              bank=len(resume_bank["refs"]),reverse_pool=len(resume_pool["reverse"]),reward_changed=reward_changed,
              previous_history=len(all_history),retained_history=len(oldhistory))),flush=True)
    else:
        a.out.mkdir(parents=True,exist_ok=False)
    out=a.out/"reverse";out.mkdir(exist_ok=a.continue_in_place)
    with np.load(a.base/"frozen_pool.npz",allow_pickle=False) as f:pool={k:f[k].copy() for k in f.files}
    if str(pool["signature"].item())!=str(z["signature"].item()) or str(pool["scene"].item())!=str(z["scene"].item()):
        raise RuntimeError("pool identity mismatch")
    if not np.all((z["split"][pool["ref_source_id"]]=="train")&(z["labels"][pool["ref_source_id"]]==1)):
        raise RuntimeError("reference leakage")
    if not np.all(z["split"][pool["eval_source_id"]]=="test"):raise RuntimeError("test manifest mismatch")
    if not a.continue_in_place:save_npz(a.out/"frozen_pool.npz",**pool)
    torch.manual_seed(a.seed);np.random.seed(a.seed)
    task=DiscoveryTask(a,z,cfg);task.install(pool);task.original_refs=len(task.refs);task.new_for_resets=[]
    if resume is not None:
        task.refs=task.e.t(resume_bank["refs"]);task.original_refs=int(resume_bank["original_count"])
        task.random=task.e.t(resume_pool["random"]);task.reverse=task.e.t(resume_pool["reverse"]);task.rev_diff=resume_pool["difficulty"]
        task.new_for_resets=list(resume_pending)
    eligible=task.refresh_reverse()
    eval_near=int((task.measure(task.e.t(task.eval_q))[3]<=np.radians(a.known_rot)).sum())
    preflight=dict(status="READY" if eligible>=a.min_orientation_resets else "INSUFFICIENT_ORIENTATION_RESETS",
          machine=a.machine,gpu=gpu_name,refs=len(task.refs),reverse_total=len(task.reverse),
          reverse_eligible=eligible,required=a.min_orientation_resets,
          eval_total=len(task.eval_q),eval_initial_near=eval_near,
          initial_angle_quantiles_deg=(np.quantile(task.rev_diff,[0,.25,.5,.75,1])*a.rot_tol).tolist())
    if not a.continue_in_place:write(a.out/"orientation_preflight.json",preflight)
    print("RAL_ORIENTATION_PREFLIGHT",json.dumps(preflight),flush=True)
    if eligible<a.min_orientation_resets:
        raise RuntimeError("Insufficient orientation-only reverse tasks; do not silently loosen the criterion or train on already-near states.")
    task.begin_mode("reverse")
    net=ActorCritic(task.obs().shape[1]).to(task.device)
    opt=torch.optim.Adam(net.parameters(),lr=a.lr,eps=1e-5)
    if resume is not None:
        if int(resume["obs_dim"])!=net.actor[0].in_features:raise RuntimeError("obs dimension mismatch")
        if reward_changed:
            # Actor and exploration scale survive; critic and Adam are fresh
            # because value targets changed. No old reward returns are replayed.
            actor={k:v for k,v in resume["model"].items() if k.startswith("actor.") or k=="logstd"}
            net.load_state_dict(actor,strict=False)
        else:
            net.load_state_dict(resume["model"]);opt.load_state_dict(resume["optimizer"])
        task.level=0 if absolute else int(resume["level"])
        task.rng=np.random.default_rng(a.seed+109+start_update);task.restart(task.all)
        torch.manual_seed(a.seed+start_update)
        archive=continue_archive(a.out,start_update,oldhistory,old_evals,old_verify,cfg0)
        segments=list(segments)+[dict(start_after_update=start_update,from_protocol=cfg0["protocol"],
              to_protocol="dynamic_orientation_cost_v3",reward_changed=reward_changed,
              actor_restored=True,critic_restored=not reward_changed,optimizer_restored=not reward_changed,
              archive=archive,at=datetime.now().astimezone().isoformat())]
        print("RAL_CONTINUE_READY",json.dumps(segments[-1]),flush=True)
    write(a.out/"config.json",dict(protocol="dynamic_orientation_cost_v3",deadline=a.until,
          pool_sha256=hashlib.sha256((a.base/"frozen_pool.npz").read_bytes()).hexdigest(),
          dataset_sha256=base["dataset_sha256"],continuation_segments=segments,curriculum_origin_update=curriculum_origin,
          settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}))
    write(a.out/"orientation_preflight.json",preflight)
    verifier=Verifier(a,z,cfg,a.out)
    verifier.rows=list(old_verify)
    for k in range(max(0,len(old_verify)-512),len(old_verify)):
        vp=a.out/"verified"/f"check_{k:05d}"/"candidate_qpos.npy"
        if vp.exists():verifier.checked.append(np.load(vp,allow_pickle=False))
    recent=deque(maxlen=100);history=list(oldhistory);evaluations=list(old_evals);rolling=deque(maxlen=10)
    running=torch.zeros(task.n,device=task.device);started=time.time()
    completed=start_update;last_eval=None;stop_reason="BUDGET_OR_DEADLINE"
    save_npz(a.out/"positive_bank.npz",refs=task.refs.detach().cpu().numpy(),original_count=np.array(task.original_refs),
             scene=z["scene"],signature=z["signature"])
    save_npz(a.out/"dynamic_reset_pool.npz",reverse=task.reverse.detach().cpu().numpy(),difficulty=task.rev_diff,
             random=task.random.detach().cpu().numpy())
    # Commit the restored actor/critic and exact bank together before rollout.
    if resume is not None:checkpoint(out/"policy.pt",net,opt,start_update,task)
    try:
        for update in range(start_update+1,a.updates+1):
            if time.time()>=stop:break
            if len(task.eligible)<a.min_orientation_resets:
                stop_reason="ORIENTATION_POOL_COVERED";break
            curriculum_update=update-curriculum_origin
            level=0 if curriculum_update<=a.stage1_updates else 1 if curriculum_update<=a.stage2_updates else 2
            if level!=task.level:
                task.level=level;task.restart(task.all);running.zero_()
                print("RAL_ORIENTATION_CURRICULUM",json.dumps(dict(update=update,level=level,eligible=len(task.eligible))),flush=True)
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
                interrupted=int((task.age>0).sum())
                if len(task.eligible)>=a.min_orientation_resets:task.restart(task.all)
                running.zero_()
            completed=update
            rolling.append(time.time()-tick)
            row=dict(mode="reverse",update=update-1,transitions=start_transitions+(update-start_update)*task.n*a.steps,
                     segment_transitions=(update-start_update)*task.n*a.steps,envs=task.n,minibatch=a.minibatch,
                     episodes=ep,episodes_touched=touches,invalid=badn,proxy_recovered=knownn,
                     proxy_neighborhood_events=proxies,actual_grasp_success=actualn,actual_grasp_checks=checks,
                     bank_size=len(task.refs),new_references=added,reverse_pool=len(task.reverse),
                     interrupted_training_episodes=interrupted,curriculum_level=task.level,
                     eligible_reverse_pool=len(task.eligible),machine=a.machine,reward_version=a.reward_version,
                     mean_episode_reward=float(np.mean(recent)) if recent else None,mean_loss=float(np.mean(losses)),
                     elapsed_s=elapsed_offset+time.time()-started,rolling_steps_per_second=task.n*a.steps/max(1e-6,float(np.mean(rolling))),
                     eta_both_training_s=min(max(0,stop-time.time()),max(0,a.updates-update)*float(np.mean(rolling))),overall_training_progress=update/a.updates)
            history.append(row);write(out/"training_history.json",history)
            print("RAL_DISCOVERY_PPO",json.dumps(row),flush=True)
            print(f"RAL_PROGRESS update={update} steps={row['transitions']:,} SPS={row['rolling_steps_per_second']:.0f} "
                  f"remaining={duration(row['eta_both_training_s'])} refs={len(task.refs)} checks={len(verifier.rows)} "
                  f"actual={sum(r['grasp_success'] is True for r in verifier.rows)} known={knownn}/{ep} touch={touches}/{ep}",flush=True)
            if update%a.eval_every==0 and time.time()<stop-60:
                folder=out/"checkpoints"/f"update_{update:05d}";folder.mkdir(parents=True,exist_ok=False)
                checkpoint(folder/"policy.pt",net,opt,update,task)
                rep=evaluate_frozen(task,net,folder)
                item=dict(update=update,transitions=row["transitions"],bank_size=len(task.refs),
                          **{k:v for k,v in rep.items() if k!="results"})
                evaluations.append(item);write(out/"checkpoint_evaluations.json",evaluations)
                print("RAL_CHECKPOINT_EVAL",json.dumps(item),flush=True)
                if time.time()<stop-120:expand_resets(task,a.out,update)
                if len(task.eligible)>=a.min_orientation_resets:task.restart(task.all)
                running.zero_()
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
        summary=dict(protocol="dynamic_orientation_cost_v3",updates=completed,transitions=start_transitions+(completed-start_update)*task.n*a.steps,
                     segment_transitions=(completed-start_update)*task.n*a.steps,envs=task.n,minibatch=a.minibatch,
                     initial_refs=task.original_refs,final_refs=len(task.refs),reverse_pool=len(task.reverse),
                     eligible_reverse_pool=len(task.eligible),machine=a.machine,stop_reason=stop_reason,
                     resume_update=start_update,resume_transitions=start_transitions,segment_updates=completed-start_update,
                     verification_checks=len(verifier.rows),actual_verified_success=sum(r["grasp_success"] is True for r in verifier.rows),
                     verification_unknown=sum(r["grasp_success"] is None for r in verifier.rows),
                     deadline=a.until,finished_at=datetime.now().astimezone().isoformat(),
                     eval={k:v for k,v in last_eval.items() if k!="results"} if last_eval else None,
                     limitations="No contact or broad-neighborhood reward; orientation-only proxy, no assumed symmetry; XYZ not a goal; physical rewards use CPU pose transfer; test never updates bank; no explicit learned graspability/cost model; reverse-only fixed curriculum; already-near does not imply graspable")
        write(a.out/"summary.json",summary);print("RAL_DISCOVERY_SUMMARY",json.dumps(summary),flush=True)
    except KeyboardInterrupt:
        # Existing last completed checkpoint is safer than serializing a partially updated optimizer.
        print("RAL_DISCOVERY_INTERRUPTED",completed,flush=True)
    finally:verifier.close()
    return 0

if __name__=="__main__":raise SystemExit(main())
