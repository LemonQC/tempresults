#!/usr/bin/env python3
"""Grouped multi-object PPO pilot: independent MJWarp models, ONE learned policy.
One PPO update aggregates rollouts from every training object, with equal
worlds/steps per object. Privileged local mesh points are teacher inputs, not
camera observations. Keep each object's success bank and physical verifier
separate. Unseen objects use separate support sets, never policy training.
"""
import argparse
from collections import deque
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import shutil
from types import SimpleNamespace
import time
import numpy as np
import torch
from torch import nn
from ral_dynamic_orientation import DiscoveryTask, Verifier, add_refs, expand_resets, evaluate_frozen, read, write
from ral_positive_ppo import ActorCritic, load_data, save_npz
from ral_multi_prepare import paths, inspect_scene, validate_full_manifest

POINTS=128
PROTOCOL="multi_object_orientation_teacher_v1"
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def shape_points(support):
    """Deterministic farthest-point selection from native object-local geometry.
    Preserve metric scale; no object ID, no orientation or target label in points.
    Vertices/support points are not a surface-area-uniform RGB-D point cloud.
    """
    x=np.asarray(support,dtype=np.float32)
    if x.ndim!=2 or x.shape[1]!=3 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Invalid object support geometry")
    x=np.unique(x,axis=0)
    center=(x.min(0)+x.max(0))*.5
    x=x-center
    j=int(np.argmax(np.linalg.norm(x,axis=1)));ids=[]
    distance=np.full(len(x),np.inf)
    for _ in range(min(POINTS,len(x))):
        ids.append(j);distance=np.minimum(distance,((x-x[j])**2).sum(1))
        distance[ids]=-1;j=int(distance.argmax())
    ids=(ids*((POINTS+len(ids)-1)//len(ids)))[:POINTS]
    return x[ids]/.10

class ShapeTask(DiscoveryTask):
    def __init__(self,a,z,cfg):
        super().__init__(a,z,cfg)
        self.shape=self.e.t(shape_points(z["support"])).reshape(1,-1)
    def obs(self):
        return torch.cat((super().obs(),self.shape.expand(self.n,-1)),1)

class ShapePolicy(ActorCritic):
    def __init__(self,state_dim):
        super().__init__(state_dim+64)
        self.state_dim=state_dim
        self.point_encoder=nn.Sequential(nn.Linear(3,32),nn.ReLU(),nn.Linear(32,64),
                                         nn.ReLU(),nn.Linear(64,64))
    def encode(self,x):
        p=x[:,self.state_dim:].reshape(-1,POINTS,3)
        return torch.cat((x[:,:self.state_dim],self.point_encoder(p).amax(1)),1)
    def distribution(self,x):return super().distribution(self.encode(x))
    def value(self,x):return super().value(self.encode(x))

def init_task(cli,manifest,obj):
    d,ds,pooldir=paths(cli.data,obj)
    meta=read(pooldir/"config.json")
    if read(pooldir/"pool_report.json")["status"]!="READY" or meta["dataset_sha256"]!=sha(ds):
        raise RuntimeError("Pool is incomplete or dataset changed: "+obj["object_id"])
    if inspect_scene(Path(obj["scene"]))["geometry_sha256"]!=obj["geometry_sha256"]:
        raise RuntimeError("Geometry differs: "+obj["object_id"])
    z=load_data(ds)
    if str(z["scene"].item())!=obj["scene"]:raise RuntimeError("Dataset scene mismatch")
    cfg=dict(meta["collection_config"])
    cfg.update(graspnet_root=str(Path(cli.graspnet_root).resolve()),
               graspnet_checkpoint=str(Path(cli.graspnet_checkpoint).resolve()))
    if sha(cfg["graspnet_checkpoint"])!=cfg["graspnet"]["checkpoint_sha256"]:
        raise RuntimeError("GraspNet checkpoint differs")
    settings=dict(meta["settings"])
    settings.update(envs=cli.envs_per_object,minibatch=cli.minibatch,device="cuda:0",
                    seed=obj["collection_seed"],known_pos=.005,known_rot=15.,shape_weight=.35,
                    known_bonus=3.,actual_bonus=10.,step_cost=.01,motion_cost=.005,
                    contact_bonus=0.,proxy_bonus=0.,reverse_fraction=1.,max_refs=cli.max_refs_per_object,
                    max_reverse=cli.max_reverse_per_object,new_drops=cli.new_drops,
                    worker_timeout=cli.worker_timeout,worker_recycle=20,
                    reward_version=PROTOCOL)
    a=SimpleNamespace(**settings)
    with np.load(pooldir/"frozen_pool.npz",allow_pickle=False) as f:pool={k:f[k].copy() for k in f.files}
    if str(pool["signature"].item())!=str(z["signature"].item()) or str(pool["scene"].item())!=obj["scene"]:
        raise RuntimeError("Pool signature or scene differs")
    ix=pool["ref_source_id"];ev=pool["eval_source_id"]
    if not np.all((z["split"][ix]=="train")&(z["labels"][ix]==1)) or not np.all(z["split"][ev]=="test"):
        raise RuntimeError("Reference/evaluation split leakage")
    task=ShapeTask(a,z,cfg);task.install(pool)
    task.original_refs=len(task.refs);task.new_for_resets=[]
    task.mode="reverse";task.level=0
    task.refresh_reverse()
    return dict(obj=obj,task=task,z=z,cfg=cfg,pool=pool,
                identity=dict(dataset_sha256=sha(ds),pool_sha256=sha(pooldir/"frozen_pool.npz"),
                              geometry_sha256=obj["geometry_sha256"],model_signature=str(z["signature"].item())))

def restore_task(g,state):
    t=g["task"]
    t.refs=t.e.t(state["refs"]);t.reverse=t.e.t(state["reverse"]);t.random=t.e.t(state["random"])
    t.original_refs=int(state["original_refs"])
    t.new_for_resets=list(state["pending"].numpy())
    t.refresh_reverse()

def task_state(g):
    t=g["task"]
    return dict(refs=t.refs.detach().cpu(),reverse=t.reverse.detach().cpu(),random=t.random.detach().cpu(),
                original_refs=t.original_refs,pending=torch.as_tensor(np.asarray(t.new_for_resets)))

def atomic_ckpt(path,payload):
    tmp=path.with_suffix(".tmp.pt");torch.save(payload,tmp);tmp.replace(path)

def warmstart(net,path):
    old=torch.load(path,map_location="cpu",weights_only=True)
    state=old["model"]
    w=state["actor.0.weight"]
    if w.shape[1]!=net.state_dim:raise RuntimeError("Single-object actor input mismatch")
    with torch.no_grad():
        net.actor[0].weight.zero_();net.actor[0].weight[:,:net.state_dim].copy_(w)
    rest={k:v for k,v in state.items() if (k.startswith("actor.") and k!="actor.0.weight") or k=="logstd"}
    net.load_state_dict(rest,strict=False)
    # New shape channel initially contributes exactly zero; critic is new.

def train(cli,manifest):
    objects=[x for x in manifest["objects"] if x["split"]=="train"]
    if len(objects)<2:raise RuntimeError("Shared training requires multiple objects")
    if len(objects)!=manifest["train_objects"]:raise RuntimeError("Training manifest mismatch")
    missing=[]
    for obj in objects:
        _,ds,pooldir=paths(cli.data,obj)
        report=pooldir/"pool_report.json"
        if not ds.is_file() or not report.is_file() or read(report).get("status")!="READY":missing.append(obj["object_id"])
    if missing:raise RuntimeError("Full training corpus is not ready; no object silently removed: "+", ".join(missing))
    out=cli.out;rev=out/"reverse";ckpt=rev/"policy.pt"
    signature=dict(protocol=PROTOCOL,manifest_sha256=sha(cli.data/"manifest.json"),
                   train_objects=[x["object_id"] for x in objects],envs_per_object=cli.envs_per_object,
                   steps=cli.steps,epochs=cli.epochs,minibatch=cli.minibatch,lr=cli.lr,
                   stage1_updates=cli.stage1_updates,stage2_updates=cli.stage2_updates,
                   seed=cli.seed,points=POINTS,verify_every=cli.verify_every,verify_count=cli.verify_count,
                   max_refs_per_object=cli.max_refs_per_object,max_reverse_per_object=cli.max_reverse_per_object,
                   max_checks_per_object=cli.max_checks_per_object,new_drops=cli.new_drops,eval_every=cli.eval_every,expand_every=cli.expand_every,
                   min_eligible=cli.min_eligible,machine=cli.machine)
    if cli.resume:
        if not ckpt.exists():raise RuntimeError("No committed multi-object checkpoint")
        resume=torch.load(ckpt,map_location="cpu",weights_only=True)
        if resume["signature"]!=signature:raise RuntimeError("Resume experiment differs")
        if cli.warmstart:raise RuntimeError("Do not use warmstart with resume")
    else:
        if out.exists():raise RuntimeError("Output exists; use --resume if a committed checkpoint exists")
        resume=None
    torch.manual_seed(cli.seed);np.random.seed(cli.seed)
    groups=[]
    for obj in objects:
        g=init_task(cli,manifest,obj);groups.append(g)
        print("RAL_MULTI_GROUP",obj["object_id"],"refs",len(g["task"].refs),"eligible",len(g["task"].eligible),flush=True)
    identities={g["obj"]["object_id"]:g["identity"] for g in groups}
    if resume is not None:
        if resume["identities"]!=identities:raise RuntimeError("Prepared data changed")
        for g in groups:restore_task(g,resume["groups"][g["obj"]["object_id"]])
    preflight=[dict(object_id=g["obj"]["object_id"],eligible=len(g["task"].eligible),
                    refs=len(g["task"].refs),reverse=len(g["task"].reverse),
                    eval=len(g["task"].eval_q)) for g in groups]
    if any(x["eligible"]<cli.min_eligible for x in preflight):
        print("RAL_MULTI_INSUFFICIENT",json.dumps(preflight),flush=True)
        raise RuntimeError("One or more objects lack outside-orientation tasks; do not silently drop them")
    state_dim=groups[0]["task"].obs().shape[1]-POINTS*3
    if any(g["task"].obs().shape[1]!=state_dim+POINTS*3 for g in groups):
        raise RuntimeError("Robot observation dimensions differ")
    net=ShapePolicy(state_dim).cuda()
    opt=torch.optim.Adam(net.parameters(),lr=cli.lr,eps=1e-5)
    history=[];evals=[];start=0;elapsed=0.;verifications={}
    if resume is not None:
        net.load_state_dict(resume["model"]);opt.load_state_dict(resume["optimizer"])
        history=list(resume["history"]);evals=list(resume["evaluations"]);start=int(resume["update"])
        elapsed=float(resume["elapsed_s"]);verifications=resume["verification"]
        if len(history)!=start or start>=cli.updates:raise RuntimeError("Checkpoint already complete or invalid update")
    elif cli.warmstart:warmstart(net,cli.warmstart)
    rev.mkdir(parents=True,exist_ok=True)
    write(out/"config.json",dict(signature,identities=identities,updates=cli.updates,
                              shape_input="privileged object-local support vertices, 128 FPS points",
                              policy="one shared PointNet actor/critic; equal per-object rollout budget",
                              calibration_only_unseen=[x["object_id"] for x in manifest["objects"] if x["split"]=="unseen"]))
    write(out/"orientation_preflight.json",preflight)
    def level_at(u):return 0 if u<=cli.stage1_updates else 1 if u<=cli.stage2_updates else 2
    for g in groups:
        oid=g["obj"]["object_id"];t=g["task"]
        folder=out/"objects"/oid;folder.mkdir(parents=True,exist_ok=True)
        rows=verifications.get(oid,[])
        # A crash can leave uncommitted verification artifacts. Archive them
        # without touching rows represented by the checkpoint.
        for p in (folder/"verified").glob("check_*"):
            if p.is_dir() and p.name[6:].isdigit() and int(p.name[6:])>=len(rows):
                dest=folder/"uncommitted"/str(time.time_ns())/p.name
                dest.parent.mkdir(parents=True);shutil.move(str(p),str(dest))
        v=Verifier(t.a,g["z"],g["cfg"],folder);v.rows=list(rows)
        for i in range(max(0,len(rows)-512),len(rows)):
            p=folder/"verified"/f"check_{i:05d}"/"candidate_qpos.npy"
            if p.exists():v.checked.append(np.load(p,allow_pickle=False))
        g.update(folder=folder,verifier=v,running=torch.zeros(t.n,device=t.device),recent=deque(maxlen=100))
        t.level=level_at(start+1);t.rng=np.random.default_rng(t.a.seed+109+start);t.restart(t.all)
    def exports():
        write(rev/"training_history.json",history);write(rev/"checkpoint_evaluations.json",evals)
        write(out/"verification_history.json",[dict(r,object_id=g["obj"]["object_id"]) for g in groups for r in g["verifier"].rows])
    started=time.time()
    def commit(u):
        elapsed_now=elapsed+time.time()-started
        payload=dict(signature=signature,identities=identities,state_dim=state_dim,
                     update=u,elapsed_s=elapsed_now,model=net.state_dict(),optimizer=opt.state_dict(),
                     groups={g["obj"]["object_id"]:task_state(g) for g in groups},
                     history=history,evaluations=evals,
                     verification={g["obj"]["object_id"]:g["verifier"].rows for g in groups})
        atomic_ckpt(ckpt,payload);exports()
    exports()
    if resume is None:commit(0)
    total_worlds=sum(g["task"].n for g in groups);rolling=deque(maxlen=10);completed=start
    try:
        for update in range(start+1,cli.updates+1):
            if cli.deadline is not None and time.time()>=cli.deadline:break
            tick=time.time();chunks=[];metrics=[]
            if any(len(g["task"].eligible)<cli.min_eligible for g in groups):
                print("RAL_MULTI_ORIENTATION_POOL_COVERED",flush=True);break
            verify_idx=((update//cli.verify_every)-1)%len(groups) if update%cli.verify_every==0 else -1
            for gi,g in enumerate(groups):
                t=g["task"];v=g["verifier"];level=level_at(update)
                if t.level!=level:
                    t.level=level;t.restart(t.all);g["running"].zero_()
                X=[];Z=[];L=[];V=[];R=[];D=[]
                ep=touch=badn=known=actual=checks=prox=0
                for step in range(cli.steps):
                    with torch.no_grad():
                        x=t.obs();z,u,lp,val=net.sample(x)
                        r,done,succ,bad,_=t.step(u,t.all)
                        known+=int(succ.sum());prox+=int(t.proxy_event.sum())
                        if gi==verify_idx and step==cli.steps-1 and len(v.rows)<cli.max_checks_per_object:
                            inds=(t.event_ready&~bad&~succ).nonzero().flatten().cpu().numpy()
                            try:
                                for world,q in v.diverse(t,inds,min(cli.verify_count,cli.max_checks_per_object-len(v.rows))):
                                    t.checked[world]=True
                                    rec=v.verify(q,update,world,"multi_training_stable_nonproxy")
                                    checks+=1
                                    if rec["grasp_success"] is True:
                                        r[world]+=t.a.actual_bonus;done[world]=True;succ[world]=True;actual+=1
                            finally:v.close()
                        ep+=int(done.sum());touch+=int((done&t.touch).sum());badn+=int(bad.sum())
                        g["running"]+=r;g["recent"].extend(g["running"][done].tolist());g["running"].masked_fill_(done,0.)
                        X.append(x);Z.append(z);L.append(lp);V.append(val);R.append(r);D.append(done)
                        t.restart(done)
                with torch.no_grad():
                    last=net.value(t.obs());adv=torch.zeros_like(last);A=[]
                    for j in reversed(range(cli.steps)):
                        cont=(~D[j]).float();nv=last if j==cli.steps-1 else V[j+1]
                        adv=R[j]+.99*nv*cont-V[j]+.99*.95*cont*adv;A.append(adv)
                    A=torch.stack(A[::-1]);returns=(A+torch.stack(V)).flatten()
                    chunks.append((torch.cat(X),torch.cat(Z),torch.cat(L),returns,A.flatten()))
                metrics.append(dict(object_id=g["obj"]["object_id"],episodes=ep,episodes_touched=touch,invalid=badn,
                                    proxy_recovered=known,proxy_neighborhood_events=prox,actual_grasp_success=actual,
                                    actual_grasp_checks=checks,mean_episode_reward=float(np.mean(g["recent"])) if g["recent"] else None))
            # All groups used identical pre-update weights; one pooled PPO optimization.
            x,z,lp,ret,adv=[torch.cat([c[k] for c in chunks]) for k in range(5)]
            adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8);losses=[]
            for _ in range(cli.epochs):
                for ids in torch.randperm(len(x),device=x.device).split(cli.minibatch):
                    dist=net.distribution(x[ids]);new=net.logp(dist,z[ids]);ratio=(new-lp[ids]).clamp(-20,20).exp()
                    actor=-torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids]).mean()
                    critic=.5*(net.value(x[ids])-ret[ids]).square().mean()
                    loss=actor+.5*critic-.002*dist.entropy().sum(-1).mean()
                    opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),.5);opt.step()
                    losses.append(float(loss.detach()))
            for g,row in zip(groups,metrics):
                t=g["task"];added=add_refs(t,g["verifier"],g["folder"])
                expanded=expand_resets(t,g["folder"],update) if update%cli.expand_every==0 else 0
                if (added or expanded) and len(t.eligible)>=cli.min_eligible:
                    t.restart(t.all);g["running"].zero_()
                row.update(new_references=added,bank_size=len(t.refs),reverse_pool=len(t.reverse),eligible_reverse_pool=len(t.eligible))
            rolling.append(time.time()-tick)
            sumkeys=("episodes","episodes_touched","invalid","proxy_recovered","proxy_neighborhood_events",
                     "actual_grasp_success","actual_grasp_checks","new_references","bank_size","reverse_pool","eligible_reverse_pool")
            means=[r["mean_episode_reward"] for r in metrics if r["mean_episode_reward"] is not None]
            rates=[r["proxy_recovered"]/r["episodes"] for r in metrics if r["episodes"]]
            row=dict(mode="reverse",update=update-1,transitions=update*total_worlds*cli.steps,
                     envs=total_worlds,minibatch=cli.minibatch,curriculum_level=level_at(update),
                     machine=cli.machine,reward_version=PROTOCOL,elapsed_s=elapsed+time.time()-started,
                     rolling_steps_per_second=total_worlds*cli.steps/max(1e-6,float(np.mean(rolling))),
                     overall_training_progress=update/cli.updates,
                     eta_both_training_s=(cli.updates-update)*float(np.mean(rolling)),
                     mean_loss=float(np.mean(losses)),mean_episode_reward=float(np.mean(means)) if means else None,
                     macro_proxy_rate=float(np.mean(rates)) if rates else None,per_object=metrics,
                     **{k:sum(r[k] for r in metrics) for k in sumkeys})
            history.append(row)
            if update%cli.eval_every==0:
                # Development evaluations only; unseen identities are not loaded here.
                per=[]
                for g in groups:
                    t=g["task"];folder=rev/"checkpoints"/f"update_{update:05d}"/g["obj"]["object_id"]
                    # Prior uncommitted evaluation is replaced only after archiving.
                    if folder.exists():
                        dest=out/"uncommitted_eval"/str(time.time_ns())/folder.name
                        dest.parent.mkdir(parents=True);shutil.move(str(folder),str(dest))
                    rep=evaluate_frozen(t,net,folder)
                    per.append(dict(object_id=g["obj"]["object_id"],**{k:v for k,v in rep.items() if k!="results"}))
                    if len(t.eligible)>=cli.min_eligible:t.restart(t.all);g["running"].zero_()
                n=sum(r["recovery_eligible"] for r in per);s=sum(r["eligible_proxy_recovered"] for r in per)
                keys=("episodes","proxy_recovered","touched","invalid","effective_motion","initial_orientation_near")
                item=dict(update=update,transitions=row["transitions"],bank_size=row["bank_size"],
                          recovery_eligible=n,eligible_proxy_recovered=s,eligible_proxy_rate=s/n if n else None,
                          mean_initial_distance=float(np.mean([r["mean_initial_distance"] for r in per])),
                          mean_final_distance=float(np.mean([r["mean_final_distance"] for r in per])),
                          per_object=per,**{k:sum(r[k] for r in per) for k in keys})
                evals.append(item);print("RAL_MULTI_EVAL",json.dumps(item),flush=True)
            # Commit complete actor/optimizer, per-object banks, and metrics together.
            commit(update);completed=update
            if update%cli.eval_every==0:
                p=rev/"checkpoints"/f"update_{update:05d}"/"policy.pt"
                shutil.copy2(ckpt,p)
            print("RAL_MULTI_PPO",json.dumps(row),flush=True)
    except KeyboardInterrupt:
        print("RAL_MULTI_INTERRUPTED",completed,flush=True)
    finally:
        for g in groups:g["verifier"].close()
    write(out/"summary.json",dict(protocol=PROTOCOL,updates=completed,objects=len(groups),
                                 transitions=completed*total_worlds*cli.steps,complete=completed==cli.updates,
                                 limitations="Teacher uses mesh/pose and per-object positive banks; proxy not actual grasp rescue; no continuous grasp or real-robot claim."))
    return 0

def evaluate_unseen(cli,manifest):
    if not cli.checkpoint:raise RuntimeError("--checkpoint required for unseen evaluation")
    ck=torch.load(cli.checkpoint,map_location="cpu",weights_only=True)
    if ck["signature"]["protocol"]!=PROTOCOL or ck["signature"]["manifest_sha256"]!=sha(cli.data/"manifest.json"):
        raise RuntimeError("Checkpoint/manifest mismatch")
    net=ShapePolicy(int(ck["state_dim"])).cuda();net.load_state_dict(ck["model"]);net.eval()
    cli.out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for obj in manifest["objects"]:
        if obj["split"]!="unseen":continue
        if obj["object_id"] in ck["signature"]["train_objects"]:raise RuntimeError("Object identity leakage")
        g=init_task(cli,manifest,obj);t=g["task"]
        rep=evaluate_frozen(t,net,cli.out/obj["object_id"])
        rows.append(dict(object_id=obj["object_id"],**{k:v for k,v in rep.items() if k!="results"}))
        del g,t
    n=sum(r["recovery_eligible"] for r in rows);s=sum(r["eligible_proxy_recovered"] for r in rows)
    write(cli.out/"summary.json",dict(protocol="unseen_object_with_calibration_v1",checkpoint=str(cli.checkpoint),
                                     checkpoint_update=ck["update"],objects=len(rows),eligible=n,recovered=s,rate=s/n if n else None,
                                     per_object=rows,limitation="No policy updates on unseen objects; object-specific verified support positives supplied. Not zero-shot and not actual grasp rescue."))
    return 0

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--gomp-usd",type=Path,default=Path("data/GOMP_USD"))
    p.add_argument("--allow-pilot",action="store_true",help="Explicitly permit an old non-formal pilot manifest")
    p.add_argument("--machine",required=True,choices=("4090","3090"))
    p.add_argument("--envs-per-object",type=int,default=64);p.add_argument("--steps",type=int,default=32)
    p.add_argument("--updates",type=int,default=500);p.add_argument("--minibatch",type=int,default=1024)
    p.add_argument("--epochs",type=int,default=4);p.add_argument("--lr",type=float,default=.0003)
    p.add_argument("--stage1-updates",type=int,default=100);p.add_argument("--stage2-updates",type=int,default=250)
    p.add_argument("--eval-every",type=int,default=25);p.add_argument("--verify-every",type=int,default=10)
    p.add_argument("--verify-count",type=int,default=2);p.add_argument("--max-checks-per-object",type=int,default=80)
    p.add_argument("--max-refs-per-object",type=int,default=256);p.add_argument("--max-reverse-per-object",type=int,default=1024)
    p.add_argument("--new-drops",type=int,default=16);p.add_argument("--expand-every",type=int,default=25)
    p.add_argument("--min-eligible",type=int,default=8);p.add_argument("--worker-timeout",type=float,default=240.)
    p.add_argument("--seed",type=int,default=31);p.add_argument("--warmstart",type=Path)
    p.add_argument("--resume",action="store_true");p.add_argument("--until");p.add_argument("--eval-unseen",action="store_true")
    p.add_argument("--checkpoint",type=Path);p.add_argument("--graspnet-root",default="third_party/graspnet-baseline")
    p.add_argument("--graspnet-checkpoint",default="third_party/graspnet-baseline/checkpoint-rs.tar")
    cli=p.parse_args()
    if not torch.cuda.is_available() or cli.machine not in torch.cuda.get_device_name(0):raise RuntimeError("GPU mismatch")
    if min(cli.envs_per_object,cli.steps,cli.updates,cli.minibatch,cli.epochs,cli.eval_every,cli.verify_every,
           cli.verify_count,cli.max_checks_per_object,cli.min_eligible,cli.expand_every,cli.max_refs_per_object,
           cli.max_reverse_per_object,cli.new_drops)<1:p.error("positive budgets required")
    if not 0<cli.stage1_updates<cli.stage2_updates:p.error("invalid curriculum")
    cli.deadline=None
    if cli.until:
        dt=datetime.fromisoformat(cli.until)
        if dt.tzinfo is None:p.error("deadline requires UTC offset")
        cli.deadline=dt.timestamp()
    manifest=read(cli.data/"manifest.json")
    if manifest["protocol"]!="ral_multi_manifest_v1":raise RuntimeError("invalid manifest")
    validate_full_manifest(manifest,cli.gomp_usd,cli.allow_pilot)
    return evaluate_unseen(cli,manifest) if cli.eval_unseen else train(cli,manifest)
if __name__=="__main__":raise SystemExit(main())
