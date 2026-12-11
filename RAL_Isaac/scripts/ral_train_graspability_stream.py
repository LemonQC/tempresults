#!/usr/bin/env python3
"""Concurrent dev learner; reads only committed rounds, never writes collector files.
Stable hash split by approximate pose bin, balanced labels within each object,
replay of accumulated data, warm-start checkpoint, and atomic status publication.
CPU by default to avoid GPU contention with Isaac/GraspNet.
"""
import argparse, hashlib, json, time, random
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from ral_train_graspability import DualPointNet, load_points, pose_bin, metrics, write

def read(p):
    try:return json.loads(p.read_text())
    except (OSError,ValueError):return None

def digest(key):
    return hashlib.sha256(json.dumps(key,separators=(",",":")).encode()).hexdigest()

def split_for(key,seed):
    return "val" if int(digest([seed,key])[:8],16)%5==0 else "train"

def scan(root,groups,cache):
    bins=defaultdict(list);raw=Counter();rounds=[]
    for i,_ in enumerate(groups):
        d=root/f"group_{i:02d}"
        count=0
        for f in sorted((d/"rounds").glob("round_*.json")):
            if f not in cache:
                obj=read(f)
                if not isinstance(obj,dict) or "states" not in obj:continue
                cache[f]=obj["states"]
            count+=1
            for r0 in cache[f]:
                label=r0.get("label");raw[label]+=1
                if label not in ("POSITIVE","HARD_BOUNDED"):continue
                trials=r0.get("trials",[])
                if label=="POSITIVE":
                    if not r0.get("physical_success") or not any(t.get("status")=="PHYSICAL_GRASP_SUCCESS" for t in trials):raise ValueError("Unverified positive: "+r0["state_id"])
                elif len(trials)<2 or len(trials)!=r0.get("eligible_count") or any(t.get("status") not in ("APPROACH_DISPLACED","NO_BILATERAL_CONTACT","LIFT_OR_HOLD_FAILED") for t in trials):
                    raise ValueError("Unverified hard state: "+r0["state_id"])
                r=dict(r0);r["views"]={k:str((d/v).resolve()) for k,v in r0.get("views",{}).items()}
                bins[pose_bin(r)].append(r)
        rounds.append(count)
    return bins,raw,rounds

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--additional-dataset",type=Path,action="append",default=[],help="Extra local or rsynced campaign shards")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--rounds",type=int,required=True,help="Planned rounds per group")
    p.add_argument("--points",type=int,default=512)
    p.add_argument("--epochs-per-update",type=int,default=10)
    p.add_argument("--min-per-class",type=int,default=8)
    p.add_argument("--min-new-labels",type=int,default=8)
    p.add_argument("--interval",type=float,default=20.)
    p.add_argument("--seed",type=int,default=173)
    p.add_argument("--device",default="cpu")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--once",action="store_true")
    a=p.parse_args()
    if min(a.rounds,a.points,a.epochs_per_update,a.min_new_labels,a.threads)<1 or a.min_per_class<4 or a.interval<1:raise ValueError("Invalid budget")
    root=a.dataset.resolve();a.out.mkdir(parents=True,exist_ok=True)
    cfg=read(root/"campaign_config.json")
    if not cfg:raise RuntimeError("Start campaign before learner; missing campaign_config.json")
    if cfg.get("archive_mode") not in ("labeled","full"):raise ValueError("Campaign must retain labeled observations")
    sources=[(root,cfg)]
    keys=("manifest_sha256","contract_sha256","top_k","min_hard_attempts","min_down","jaw_effort","width","height","grasp_input","candidate_policy","grasp_controller","robot_dynamics","graspnet_collision_thresh","settle_window_s","settle_timeout_s","settle_linear_mps","settle_angular_radps","settle_position_m","settle_angle_deg")
    for extra in a.additional_dataset:
        extra=extra.resolve();ec=read(extra/"campaign_config.json")
        if not ec:raise RuntimeError("Missing extra campaign_config.json: "+str(extra))
        if extra in [p for p,_ in sources]:raise ValueError("Duplicate dataset root")
        mismatch=[k for k in keys if ec.get(k)!=cfg.get(k)]
        if mismatch:raise ValueError("Incompatible additional campaign: "+str(mismatch))
        if ec.get("archive_mode") not in ("labeled","full"):raise ValueError("Additional shard must retain labeled observations")
        sources.append((extra,ec))
    seeds=[c["seed"]+i*1000003 for _,c in sources for i in range(len(c["groups"]))]
    if len(set(seeds))!=len(seeds):raise ValueError("Campaign group seed collision")
    groups=cfg["groups"];device=torch.device(a.device)
    torch.set_num_threads(a.threads);random.seed(a.seed);torch.manual_seed(a.seed)
    settings=dict(dataset=str(root),campaign_config_sha256=digest(cfg),points=a.points,seed=a.seed,
                  protocol="ral_stream_fixed_pose_bin_v1",input="dual segmented local XYZ",formal_ready=False)
    if a.additional_dataset:settings["additional_sources"]=[{"path":str(p),"config_sha256":digest(c)} for p,c in sources[1:]]
    ckpath=a.out/"latest.pt";round_cache={};point_cache={}
    model=DualPointNet().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    generation=0;trained={};last_seen=set()
    if ckpath.exists():
        # Checkpoint written only by this local learner.
        ck=torch.load(ckpath,map_location=device,weights_only=True)
        if ck["settings"]!=settings:raise ValueError("Checkpoint settings changed; select a new output directory")
        model.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"])
        generation=ck["generation"];trained=ck["trained_bins"];last_seen=set(ck["seen_bins"])
    while True:
        bins=defaultdict(list);raw=Counter();rounds=[]
        for source,sc in sources:
            b,counts,rr=scan(source,sc["groups"],round_cache)
            for key,records in b.items():bins[key].extend(records)
            raw.update(counts);rounds.extend(rr)
        finished=all(r>=a.rounds for r in rounds)
        valid={};items=defaultdict(lambda:defaultdict(lambda:defaultdict(list)));skipped=Counter()
        for key,rr in sorted(bins.items()):
            if len({r["label"] for r in rr})!=1:
                skipped["ambiguous_pose_bins"]+=1;continue
            b=digest(key);y=int(rr[0]["label"]=="POSITIVE");part=split_for(key,a.seed)
            for r in sorted(rr,key=lambda r:r["state_id"]):
                sid=r["state_id"]
                if sid not in point_cache:
                    try:point_cache[sid]=load_points(root,r,a.points,np.random.default_rng(int(digest([a.seed,sid])[:8],16)))
                    except (OSError,KeyError,ValueError):
                        skipped["invalid_observation"]+=1;continue
                valid[b]=y
                items[key[0]][part][y].append((b,sid,point_cache[sid],y))
                skipped["duplicate_pose_bins"]+=len(rr)-1
                break
        # A later conflicting label invalidates an earlier training bin.
        # Retrain from a fresh model rather than silently keeping its influence.
        reset=any(valid.get(b)!=y for b,y in trained.items())
        if reset:
            model=DualPointNet().to(device);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
            trained={};last_seen=set()
            ckpath.unlink(missing_ok=True)
        rng=np.random.default_rng(a.seed+generation)
        tr=[];va=[];counts={}
        for oid,d in sorted(items.items()):
            counts[oid]={part:{"hard":len(d[part][0]),"positive":len(d[part][1])} for part in ("train","val")}
            if min(len(d["train"][0]),len(d["train"][1]))<2:continue
            for part,dest in (("train",tr),("val",va)):
                k=min(len(d[part][0]),len(d[part][1]))
                for y in (0,1):
                    ix=rng.permutation(len(d[part][y]))[:k]
                    dest.extend(d[part][y][int(j)] for j in ix)
        nt=Counter(t[3] for t in tr);nv=Counter(t[3] for t in va)
        current=set(valid)
        added=len(current-last_seen)
        report=dict(status="WAITING_FOR_LABELS",formal_ready=False,generation=generation,
                    rounds=rounds,planned_rounds_per_group=a.rounds,collection_complete=finished,
                    raw_label_counts=dict(raw),unique_labeled_bins=len(valid),new_bins_since_update=added,
                    counts_by_object=counts,train_counts={str(y):nt[y] for y in (0,1)},
                    validation_counts={str(y):nv[y] for y in (0,1)},skipped=dict(skipped),
                    checkpoint_reset_due_to_conflict=reset,
                    split="fixed hash of approximate pose bin; same-object balanced validation, not novel-object test",
                    device=str(device),fatal_groups=[str(source/f"group_{i:02d}") for source,sc in sources for i in range(len(sc["groups"])) if (source/f"group_{i:02d}"/"fatal.json").exists()])
        gate=min(nt[0],nt[1])>=a.min_per_class and min(nv[0],nv[1])>=2
        if gate and (generation==0 or reset or added>=a.min_new_labels or (finished and added>0)):
            report["status"]="TRAINING";write(a.out/"stream_status.json",report)
            print("RAL_STREAM_TRAIN",json.dumps(report),flush=True)
            def tensors(seq):
                return torch.from_numpy(np.stack([t[2] for t in seq])),torch.tensor([t[3] for t in seq],dtype=torch.float32)
            train=tensors(tr);val=tensors(va)
            loader=DataLoader(TensorDataset(*train),batch_size=16,shuffle=True,num_workers=0)
            for epoch in range(a.epochs_per_update):
                model.train()
                for x,y in loader:
                    x=x.to(device);y=y.to(device)
                    opt.zero_grad(set_to_none=True)
                    loss=nn.functional.binary_cross_entropy_with_logits(model(x+torch.randn_like(x)*.002),y)
                    loss.backward();opt.step()
                if epoch==0 or epoch+1==a.epochs_per_update:
                    print("RAL_STREAM_EPOCH",json.dumps(dict(generation=generation+1,epoch=epoch+1,loss=float(loss.detach()))),flush=True)
            generation+=1
            trained.update({t[0]:t[3] for t in tr});last_seen=current
            result=dict(train=metrics(model,train,device),validation=metrics(model,val,device))
            report.update(status="UPDATE_COMPLETE",generation=generation,metrics=result)
            ck=dict(settings=settings,generation=generation,model=model.state_dict(),optimizer=opt.state_dict(),
                    trained_bins=trained,seen_bins=sorted(last_seen),metrics=result)
            tmp=a.out/"latest.tmp";torch.save(ck,tmp);tmp.replace(ckpath)
            write(a.out/f"update_{generation:04d}.json",dict(report,train_state_ids=[t[1] for t in tr],validation_state_ids=[t[1] for t in va]))
            print("RAL_STREAM_UPDATED",json.dumps(dict(generation=generation,metrics=result)),flush=True)
        elif gate:
            report["status"]="WAITING_FOR_NEW_LABELS"
        if finished:
            report["status"]="COLLECTION_FINISHED_WITH_MODEL" if ckpath.exists() else "COLLECTION_FINISHED_INSUFFICIENT_LABELS"
        write(a.out/"stream_status.json",report)
        print("RAL_STREAM_STATUS",json.dumps({k:v for k,v in report.items() if k not in ("counts_by_object","skipped")}),flush=True)
        if finished or a.once:break
        time.sleep(a.interval)
if __name__=="__main__":
    try:main()
    except KeyboardInterrupt:pass
