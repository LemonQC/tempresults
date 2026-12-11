#!/usr/bin/env python3
"""Incremental development learner for the verified state bank + physical actions.

A/D state classifier and conditional action-outcome classifier are distinct.
Only accepted physical D transitions with a fresh A/D outcome train the action
model; random resets are never action examples. CPU avoids Isaac GPU contention.
The validation splits are development splits, not unseen-object tests.
"""
import argparse, hashlib, json, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from ral_train_graspability import DualPointNet, load_points, pose_bin, write

def read(path):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return None

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":")).encode()).hexdigest()

def partition(key,seed):
    return "val" if int(digest([seed,key])[:8],16)%5==0 else "train"

def verified(r):
    y=r.get("label")
    if y=="POSITIVE":
        return bool(r.get("physical_success")) and any(t.get("status")=="PHYSICAL_GRASP_SUCCESS" for t in r.get("trials",[]))
    if y=="HARD_BOUNDED":
        tr=r.get("trials",[])
        return len(tr)>=2 and len(tr)==r.get("eligible_count") and all(t.get("status") in ("APPROACH_DISPLACED","NO_BILATERAL_CONTACT","LIFT_OR_HOLD_FAILED") for t in tr)
    return False

class ActionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.point=nn.Sequential(nn.Linear(3,64),nn.ReLU(),nn.Linear(64,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU())
        self.action=nn.Sequential(nn.Linear(6,32),nn.ReLU(),nn.Linear(32,32),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(288,128),nn.ReLU(),nn.Dropout(.1),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1))
    def forward(self,x,a):
        return self.head(torch.cat((self.point(x).amax(2).flatten(1),self.action(a)),dim=1)).squeeze(-1)

def summarize(model,ds):
    model.eval()
    with torch.inference_mode():
        yy=[];pp=[];loss=[]
        for batch in DataLoader(ds,batch_size=64):
            y=batch[-1];pred=model(*batch[:-1])
            yy.extend(y.long().tolist());pp.extend((pred>=0).long().tolist())
            loss.extend(nn.functional.binary_cross_entropy_with_logits(pred,y,reduction="none").tolist())
    y=np.array(yy);p=np.array(pp)
    tp=int(((y==1)&(p==1)).sum());tn=int(((y==0)&(p==0)).sum())
    fp=int(((y==0)&(p==1)).sum());fn=int(((y==1)&(p==0)).sum())
    pos=tp/max(tp+fn,1);neg=tn/max(tn+fp,1)
    return dict(accuracy=float((y==p).mean()),balanced_accuracy=(pos+neg)/2,
                positive_recall=pos,hard_recall=neg,tp=tp,tn=tn,fp=fp,fn=fn,loss=float(np.mean(loss)))

class Learner:
    def __init__(self,kind,out,settings):
        self.kind=kind;self.out=out;self.settings=settings
        self.path=out/(kind+"_latest.pt")
        self.generation=0;self.seen={};self.model=None;self.opt=None
        self.reset()
        if self.path.exists():
            ck=torch.load(self.path,map_location="cpu",weights_only=True)
            if ck["settings"]!=settings:raise RuntimeError("Checkpoint settings mismatch: "+str(self.path))
            self.model.load_state_dict(ck["model"]);self.opt.load_state_dict(ck["optimizer"])
            self.generation=ck["generation"];self.seen=ck["seen"]
    def reset(self):
        self.model=DualPointNet() if self.kind=="state" else ActionNet()
        self.opt=torch.optim.AdamW(self.model.parameters(),lr=.001,weight_decay=.0001)
        self.seen={}
    def update(self,items,epochs,min_train,min_val,final):
        # items are keyed by immutable sample/bin id; validation key is frozen.
        invalid=any(k not in items or items[k]["y"]!=y for k,y in self.seen.items())
        if invalid:
            self.reset();self.path.unlink(missing_ok=True)
        # Only train on objects with BOTH labels in the training partition;
        # use all such examples, with equal total weight per object and class.
        groups=defaultdict(Counter)
        for r in items.values():
            if r["split"]=="train":groups[r["oid"]][r["y"]]+=1
        allowed={o for o,c in groups.items() if c[0]>0 and c[1]>0}
        tr=[r for r in items.values() if r["split"]=="train" and r["oid"] in allowed]
        va0=[r for r in items.values() if r["split"]=="val" and r["oid"] in allowed]
        vc=defaultdict(Counter)
        for r in va0:vc[r["oid"]][r["y"]]+=1
        va=[r for r in va0 if vc[r["oid"]][0]>0 and vc[r["oid"]][1]>0]
        ntr=Counter(r["y"] for r in tr);nva=Counter(r["y"] for r in va)
        status=dict(generation=self.generation,train_counts={str(y):ntr[y] for y in (0,1)},
                    validation_counts={str(y):nva[y] for y in (0,1)},matched_objects=sorted(allowed),
                    by_object={o:{str(y):c[y] for y in (0,1)} for o,c in groups.items()},
                    unique_examples=len(items),reset_due_to_conflict=invalid,formal_ready=False)
        if min(ntr[0],ntr[1])<min_train or min(nva[0],nva[1])<min_val:
            status["status"]="WAITING_FOR_MATCHED_LABELS";return status
        # No retraining when the eligible training set has not changed.
        current={r["id"]:r["y"] for r in tr}
        if self.seen==current and self.path.exists():
            status["status"]="NO_NEW_TRAINING_LABELS"
            old=read(self.out/(self.kind+"_metrics.json"))
            if old and "metrics" in old:status["metrics"]=old["metrics"]
            return status
        def tensors(seq):
            xx=torch.from_numpy(np.stack([r["x"] for r in seq])).float()
            yy=torch.tensor([r["y"] for r in seq],dtype=torch.float32)
            if self.kind=="state":return TensorDataset(xx,yy)
            aa=torch.from_numpy(np.stack([r["a"] for r in seq])).float()
            return TensorDataset(xx,aa,yy)
        td=tensors(tr);vd=tensors(va)
        w=torch.tensor([1./groups[r["oid"]][r["y"]] for r in tr],dtype=torch.float32)
        sampler=torch.utils.data.WeightedRandomSampler(w,len(tr),replacement=True)
        loader=DataLoader(td,batch_size=16,sampler=sampler)
        for ep in range(epochs):
            self.model.train()
            for batch in loader:
                x=batch[0]+torch.randn_like(batch[0])*.002
                pred=self.model(x,*batch[1:-1]);y=batch[-1]
                loss=nn.functional.binary_cross_entropy_with_logits(pred,y)
                self.opt.zero_grad(set_to_none=True);loss.backward();self.opt.step()
            if ep==0 or ep+1==epochs:
                print("RAL_EXP_EPOCH",self.kind,self.generation+1,ep+1,float(loss.detach()),flush=True)
        self.generation+=1;self.seen=current
        result=dict(train=summarize(self.model,td),validation=summarize(self.model,vd))
        ck=dict(settings=self.settings,kind=self.kind,generation=self.generation,
                seen=self.seen,model=self.model.state_dict(),optimizer=self.opt.state_dict(),metrics=result)
        tmp=self.path.with_suffix(".tmp");torch.save(ck,tmp);tmp.replace(self.path)
        status.update(status="UPDATE_COMPLETE",generation=self.generation,metrics=result)
        write(self.out/(self.kind+"_metrics.json"),status)
        write(self.out/f"{self.kind}_update_{self.generation:04d}.json",dict(status,
             train_ids=[r["id"] for r in tr],validation_ids=[r["id"] for r in va]))
        return status

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--experience",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--rounds",type=int,required=True)
    p.add_argument("--epochs-per-update",type=int,default=10)
    p.add_argument("--points",type=int,default=512)
    p.add_argument("--interval",type=float,default=10.)
    p.add_argument("--update-every",type=int,default=2)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--seed",type=int,default=173)
    p.add_argument("--stratified-state-split",action="store_true",help="Freeze balanced validation membership from the initial verified bank; new states use the original hash split")
    a=p.parse_args()
    if min(a.rounds,a.epochs_per_update,a.points,a.update_every,a.threads)<1 or a.interval<1:raise ValueError("Invalid budget")
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed)
    source=a.source.resolve();exp=a.experience.resolve()
    base=[]
    for fn in ("positive_bank.json","hard_state_bank.json"):
        base.extend((source,r) for r in json.loads((source/fn).read_text())["records"] if verified(r))
    cfg=json.loads((source/"campaign_config.json").read_text())
    fixed_split={}
    if a.stratified_state_split:
        by_bin=defaultdict(set)
        for _,r in base:by_bin[pose_bin(r)].add(r["label"])
        by_object=defaultdict(lambda:defaultdict(list))
        for b,labels in by_bin.items():
            if len(labels)==1:by_object[b[0]][next(iter(labels))].append(b)
        for oid,d in sorted(by_object.items()):
            pos=d["POSITIVE"];neg=d["HARD_BOUNDED"]
            # Reserve both classes only for objects with >=2 unique bins each.
            # Keep singleton minority examples in train; no evaluation claim for them.
            can_val=min(len(pos),len(neg))>=2
            for group in (pos,neg):
                order=sorted(group,key=lambda b:digest([a.seed,b]))
                count=min(len(order)-1,max(1,round(.2*len(order)))) if can_val else 0
                for j,b in enumerate(order):fixed_split[digest(b)]="val" if j<count else "train"
        write(a.out/"fixed_state_split.json",dict(protocol="initial_bank_stratified_v1",split=fixed_split,formal_ready=False))
    settings=dict(protocol="ral_exp_incremental_v2_stratified" if a.stratified_state_split else "ral_exp_incremental_v1",source=str(source),experience=str(exp),
                  campaign=digest(cfg),points=a.points,seed=a.seed,
                  coordinate_offset=[.56,0,0],coordinate_scale=.25)
    state= Learner("state",a.out,settings)
    action=Learner("action",a.out,settings)
    rounds_cache={};point_cache={};last=-1
    def points(root,r,key):
        if key not in point_cache:
            try:point_cache[key]=load_points(root,r,a.points,np.random.default_rng(int(digest([a.seed,key])[:8],16)))
            except (OSError,ValueError,KeyError):return None
        return point_cache[key]
    while True:
        files=sorted((exp/"rounds").glob("round_*.json"))
        for f in files:
            if f not in rounds_cache:
                d=read(f)
                if d is not None:rounds_cache[f]=d
        nr=len(rounds_cache);final=nr>=a.rounds
        if nr!=last and (last<0 or nr-last>=a.update_every or final):
            last=nr
            records=base+[(exp,r) for d in rounds_cache.values() for r in d["states"] if verified(r)]
            bins=defaultdict(list)
            for root,r in records:bins[pose_bin(r)].append((root,r))
            state_items={};action_items={};skipped=Counter()
            for b,rr in sorted(bins.items()):
                if len({r["label"] for _,r in rr})!=1:
                    skipped["conflicting_state_bin"]+=1;continue
                key=digest(b)
                for root,r in rr:
                    x=points(root,r,r["state_id"])
                    if x is None:skipped["invalid_state_view"]+=1;continue
                    state_items[key]=dict(id=key,oid=r["object_id"],x=x,y=int(r["label"]=="POSITIVE"),split=fixed_split.get(key,partition(b,a.seed)))
                    break
            outcomes=Counter()
            for d in rounds_cache.values():
                child={r["state_id"]:r for r in d["states"]}
                for tr in d["transitions"]:
                    if not tr.get("physical_transition") or tr.get("kind")!="physical_interaction" or tr.get("parent_label")!="HARD_BOUNDED":continue
                    outcomes["requested"]+=1
                    r=child.get(tr.get("child_state_id"))
                    if not tr.get("accepted") or r is None or not verified(r):continue
                    outcomes["verified"]+=1
                    y=int(r["label"]=="POSITIVE")
                    outcomes["recovered" if y else "remained_hard"]+=1
                    before=dict(views=tr.get("before_views",{}))
                    x=points(exp,before,"before:"+r["state_id"])
                    act=np.array(tr.get("action",[]),dtype=np.float32)
                    if x is None or act.shape!=(6,) or not np.isfinite(act).all():
                        skipped["invalid_action_example"]+=1;continue
                    key=r["state_id"]
                    # All actions from the same approximate parent pose go to one split.
                    b=pose_bin(dict(object_id=tr["object_id"],pose_local=tr["parent_pose_local"]))
                    act=(act.reshape(2,3)-np.array([.56,0,0],dtype=np.float32)).reshape(6)/.25
                    action_items[key]=dict(id=key,oid=tr["object_id"],x=x,a=act,y=y,split=partition(["physical_parent",b],a.seed))
            sr=state.update(state_items,a.epochs_per_update,8,2,final)
            sr["split_note"]="Initial bank per-object stratified, subsequent fixed pose-bin hash; development only" if a.stratified_state_split else "Fixed pose-bin hash; development only"
            ar=action.update(action_items,a.epochs_per_update,4,1,final)
            status=dict(status="COLLECTION_COMPLETE" if final else "COLLECTING_AND_TRAINING",
                        committed_rounds=nr,planned_rounds=a.rounds,physical_outcomes=dict(outcomes),
                        state=sr,action=ar,skipped=dict(skipped),formal_ready=False)
            write(a.out/"learning_summary.json",status)
            print("RAL_EXPERIENCE_LEARNING",json.dumps(status),flush=True)
        if final:break
        if (exp/"fatal.json").exists():
            print("Collector failed; inspect fatal.json",flush=True);return 2
        time.sleep(a.interval)
    return 0
if __name__=="__main__":
    try:raise SystemExit(main())
    except KeyboardInterrupt:pass
