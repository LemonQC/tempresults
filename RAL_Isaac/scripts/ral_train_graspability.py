#!/usr/bin/env python3
"""Dev supervised graspability classifier. Uses only verified A/D labels.
Inputs: segmented camera point clouds in the common environment frame.
No simulator object pose, object ID, contact force, or grasp outcomes as inputs.
Object segmentation is privileged in this simulation dataset. A same-object
holdout is NOT a novel-object generalization test.
"""
import argparse, json, math, random
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

class DualPointNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.point=nn.Sequential(nn.Linear(3,64),nn.ReLU(),nn.Linear(64,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(256,128),nn.ReLU(),nn.Dropout(.15),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,1))
    def forward(self,x):
        f=self.point(x).amax(dim=2)
        return self.head(f.flatten(1)).squeeze(-1)

def read(path):
    return json.loads(path.read_text())

def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def load_points(root,rec,n,rng):
    cloud=[]
    for view in ("wrist","external"):
        name=rec.get("views",{}).get(view)
        if not name:raise ValueError("missing view index")
        with np.load(root/name,allow_pickle=False) as z:
            p=np.asarray(z["target_points_local"],dtype=np.float32)
        if p.ndim!=2 or p.shape[1]!=3:raise ValueError("invalid XYZ shape")
        p=p[np.isfinite(p).all(axis=1)]
        if len(p)<32:raise ValueError("too few points")
        ix=rng.choice(len(p),n,replace=len(p)<n)
        cloud.append(p[ix])
    # Fixed environment-relative scaling, preserve tabletop height and reach.
    return (np.stack(cloud)-np.array([.56,0,0],dtype=np.float32))/.25

def pose_bin(rec):
    p=np.asarray(rec["pose_local"],dtype=float)
    q=p[3:]
    q=q if q[np.argmax(np.abs(q))]>=0 else -q
    return (rec["object_id"],*np.rint(np.r_[p[:3]/.02,q/.087]).astype(int).tolist())

def metrics(model,data,device):
    x,y=data
    model.eval()
    with torch.inference_mode():
        logits=torch.cat([model(t.to(device)).cpu() for t in x.split(64)])
        pr=(logits>=0).long();truth=y.long()
        tp=int(((pr==1)&(truth==1)).sum());tn=int(((pr==0)&(truth==0)).sum())
        fp=int(((pr==1)&(truth==0)).sum());fn=int(((pr==0)&(truth==1)).sum())
        tpr=tp/max(1,tp+fn);tnr=tn/max(1,tn+fp)
        return dict(accuracy=(tp+tn)/len(y),balanced_accuracy=(tpr+tnr)/2,positive_recall=tpr,hard_recall=tnr,
                    tp=tp,tn=tn,fp=fp,fn=fn,loss=float(nn.functional.binary_cross_entropy_with_logits(logits,y)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--epochs",type=int,default=60)
    p.add_argument("--points",type=int,default=512)
    p.add_argument("--seed",type=int,default=173)
    p.add_argument("--min-per-class",type=int,default=12)
    p.add_argument("--device",default="cuda:0")
    a=p.parse_args()
    if min(a.epochs,a.points,a.min_per_class)<1 or a.min_per_class<8:raise ValueError("Invalid training budget")
    a.out.mkdir(parents=True,exist_ok=True)
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    rng=np.random.default_rng(a.seed)
    root=a.dataset.resolve()
    records=[]
    for fn,label in (("positive_bank.json","POSITIVE"),("hard_state_bank.json","HARD_BOUNDED")):
        for r in read(root/fn)["records"]:
            if r["label"]!=label:raise ValueError("Index label mismatch")
            if label=="POSITIVE" and not r.get("physical_success"):raise ValueError("Unverified positive")
            if label=="HARD_BOUNDED":
                t=r.get("trials",[])
                if len(t)<2 or any(x["status"] not in ("APPROACH_DISPLACED","NO_BILATERAL_CONTACT","LIFT_OR_HOLD_FAILED") for x in t):
                    raise ValueError("Unverified hard state")
            records.append(r)
    bins=defaultdict(list)
    for r in records:bins[pose_bin(r)].append(r)
    skipped=Counter();items=defaultdict(lambda:defaultdict(list))
    for b,rr in sorted(bins.items()):
        if len({r["label"] for r in rr})!=1:
            skipped["ambiguous_pose_bins"]+=1;continue
        for r in rr:
            try:x=load_points(root,r,a.points,rng)
            except (OSError,KeyError,ValueError) as e:
                skipped["missing_or_invalid_observation"]+=1;continue
            y=int(r["label"]=="POSITIVE")
            items[r["object_id"]][y].append((r["state_id"],x,y))
            skipped["duplicate_pose_bins"]+=len(rr)-1
            break
    train=[];val=[];counts={}
    for oid,d in sorted(items.items()):
        counts[oid]={"hard":len(d[0]),"positive":len(d[1])}
        k=min(len(d[0]),len(d[1]))
        if k<4:continue
        # Equal A/D counts for every object, to prevent object-class shortcut.
        nv=max(1,round(k*.2))
        for y in (0,1):
            ix=rng.permutation(len(d[y]))[:k]
            val.extend(d[y][i] for i in ix[:nv])
            train.extend(d[y][i] for i in ix[nv:])
    nt=Counter(t[2] for t in train);nv=Counter(t[2] for t in val)
    report=dict(status="DATA_GATE",formal_ready=False,input="dual segmented point clouds; environment-local XYZ only",
                split="matched-object balanced, approximately pose-bin-disjoint validation; not unseen-object evaluation",
                source=str(root),raw_label_counts=dict(Counter(r["label"] for r in records)),
                counts_by_object=counts,skipped=dict(skipped),train_counts={str(k):nt[k] for k in (0,1)},
                validation_counts={str(k):nv[k] for k in (0,1)},min_train_per_class=a.min_per_class)
    if min(nt[0],nt[1])<a.min_per_class or min(nv[0],nv[1])<3:
        report["status"]="INSUFFICIENT_MATCHED_LABELS"
        write(a.out/"training_summary.json",report);print(json.dumps(report),flush=True);return 0
    write(a.out/"split.json",dict(train=[{"state_id":t[0],"label":t[2]} for t in train],validation=[{"state_id":t[0],"label":t[2]} for t in val]))
    def tensors(seq):
        return torch.from_numpy(np.stack([t[1] for t in seq])),torch.tensor([t[2] for t in seq],dtype=torch.float32)
    tr=tensors(train);va=tensors(val)
    device=torch.device(a.device)
    model=DualPointNet().to(device)
    loader=DataLoader(TensorDataset(*tr),batch_size=32,shuffle=True,num_workers=0)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    history=[];best=-1.;best_loss=float("inf")
    for epoch in range(a.epochs):
        model.train()
        for x,y in loader:
            x=x.to(device);y=y.to(device)
            # Small independent point perturbations; no label-changing pose augmentation.
            x=x+torch.randn_like(x)*.002
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.binary_cross_entropy_with_logits(model(x),y)
            loss.backward();opt.step()
        m=metrics(model,va,device)
        tm=metrics(model,tr,device)
        row=dict(epoch=epoch+1,train=tm,validation=m);history.append(row)
        score=m["balanced_accuracy"]
        if score>best or (score==best and m["loss"]<best_loss):
            best=score;best_loss=m["loss"]
            torch.save(dict(model=model.state_dict(),points=a.points,epoch=epoch+1,
                            metrics=m,coordinate_offset=[.56,0,0],coordinate_scale=.25,
                            input="wrist,external",formal_ready=False),a.out/"best.pt")
            report["best"]=row
        if epoch==0 or (epoch+1)%10==0:print("RAL_GRASPABILITY_EPOCH",json.dumps(row),flush=True)
    report.update(status="DEV_TRAINING_COMPLETE",parameters=sum(p.numel() for p in model.parameters()),epochs=a.epochs,history=history)
    write(a.out/"training_summary.json",report)
    print("RAL_GRASPABILITY_COMPLETE",json.dumps({k:v for k,v in report.items() if k!="history"}),flush=True)
    return 0
if __name__=="__main__":raise SystemExit(main())
