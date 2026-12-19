#!/usr/bin/env python3
"""One offline comparison: candidate geometry, scene context, and GraspNet fusion."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from ral_fexec_offline_v9 import collect, metrics, write, Net

class Ablation(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode=mode
        self.enc=nn.Sequential(nn.Linear(4,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(66 if mode=="target" else 130,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x,w,score):
        a=self.enc(x[:,:256]).amax(1)
        if self.mode=="target":
            f=torch.cat([a,w[:,None],score[:,None]*0],1)
        else:
            b=self.enc(x[:,256:]).amax(1)
            f=torch.cat([a,b,w[:,None],score[:,None] if self.mode=="fusion" else score[:,None]*0],1)
        return self.head(f).squeeze(1)

def rank_metrics(rows,ids,p):
    groups={}
    for i,v in zip(ids,p):
        groups.setdefault(rows[i]["state"],[]).append((float(v),rows[i]["y"]))
    mixed=[g for g in groups.values() if len({y for _,y in g})==2]
    # Observed candidates only: execution stops after first success in source data.
    if not mixed:return dict(mixed_states=0,top1_success=None,within_state_auroc=None)
    top=[]; auc=[]
    for g in mixed:
        hi=max(v for v,y in g)
        top.append(np.mean([y for v,y in g if v==hi]))
        pos=np.array([v for v,y in g if y==1]);neg=np.array([v for v,y in g if y==0])
        auc.append((pos[:,None]>neg).mean()+.5*(pos[:,None]==neg).mean())
    return dict(mixed_states=len(mixed),top1_success=float(np.mean(top)),within_state_auroc=float(np.mean(auc)))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v7",type=Path,required=True)
    p.add_argument("--v8",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    rows,excluded=collect(a.v7.resolve(),a.v8.resolve())
    a.out.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="ral_fexec_offline_ablation_v10",formal_ready=False,simulation_runs=0,
        candidates=len(rows),excluded=dict(excluded),folds=[],
        note="Exploratory fixed-seed seen-object holdout. Candidate ranking uses only observed mixed-label states; success-censored candidate lists are not policy rollouts. No calibration or unseen evaluation.")
    if rows:
        x=torch.from_numpy(np.stack([r["x"] for r in rows]))
        w=torch.tensor([r["w"] for r in rows],dtype=torch.float32)
        y=torch.tensor([r["y"] for r in rows],dtype=torch.float32)
        score=torch.tensor([r["score"] for r in rows],dtype=torch.float32)
        for oid in sorted({r["object"] for r in rows}):
            tr=[i for i,r in enumerate(rows) if r["object"]!=oid]
            te=[i for i,r in enumerate(rows) if r["object"]==oid]
            if len(set(y[tr].tolist()))<2 or len(set(y[te].tolist()))<2:
                report["folds"].append(dict(object=oid,status="SKIPPED_SINGLE_CLASS"));continue
            raw=score[te].numpy()
            baseline=metrics(y[te].numpy(),raw);baseline.pop("balanced_accuracy")
            f=dict(object=oid,status="COMPLETE",graspnet=baseline,graspnet_ranking=rank_metrics(rows,te,raw),models={})
            # Train-fold-only score normalization, no test-label tuning.
            sc=(score-score[tr].mean())/score[tr].std(unbiased=False).clamp_min(1e-6)
            for mode in ("target","scene","fusion"):
                torch.manual_seed(91)
                net=Ablation(mode)
                opt=torch.optim.AdamW(net.parameters(),lr=.001)
                lossfn=nn.BCEWithLogitsLoss(pos_weight=(y[tr]==0).sum()/(y[tr]==1).sum())
                for epoch in range(40):
                    net.train()
                    for b in torch.tensor(tr)[torch.randperm(len(tr))].split(16):
                        opt.zero_grad();loss=lossfn(net(x[b],w[b],sc[b]),y[b]);loss.backward();opt.step()
                net.eval()
                with torch.no_grad():pred=net(x[te],w[te],sc[te]).sigmoid().numpy()
                f["models"][mode]=dict(**metrics(y[te].numpy(),pred),ranking=rank_metrics(rows,te,pred))
            report["folds"].append(f)
    done=[f for f in report["folds"] if f["status"]=="COMPLETE"]
    report["macro_auroc"]={k:float(np.mean([f["graspnet"]["auroc"] if k=="graspnet" else f["models"][k]["auroc"] for f in done])) for k in ("graspnet","target","scene","fusion")} if done else {}
    report["status"]="COMPLETE" if done else "INSUFFICIENT_CLASS_COVERAGE"
    write(a.out/"v10_summary.json",report)
    print("RAL_FEXEC_ABLATION_V10_COMPLETE",json.dumps(report),flush=True)

if __name__=="__main__":main()
