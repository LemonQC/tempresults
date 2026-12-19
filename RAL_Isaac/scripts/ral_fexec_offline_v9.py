#!/usr/bin/env python3
"""Offline candidate-conditioned point-cloud learning pilot. No simulator imports."""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
from ral_export_fexec_pilot_v7 import classify, candidate_geometry

def read(p): return json.loads(p.read_text())
def write(p,d): p.write_text(json.dumps(d,indent=2,allow_nan=False)+"\n")
def roots(v7,v8):
    yield v7
    yield from sorted(p.parent for p in v8.glob("search/*/collection_config.json"))
    yield from sorted(p.parent for p in v8.glob("reverse/*/*/collection_config.json"))

def sample(pc,n):
    return pc[np.linspace(0,len(pc)-1,n,dtype=int)]

def collect(v7,v8):
    base=read(v7/"collection_config.json")
    keys=("manifest_sha256","contract_sha256","grasp_controller_revision","cartesian_speed_scale","robot_dynamics","grasp_control_stride","jaw_effort","min_down","candidate_policy","graspnet_collision_thresh","checkpoint","top_k","grasp_budget","settle_window_s","settle_timeout_s","settle_linear_mps","settle_angular_radps","settle_position_m","settle_angle_deg","width","height")
    rows=[]; counts=Counter(); seen=set()
    for root in roots(v7,v8):
        cfg=read(root/"collection_config.json")
        if any(cfg.get(k)!=base.get(k) for k in keys):
            counts["incompatible_runs"]+=1; continue
        for file in sorted((root/"rounds").glob("round_*.json")):
            for s in read(file)["states"]:
                if s.get("source")=="verified_reference": continue
                sid=s["state_id"]
                if sid in seen: continue
                seen.add(sid)
                rel=s.get("views",{}).get("wrist")
                if not rel or not (root/rel).is_file():
                    counts["missing_observation_states"]+=1; continue
                try:
                    with np.load(root/rel,allow_pickle=False) as z:
                        target=z["target_points_local"].astype(np.float32)
                        scene=z["scene_points_local"].astype(np.float32)
                    if any(x.ndim!=2 or x.shape[1]!=3 or len(x)<128 or not np.isfinite(x).all() for x in (target,scene)):
                        raise ValueError("invalid points")
                except (ValueError,OSError,KeyError):
                    counts["invalid_observation_states"]+=1; continue
                for t in s.get("trials",[]):
                    y,reason=classify(t)
                    g=t.get("candidate") or {}
                    if y is None or not candidate_geometry(g):
                        counts["excluded_candidates"]+=1; continue
                    R=np.asarray(g["rotation"],dtype=np.float32)
                    p=np.asarray(g["tcp_local"],dtype=np.float32)
                    if not np.allclose(R.T@R,np.eye(3),atol=.01) or np.linalg.det(R)<.99:
                        counts["invalid_rotation"]+=1; continue
                    score=g.get("score")
                    if score is None or not np.isfinite(score):
                        counts["invalid_score"]+=1; continue
                    # Candidate-frame geometry, metric scale retained.
                    tp=sample((target-p)@R,256)*10
                    # Select nearest scene points to the grasp, not background at random.
                    sp=(scene-p)@R
                    sp=sp[np.argsort(np.linalg.norm(sp,axis=1))[:512]]
                    sp=sample(sp,256)*10
                    x=np.concatenate([np.column_stack([tp,np.ones(256)]),np.column_stack([sp,np.zeros(256)])]).astype(np.float32)
                    # Group descendants with the original parent; no sibling leakage.
                    group=s.get("parent_state_id") or sid
                    rows.append(dict(x=x,w=np.float32(g["width_m"]*10),score=float(score),y=y,object=s["object_id"],state=sid,group=group))
    return rows,counts

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(4,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU())
        self.head=nn.Sequential(nn.Linear(129,32),nn.ReLU(),nn.Linear(32,1))
    def forward(self,x,w):
        a=self.enc(x[:,:256]).amax(1)
        b=self.enc(x[:,256:]).amax(1)
        return self.head(torch.cat([a,b,w[:,None]],1)).squeeze(1)

def metrics(y,p):
    y=np.asarray(y); p=np.asarray(p)
    pos=p[y==1]; neg=p[y==0]
    auc=float(((pos[:,None]>neg).mean()+.5*(pos[:,None]==neg).mean())) if len(pos) and len(neg) else None
    return dict(n=len(y),positive=int(y.sum()),negative=int(len(y)-y.sum()),auroc=auc,
        balanced_accuracy=float(.5*((pos>=.5).mean()+(neg<.5).mean())) if len(pos) and len(neg) else None)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--v7",type=Path,required=True)
    p.add_argument("--v8",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2); torch.manual_seed(91)
    rows,excluded=collect(a.v7.resolve(),a.v8.resolve())
    a.out.mkdir(parents=True,exist_ok=False)
    coverage={o:dict(positive=sum(r["y"]==1 for r in rows if r["object"]==o),negative=sum(r["y"]==0 for r in rows if r["object"]==o),states=len({r["state"] for r in rows if r["object"]==o})) for o in sorted({r["object"] for r in rows})}
    report=dict(protocol="ral_fexec_offline_v9",formal_ready=False,simulation_runs=0,coverage=coverage,excluded=dict(excluded),folds=[],note="Exploratory leave-one-object-out; seen objects only. No post-action features. Unknowns excluded. Not a calibrated probability or proof of generalization.")
    if rows:
        x=torch.from_numpy(np.stack([r["x"] for r in rows]))
        w=torch.tensor([r["w"] for r in rows],dtype=torch.float32)
        y=torch.tensor([r["y"] for r in rows],dtype=torch.float32)
        for oid in coverage:
            tr=[i for i,r in enumerate(rows) if r["object"]!=oid]
            te=[i for i,r in enumerate(rows) if r["object"]==oid]
            if len(set(y[tr].tolist()))<2 or len(set(y[te].tolist()))<2:
                report["folds"].append(dict(object=oid,status="SKIPPED_SINGLE_CLASS"));continue
            torch.manual_seed(91)
            net=Net()
            opt=torch.optim.AdamW(net.parameters(),lr=.001)
            lossfn=nn.BCEWithLogitsLoss(pos_weight=(y[tr]==0).sum()/ (y[tr]==1).sum())
            for epoch in range(40):
                net.train()
                for batch in torch.tensor(tr)[torch.randperm(len(tr))].split(16):
                    opt.zero_grad();loss=lossfn(net(x[batch],w[batch]),y[batch]);loss.backward();opt.step()
            net.eval()
            with torch.no_grad(): pred=net(x[te],w[te]).sigmoid().numpy()
            raw=np.array([rows[i]["score"] for i in te])
            # GraspNet scores are rankings; do not assume probability calibration.
            baseline=metrics(y[te].numpy(),raw);baseline.pop("balanced_accuracy")
            report["folds"].append(dict(object=oid,status="COMPLETE",fexec=metrics(y[te].numpy(),pred),graspnet=baseline))
            torch.save(net.state_dict(),a.out/(oid+"_heldout.pt"))
    report["status"]="EXPLORATORY_COMPLETE" if any(f["status"]=="COMPLETE" for f in report["folds"]) else "INSUFFICIENT_CLASS_COVERAGE"
    write(a.out/"v9_summary.json",report)
    print("RAL_FEXEC_OFFLINE_V9_COMPLETE",json.dumps(report),flush=True)

if __name__=="__main__":main()
