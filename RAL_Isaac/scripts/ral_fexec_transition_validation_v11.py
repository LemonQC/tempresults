#!/usr/bin/env python3
"""Final offline pilot: ranking-aware Fexec and observed physical transition audit."""
import argparse, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from ral_fexec_offline_v9 import collect, metrics, roots, read, write, sample
from ral_fexec_offline_ablation_v10 import Ablation, rank_metrics
from ral_export_fexec_pilot_v7 import candidate_geometry

def proposals(root,s):
    rel=s.get("views",{}).get("wrist")
    if not rel or not (root/rel).is_file():return None,"MISSING_POINTS"
    # State IDs encode the batch, but the observation path is authoritative.
    folder=(root/rel).parent.parent
    f=folder/"eligible_candidates.json"
    if not f.is_file():return None,"MISSING_PROPOSAL_ARCHIVE"
    gs=read(f)["options"].get(str(s["env"]),[])
    if len(gs)!=s.get("eligible_count"):return None,"PROPOSAL_COUNT_MISMATCH"
    if not gs:return None,"NO_ELIGIBLE_CANDIDATE"
    try:
        with np.load(root/rel,allow_pickle=False) as z:
            target=z["target_points_local"].astype(np.float32)
            scene=z["scene_points_local"].astype(np.float32)
        if any(x.ndim!=2 or x.shape[1]!=3 or len(x)<128 or not np.isfinite(x).all() for x in (target,scene)):
            return None,"INVALID_POINTS"
        xs=[]; widths=[]; scores=[]
        for g in gs:
            if not candidate_geometry(g) or not np.isfinite(g["score"]):return None,"INVALID_CANDIDATE"
            R=np.asarray(g["rotation"],dtype=np.float32);p=np.asarray(g["tcp_local"],dtype=np.float32)
            if not np.allclose(R.T@R,np.eye(3),atol=.01) or np.linalg.det(R)<.99:return None,"INVALID_ROTATION"
            tp=sample((target-p)@R,256)*10
            sp=(scene-p)@R;sp=sample(sp[np.argsort(np.linalg.norm(sp,axis=1))[:512]],256)*10
            xs.append(np.concatenate([np.column_stack([tp,np.ones(256)]),np.column_stack([sp,np.zeros(256)])]).astype(np.float32))
            widths.append(g["width_m"]*10);scores.append(g["score"])
        return (torch.from_numpy(np.stack(xs)),torch.tensor(widths,dtype=torch.float32),torch.tensor(scores,dtype=torch.float32)),"OK"
    except (ValueError,KeyError,OSError,TypeError):return None,"INVALID_ARCHIVE"

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v7",type=Path,required=True);p.add_argument("--v8",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2)
    v7=a.v7.resolve();v8=a.v8.resolve()
    rows,excluded=collect(v7,v8)
    a.out.mkdir(parents=True,exist_ok=False)
    cfg=read(v7/"collection_config.json")
    report=dict(protocol="ral_fexec_transition_validation_v11",formal_ready=False,simulation_runs=0,
        candidate_count=len(rows),excluded=dict(excluded),folds=[],transitions=[],
        note="Exploratory seen-object holdout, not unseen evaluation. Ranking uses observed candidates only. Full eligible proposal maxima are uncalibrated policy scores, not graspability probabilities. No observed hard child is inferred from no proposal or unknown.")
    states={};transitions=[];incompatible=0
    keys=("manifest_sha256","contract_sha256","grasp_controller_revision","cartesian_speed_scale","robot_dynamics","grasp_control_stride","jaw_effort","min_down","candidate_policy","graspnet_collision_thresh","checkpoint","top_k","grasp_budget","settle_window_s","settle_timeout_s","settle_linear_mps","settle_angular_radps","settle_position_m","settle_angle_deg","width","height")
    for root in roots(v7,v8):
        c=read(root/"collection_config.json")
        if any(c.get(k)!=cfg.get(k) for k in keys):incompatible+=1;continue
        for f in sorted((root/"rounds").glob("round_*.json")):
            d=read(f)
            for s in d["states"]:
                if s.get("source")!="verified_reference":states.setdefault(s["state_id"],(root,s))
            transitions.extend(t for t in d.get("transitions",[]) if t.get("accepted") is True and t.get("physical_transition") is True)
    report["incompatible_transition_runs"]=incompatible
    report["accepted_transitions"]=len(transitions)
    report["observed_child_labels"]=dict(Counter(t.get("child_label") or "MISSING" for t in transitions))
    models={}
    if rows:
        x=torch.from_numpy(np.stack([r["x"] for r in rows]));w=torch.tensor([r["w"] for r in rows],dtype=torch.float32)
        y=torch.tensor([r["y"] for r in rows],dtype=torch.float32);sc=torch.tensor([r["score"] for r in rows],dtype=torch.float32)
        for oid in sorted({r["object"] for r in rows}):
            tr=[i for i,r in enumerate(rows) if r["object"]!=oid];te=[i for i,r in enumerate(rows) if r["object"]==oid]
            if len(set(y[tr].tolist()))<2:continue
            mean=sc[tr].mean();std=sc[tr].std(unbiased=False).clamp_min(1e-6);z=(sc-mean)/std
            groups=defaultdict(list)
            for i in tr:groups[rows[i]["state"]].append(i)
            pairs=[(i,j) for g in groups.values() for i in g if rows[i]["y"]==1 for j in g if rows[j]["y"]==0]
            # Fixed architecture chosen from v10: target-only geometry, with
            # within-state ranking loss. Fusion retained as a comparison.
            f=dict(object=oid,training_pairs=len(pairs),models={},graspnet_ranking=rank_metrics(rows,te,sc[te].numpy()))
            if len(set(y[te].tolist()))==2:
                b=metrics(y[te].numpy(),sc[te].numpy());b.pop("balanced_accuracy");f["graspnet"]=b
            for mode in ("target","fusion"):
                torch.manual_seed(91);net=Ablation(mode);opt=torch.optim.AdamW(net.parameters(),lr=.001)
                lossfn=nn.BCEWithLogitsLoss(pos_weight=(y[tr]==0).sum()/(y[tr]==1).sum())
                pt=torch.tensor(pairs,dtype=torch.long).reshape(-1,2)
                for epoch in range(40):
                    net.train()
                    for b in torch.tensor(tr)[torch.randperm(len(tr))].split(16):
                        opt.zero_grad();loss=lossfn(net(x[b],w[b],z[b]),y[b])
                        if len(pt):
                            pair=pt[torch.randint(len(pt),(min(16,len(pt)),))]
                            i,j=pair[:,0],pair[:,1]
                            loss=loss+.5*nn.functional.softplus(-(net(x[i],w[i],z[i])-net(x[j],w[j],z[j]))).mean()
                        loss.backward();opt.step()
                net.eval()
                with torch.no_grad():pred=net(x[te],w[te],z[te]).sigmoid().numpy()
                f["models"][mode]=dict(**metrics(y[te].numpy(),pred),ranking=rank_metrics(rows,te,pred))
                models[oid,mode]=(net,mean,std)
            report["folds"].append(f)
    for t in transitions:
        oid=t["object_id"];row={k:t.get(k) for k in ("object_id","parent_state_id","child_state_id","child_label","shift_m","rotation_rad","support_change_deg")}
        row["states"]={}
        for side in ("parent","child"):
            item=states.get(t.get(side+"_state_id"))
            if item is None:row["states"][side]=dict(status="MISSING_STATE");continue
            root,s=item
            data,status=proposals(root,s)
            part=dict(status=status,observed_label=s["label"],eligible_count=s.get("eligible_count"))
            if data is not None:
                xx,ww,ss=data;part["graspnet_max"]=float(ss.max());part["model_max"]={}
                for mode in ("target","fusion"):
                    if (oid,mode) not in models:continue
                    net,mu,sigma=models[oid,mode]
                    with torch.no_grad():part["model_max"][mode]=float(net(xx,ww,(ss-mu)/sigma).sigmoid().max())
            row["states"][side]=part
        pa=row["states"]["parent"];ch=row["states"]["child"]
        row["score_delta"]={m:ch["model_max"][m]-pa["model_max"][m] for m in ("target","fusion") if m in pa.get("model_max",{}) and m in ch.get("model_max",{})}
        report["transitions"].append(row)
    report["scored_transition_counts"]={m:sum(m in r["score_delta"] for r in report["transitions"]) for m in ("target","fusion")}
    report["status"]="COMPLETE" if report["folds"] else "INSUFFICIENT_DATA"
    write(a.out/"v11_summary.json",report)
    print("RAL_FEXEC_V11_COMPLETE",json.dumps(dict(status=report["status"],candidates=len(rows),transitions=len(transitions),scored=report["scored_transition_counts"])),flush=True)

if __name__=="__main__":main()
