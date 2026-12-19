#!/usr/bin/env python3
"""One bounded campaign: train frozen grasp rankers, collect matched action outcomes,
fit action selector, or evaluate the frozen selector on disjoint source lineages."""
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from torch import nn
from ral_fexec_offline_v9 import collect, roots, read, write
from ral_fexec_offline_ablation_v10 import Ablation
from ral_fexec_policy_v12 import action_score
from ral_export_fexec_pilot_v7 import classify

KEYS=("manifest_sha256","contract_sha256","grasp_controller_revision","cartesian_speed_scale","robot_dynamics","grasp_control_stride","jaw_effort","min_down","candidate_policy","graspnet_collision_thresh","checkpoint","top_k","grasp_budget","settle_window_s","settle_timeout_s","settle_linear_mps","settle_angular_radps","settle_position_m","settle_angle_deg","width","height")
ORDER=("gomp_seen_011","gomp_seen_004","gomp_seen_002","gomp_seen_005","gomp_seen_012","gomp_seen_000")

def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()

def lineage(s):
    return s.get("parent_state_id") or s["state_id"]

def source_states(v7,v8,cfg,excluded):
    pool=defaultdict(list);seen=set()
    for root in roots(v7,v8):
        c=read(root/"collection_config.json")
        if any(c.get(k)!=cfg.get(k) for k in KEYS):continue
        for f in sorted((root/"rounds").glob("round_*.json")):
            for s in read(f)["states"]:
                if s["state_id"] in seen or s.get("source")=="verified_reference":continue
                seen.add(s["state_id"])
                if lineage(s) in excluded or s["state_id"] in excluded or s.get("physical_success") is not False:continue
                label=s["label"]
                if label=="HARD_BOUNDED":priority=0
                elif label=="NO_ELIGIBLE_CANDIDATE":priority=1
                elif label=="UNKNOWN_EXECUTION_OR_BUDGET" and any(classify(t)[0]==0 for t in s.get("trials",[])):priority=2
                else:continue
                if len(s.get("pose_local",[]))!=7 or len(s.get("joint_pos",[]))!=8:continue
                # Prefer already archived geometry, but fresh observations will be required.
                obs=bool(s.get("views",{}).get("wrist"))
                pool[s["object_id"]].append((priority,not obs,s["state_id"],s))
    return {o:sorted(v,key=lambda x:x[:3]) for o,v in pool.items()}

def train_ranker(rows,oid,path):
    data=[r for r in rows if r["object"]!=oid]
    if len({r["y"] for r in data})!=2:raise ValueError("Insufficient held-out ranker data for "+oid)
    x=torch.from_numpy(np.stack([r["x"] for r in data]))
    w=torch.tensor([r["w"] for r in data],dtype=torch.float32)
    y=torch.tensor([r["y"] for r in data],dtype=torch.float32)
    z=torch.zeros(len(data))
    groups=defaultdict(list)
    for i,r in enumerate(data):groups[r["state"]].append(i)
    pairs=torch.tensor([(i,j) for g in groups.values() for i in g if data[i]["y"]==1 for j in g if data[j]["y"]==0],dtype=torch.long).reshape(-1,2)
    torch.manual_seed(91)
    net=Ablation("target")
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    lossfn=nn.BCEWithLogitsLoss(pos_weight=(y==0).sum()/(y==1).sum())
    for _ in range(40):
        for b in torch.randperm(len(data)).split(16):
            opt.zero_grad();loss=lossfn(net(x[b],w[b],z[b]),y[b])
            if len(pairs):
                i,j=pairs[torch.randint(len(pairs),(min(16,len(pairs)),))].T
                loss=loss+.5*nn.functional.softplus(-(net(x[i],w[i],z[i])-net(x[j],w[j],z[j]))).mean()
            loss.backward();opt.step()
    torch.save(net.state_dict(),path)
    return dict(excluded_object=oid,training_candidates=len(data),training_pairs=len(pairs),sha256=sha(path))

def fit_action(data):
    if len({r["outcome"] for r in data})!=2 or len({r["lineage"] for r in data})<2:return None
    x=np.asarray([r["feature"] for r in data],dtype=np.float32)
    mean=x.mean(0);scale=np.maximum(x.std(0),.001)
    z=torch.tensor((x-mean)/scale)
    y=torch.tensor([r["outcome"] for r in data],dtype=torch.float32)
    torch.manual_seed(91)
    net=nn.Linear(x.shape[1],1)
    opt=torch.optim.AdamW(net.parameters(),lr=.03,weight_decay=.05)
    for _ in range(160):
        opt.zero_grad();loss=nn.functional.binary_cross_entropy_with_logits(net(z).squeeze(1),y)+.05*net.weight.square().mean()
        loss.backward();opt.step()
    return dict(protocol="ral_fexec_action_value_v12",mean=mean.tolist(),scale=scale.tolist(),
        weight=net.weight.detach().reshape(-1).tolist(),bias=float(net.bias.detach()[0]),
        training_state_ids=sorted({r["state_id"] for r in data}),training_lineages=sorted({r["lineage"] for r in data}),
        training_objects=sorted({r["object"] for r in data}),
        note="Regularized exploratory budgeted-success score, not a calibrated probability or intrinsic graspability.")

def action_training(episodes,out,selected):
    data=[]
    for ep in episodes:
        for b in ep["branches"]:
            if b["name"]!="fexec_direct" and not b["name"].startswith("push_"):continue
            if b.get("feature") is None or b.get("budget_success") not in (0,1):continue
            data.append(dict(feature=b["feature"],outcome=b["budget_success"],branch=b["name"],
                state_id=ep["source_state_id"],lineage=ep["lineage"],object=ep["object_id"]))
    write(out/"action_training.json",data)
    positives=sum(r["outcome"] for r in data)
    push_success=sum(r["outcome"] for r in data if r["branch"].startswith("push_"))
    report=dict(examples=len(data),positive=positives,negative=len(data)-positives,
        successful_pushes=push_success,lineages=len({r["lineage"] for r in data}),heldout_observed_choice=[])
    # Do not fit an apparently useful push policy if no push actually succeeded.
    model=fit_action(data) if push_success else None
    if model is None:
        report["status"]="INSUFFICIENT_ACTION_EVIDENCE";return report
    model["attempted_state_ids"]=sorted({s["state_id"] for s in selected})
    model["attempted_lineages"]=sorted({lineage(s) for s in selected})
    write(out/"action_model.json",model)
    for group in model["training_lineages"]:
        tr=[r for r in data if r["lineage"]!=group];te=[r for r in data if r["lineage"]==group]
        m=fit_action(tr)
        if m is None or not any(r["outcome"] for r in tr if r["branch"].startswith("push_")):continue
        # Only actually measured branches are used here; this is not a rollout.
        by=defaultdict(list)
        for r in te:by[r["state_id"]].append(r)
        for sid,rr in by.items():
            best=max(rr,key=lambda r:action_score(m,r["feature"]))
            report["heldout_observed_choice"].append(dict(state_id=sid,choice=best["branch"],observed_success=best["outcome"],oracle_success=max(r["outcome"] for r in rr)))
    report["status"]="EXPLORATORY_MODEL_FITTED"
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--v7",type=Path,required=True);p.add_argument("--v8",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--max-parents",type=int,default=4)
    p.add_argument("--mode",choices=("collect","test"),default="collect")
    p.add_argument("--action-model",type=Path)
    a=p.parse_args()
    if not 1<=a.max_parents<=6 or (a.mode=="test" and not a.action_model):p.error("Invalid campaign budget or missing frozen action model")
    torch.set_num_threads(2)
    v7=a.v7.resolve();v8=a.v8.resolve();out=a.out.resolve()
    action_path=a.action_model.resolve() if a.action_model else None
    os.chdir(Path(__file__).resolve().parent.parent)
    cfg=read(v7/"collection_config.json")
    if cfg.get("grasp_controller_revision")!="joint_cartesian_path_v4_runtime_audit" or cfg.get("cartesian_speed_scale")!=.5 or cfg.get("top_k")!=10:
        raise ValueError("Unexpected frozen grasp protocol")
    manifest=Path("assets/gomp_manifest.json");contract=Path("assets/sr5_contract.json")
    if sha(manifest)!=cfg["manifest_sha256"] or sha(contract)!=cfg["contract_sha256"]:raise ValueError("Manifest or contract mismatch")
    assets_by_id={r["object_id"]:r for r in read(manifest)["objects"]}
    root=Path(os.environ.get("RAL_MUJOCO_ROOT",str(Path.home()/"cipan/lemon/RAL_MuJoCo")))
    assets=Path(os.environ.get("GOMP_ASSET_ROOT",str(root/"data/GOMP_USD")))
    urdf=Path(os.environ.get("ROBOT_URDF",str(root/"RobotSR5/source/assembled_portable.urdf")))
    gpy=Path(os.environ.get("GRASPNET_PYTHON",str(Path.home()/"miniconda3/envs/ral/bin/python")))
    groot=Path(os.environ.get("GRASPNET_ROOT",str(root/"third_party/graspnet-baseline")))
    ckpt=Path(cfg["checkpoint"])
    if not (urdf.is_file() and gpy.is_file() and groot.is_dir() and ckpt.is_file()):raise FileNotFoundError("Missing local SR5 or GraspNet dependency")
    blocked=set()
    if action_path:
        m=read(action_path)
        if m.get("protocol")!="ral_fexec_action_value_v12":raise ValueError("Wrong action model")
        blocked.update(m["training_lineages"]);blocked.update(m["training_state_ids"])
        blocked.update(m.get("attempted_lineages",[]));blocked.update(m.get("attempted_state_ids",[]))
    pool=source_states(v7,v8,cfg,blocked)
    selected=[]
    for oid in ORDER:
        if pool.get(oid):
            selected.append(pool[oid][0][3])
        if len(selected)>=a.max_parents:break
    if not selected:raise ValueError("No disjoint source states available")
    rows,excluded=collect(v7,v8)
    out.mkdir(parents=True,exist_ok=False)
    report=dict(protocol="ral_fexec_policy_campaign_v12",formal_ready=False,mode=a.mode,
        candidates=len(rows),excluded=dict(excluded),planned_parents=len(selected),attempt_budget=3,
        planned_branch_upper_bound=len(selected)*(6 if a.mode=="collect" else 4),
        selected=[dict(state_id=s["state_id"],object_id=s["object_id"],label=s["label"],lineage=lineage(s)) for s in selected],
        runs=[],episodes=[],status="RUNNING",
        note="One matched-state campaign. Baseline and learned direct branches share proposal geometry. Push branches use measured physics and a fresh proposal pass. Matched resets, not continuous rollouts. Test objects are GOMP seen; no unseen generalization claim.")
    write(out/"v12_summary.json",report)
    common=[sys.executable,"-u","scripts/ral_isaac_state_collect.py",
        "--robot-urdf",str(urdf),"--manifest",str(manifest),"--contract",str(contract),"--asset-root",str(assets),
        "--graspnet-python",str(gpy),"--graspnet-root",str(groot),"--graspnet-checkpoint",str(ckpt),
        "--grasp-controller","joint","--robot-dynamics","gomp","--cartesian-plan","--cartesian-speed-scale",str(cfg["cartesian_speed_scale"]),
        "--drop-mode","support","--reverse-per-positive","0","--archive-mode","labeled","--points-only","--retain-audit-observations",
        "--headless","--enable_cameras","--device","cuda:0","--exit-on-complete","--num-envs","6","--rounds","1"]
    for key in ("grasp_control_stride","jaw_effort","min_down","width","height","top_k","grasp_budget","min_hard_attempts","infer_batch_size","candidate_policy","graspnet_collision_thresh","settle_window_s","settle_timeout_s","settle_linear_mps","settle_angular_radps","settle_position_m","settle_angle_deg"):
        common+=["--"+key.replace("_","-"),str(cfg[key])]
    for j,s in enumerate(selected):
        oid=s["object_id"];asset=assets_by_id[oid]
        if sha(assets/asset["usd_relpath"])!=asset["source_sha256"] or s["asset_sha256"]!=asset["source_sha256"]:
            raise ValueError("Asset identity mismatch: "+oid)
        folder=out/oid;folder.mkdir()
        ranker=folder/"ranker.pt"
        info=train_ranker(rows,oid,ranker)
        spec=dict(protocol="ral_fexec_matched_policy_v12",mode=a.mode,object_id=oid,
            asset_sha256=asset["source_sha256"],manifest_sha256=cfg["manifest_sha256"],contract_sha256=cfg["contract_sha256"],
            ranker_path=str(ranker),ranker_sha256=info["sha256"],ranker_excluded_object=oid,attempt_budget=3,cases=[s])
        if a.mode=="test":
            spec.update(action_model_path=str(action_path),action_model_sha256=sha(action_path))
        sp=folder/"spec.json";write(sp,spec)
        sim=folder/"sim";sim.mkdir()
        cmd=common+["--objects",oid,"--seed",str(121001+1009*j+(0 if a.mode=="collect" else 100000)),"--out",str(sim),"--fexec-policy-spec",str(sp)]
        print("RAL_V12_START",oid,s["label"],sim,flush=True)
        with (folder/"run.log").open("w") as log:
            rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
        result=read(sim/"policy_episode_summary.json") if (sim/"policy_episode_summary.json").is_file() else {}
        valid=rc==0 and result.get("status")=="COMPLETE"
        report["runs"].append(dict(object_id=oid,returncode=rc,status=result.get("status","NO_RESULT"),ranker=info))
        if valid:report["episodes"].extend(result["episodes"])
        write(out/"v12_summary.json",report)
        print("RAL_V12_RESULT",oid,rc,result.get("status"),flush=True)
    if a.mode=="collect":report["action_training"]=action_training(report["episodes"],out,selected)
    else:
        result=defaultdict(Counter)
        for ep in report["episodes"]:
            by={b["name"]:b for b in ep["branches"]}
            if ep.get("learned_reuses_direct") and "fexec_direct" in by:by["learned"]=by["fexec_direct"]
            elif "learned_push" in by:by["learned"]=by["learned_push"]
            for name in ("graspnet_direct","fexec_direct","random_push","learned"):
                if name not in by or by[name].get("budget_success") not in (0,1):result[name]["unresolved"]+=1
                else:
                    result[name]["observed"]+=1;result[name]["success"]+=by[name]["budget_success"]
        report["method_counts"]={k:dict(v) for k,v in result.items()}
    report["status"]="COMPLETE" if len(report["episodes"])==len(selected) else "PARTIAL"
    write(out/"v12_summary.json",report)
    print("RAL_FEXEC_POLICY_V12_COMPLETE",json.dumps(dict(status=report["status"],parents=len(report["episodes"]),action_training=report.get("action_training",{}),method_counts=report.get("method_counts",{}))),flush=True)

if __name__=="__main__":main()
