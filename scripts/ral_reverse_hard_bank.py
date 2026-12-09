#!/usr/bin/env python3
"""Audit and filter an existing RAL reverse-start bank without regenerating pushes.

Keep physically verified goal states, and retain ONLY initial/eval states on which
the same bounded physical grasp evaluator fails. This is not a proof of global
ungraspability; it is a task-specific direct-grasp failure under a fixed budget.
Do not modify physics, source data, goal identity or goal/state correspondence.
Run in the same MuJoCo runtime used to generate the input bank.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np
from ral_reverse_bank import GoalAudit, pose_gap
from ral_sr5_v9_grasp_audit import dump, serial

def load_json(p):
    return json.loads(p.read_text())

def audit_scene(src, dst, cfg, args):
    dst.mkdir(parents=True,exist_ok=True)
    with np.load(src/"bank.npz",allow_pickle=False) as f:
        z={k:f[k].copy() for k in f.files}
    acfg=dict(cfg);acfg.update(strict_settle_only=True,push_distance=.09)
    a=GoalAudit(Path(str(z["scene"].item())),SimpleNamespace(**acfg))
    if a.signature!=str(z["signature"].item()):
        raise RuntimeError("Input bank runtime/model differs; regenerate under the existing GPU PYTHONPATH")
    pairs=z["goal_ids"]
    if len(pairs)!=len(z["reverse_pool"]):
        raise RuntimeError("reverse mapping length mismatch")
    for pool,states in (("goals","goal_states"),("random_pool","random_states"),
                        ("reverse_pool","reverse_states"),("eval_pool","eval_states")):
        if len(z[pool])!=len(z[states]):raise RuntimeError("state length mismatch "+pool)
    results={}
    failed={}
    verified=[]
    for pool,states in (("goals","goal_states"),("random_pool","random_states"),
                        ("reverse_pool","reverse_states"),("eval_pool","eval_states")):
        rows=[];bad=[]
        for i,state in enumerate(z[states]):
            folder=dst/"audit"/pool/f"state_{i:04d}"
            folder.mkdir(parents=True,exist_ok=True)
            a.restore(state)
            if not np.allclose(a.d.qpos,z[pool][i],rtol=0,atol=1e-8):
                raise RuntimeError("stored integration state/qpos mismatch "+pool+" "+str(i))
            try:
                r=a.evaluate_grasp(state,folder)
                status=r["status"]
                if r["label"]==1 and status=="SUCCESS":
                    label="DIRECT_SUCCESS"
                    if pool=="goals":verified.append(i)
                elif r["label"]==0 and status in ("NO_CANDIDATE","BOUNDED_EVALUATOR_FAILED"):
                    label="DIRECT_FAILED_BOUNDED"
                    if pool!="goals":bad.append(i)
                else:label="UNKNOWN"
                row=dict(index=i,label=label,status=status,executed=r["executed"],
                         available_candidates=r["available_candidates"])
            except Exception as exc:
                row=dict(index=i,label="UNKNOWN",status="ERROR",error=str(exc))
            if pool=="reverse_pool":
                row["goal_id"]=int(pairs[i])
                row["difficulty"]=float(z["reverse_difficulty"][i])
            rows.append(row)
            results[pool]=rows
            dump(dst/"audit.json",dict(scene=str(z["scene"].item()),results=results))
            print("RAL_HARD_AUDIT",json.dumps(dict(scene=str(z["scene"].item()),pool=pool,**row),default=serial),flush=True)
        failed[pool]=bad
    # Use only reverified goal IDs that have a genuinely hard reverse initial
    # state and at least one genuinely hard random state outside goal tolerance.
    free=int(z["free"])
    eligible=[]
    for g in verified:
        rr=[i for i in failed["random_pool"] if
            (lambda gap: gap[0]>cfg["pos_tol"] or gap[1]>cfg["rot_tol"])(pose_gap(z["random_pool"][i],z["goals"][g],free))]
        rv=[i for i in failed["reverse_pool"] if int(pairs[i])==g]
        if rr and rv:eligible.append(g)
    mapping={g:j for j,g in enumerate(eligible)}
    ri=[i for i in failed["reverse_pool"] if int(pairs[i]) in mapping]
    tr=failed["random_pool"];ev=failed["eval_pool"]
    if eligible:
        # Require at least one distinct goal per independent evaluation state.
        ev=[i for i in ev if any((lambda d:d[0]>cfg["pos_tol"] or d[1]>cfg["rot_tol"])(
            pose_gap(z["eval_pool"][i],z["goals"][g],free)) for g in eligible)]
    else:ev=[]
    idx=dict(goals=np.asarray(eligible,dtype=int),random_pool=np.asarray(tr,dtype=int),
             reverse_pool=np.asarray(ri,dtype=int),eval_pool=np.asarray(ev,dtype=int))
    result={k:v for k,v in z.items()}
    for pool,states in (("goals","goal_states"),("random_pool","random_states"),
                        ("reverse_pool","reverse_states"),("eval_pool","eval_states")):
        result[pool]=z[pool][idx[pool]]
        result[states]=z[states][idx[pool]]
        result["source_"+pool+"_indices"]=idx[pool]
    result["positions"]=result["random_pool"][:,free:free+3]
    result["goal_ids"]=np.asarray([mapping[int(pairs[i])] for i in ri],dtype=np.int64)
    result["reverse_difficulty"]=z["reverse_difficulty"][idx["reverse_pool"]]
    np.savez_compressed(dst/"bank.npz",**result)
    ready=bool(eligible and len(tr)>=args.min_train and len(ri)>=args.min_train and len(ev)>=args.min_eval)
    report=dict(scene=str(z["scene"].item()),signature=a.signature,
        source_bank=str(src/"bank.npz"),
        source_bank_sha256=hashlib.sha256((src/"bank.npz").read_bytes()).hexdigest(),
        provider="v10_geometry_physical_oracle_not_graspnet",
        direct_audit={k:dict(Counter(x["label"] for x in v)) for k,v in results.items()},
        goals=len(eligible),random_pool=len(tr),reverse_pool=len(ri),eval_pool=len(ev),
        source_goal_ids=eligible,eligible_goal_ids=list(range(len(eligible))),
        source_random_indices=tr,source_reverse_indices=ri,source_eval_indices=ev,
        status="READY_FOR_PILOT" if ready else "INSUFFICIENT_HARD_DATA")
    dump(dst/"summary.json",report)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank-root",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--min-train",type=int,default=4)
    p.add_argument("--min-eval",type=int,default=3)
    a=p.parse_args()
    if a.bank_root.resolve()==a.out.resolve():p.error("Do not overwrite the input bank")
    if min(a.min_train,a.min_eval)<1:p.error("positive minimum counts required")
    cfg=load_json(a.bank_root/"config.json")
    source=load_json(a.bank_root/"summary.json")
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/"summary.json").exists():p.error("Use a new output directory")
    dump(a.out/"config.json",cfg)
    rows=[]
    for s in source["scenes"]:
        if s["status"]!="READY_FOR_PILOT":
            rows.append(dict(scene=s["scene"],status="SOURCE_NOT_READY"));continue
        name=Path(s["scene"]).stem
        try:row=audit_scene(a.bank_root/name,a.out/name,cfg,a)
        except Exception as exc:
            import traceback;traceback.print_exc()
            row=dict(scene=s["scene"],status="ERROR",error=str(exc))
        rows.append(row)
        dump(a.out/"summary.json",dict(protocol="reverse_hard_bank_v1",config=cfg,scenes=rows))
        print("RAL_HARD_SCENE",json.dumps(row,default=serial),flush=True)
    return int(any(x["status"]=="ERROR" for x in rows))
if __name__=="__main__":
    raise SystemExit(main())
