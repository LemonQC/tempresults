#!/usr/bin/env python3
"""Cross-check recorded direct grasp labels with the orientation proxy.
Read-only: no simulation, GPU, training, or new grasp evaluation.
Labels describe the bounded original GraspNet evaluator, not intrinsic impossibility.
"""
import argparse
import json
from pathlib import Path
import numpy as np

def read(p):return json.loads(Path(p).read_text())

def load(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}

def angles(q,refs,free):
    a=np.asarray(q[:,free+3:free+7],float)
    b=np.asarray(refs[:,free+3:free+7],float)
    a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
    b/=np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-12)
    return np.degrees(2*np.arccos(np.clip(np.abs(a@b.T).max(1),0,1)))

def counts(labels):
    return dict(success=int((labels==1).sum()),bounded_failure=int((labels==0).sum()),
                unknown=int((labels==-1).sum()),total=len(labels))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--update",type=int)
    p.add_argument("--out",type=Path)
    a=p.parse_args()
    z=load(a.dataset);pool=load(a.run/"frozen_pool.npz")
    if str(z["signature"].item())!=str(pool["signature"].item()) or str(z["scene"].item())!=str(pool["scene"].item()):
        raise RuntimeError("Dataset/pool identity mismatch")
    ids=pool["eval_source_id"].astype(int)
    if not np.all((z["split"][ids]=="test")&(z["phase"][ids]=="discover")):
        raise RuntimeError("Evaluation split mismatch")
    labs=z["labels"][ids]
    free=int(z["free"].item())
    d=angles(pool["eval"],pool["refs"],free)
    outside=d>15.
    result=dict(scene=str(z["scene"].item()),all_stable_independent_test=counts(z["labels"][(z["split"]=="test")&(z["phase"]=="discover")]),
                gpu_accepted_test=counts(labs),initial_frozen_bank=dict(refs=len(pool["refs"]),
                near_orientation=counts(labs[~outside]),outside_orientation=counts(labs[outside])),
                note="Near/outside are geometry proxies, not actual graspability. Direct labels come from the original independent collection; no post-manipulation physical result inferred.")
    dirs=sorted((p for p in (a.run/"reverse"/"checkpoints").glob("update_*") if p.is_dir() and p.name[7:].isdigit()),
                key=lambda p:int(p.name[7:]),reverse=True)
    for f in dirs:
        update=int(f.name[7:])
        if a.update is not None and update!=a.update:continue
        if not (f/"eval_summary.json").exists():continue
        r=read(f/"eval_summary.json")["results"]
        if len(r)!=len(ids) or not np.array_equal([int(x["eval_source_id"]) for x in r],ids):
            raise RuntimeError("Checkpoint evaluation ID mismatch")
        out=np.array([float(x["initial_distance"])>15./20. for x in r])
        recovered=np.array([bool(x["proxy_recovered"]) and not bool(x["invalid"]) for x in r])
        result["checkpoint"]=dict(update=update,near_orientation=counts(labs[~out]),outside_orientation=counts(labs[out]),
                                  proxy_recovered=counts(labs[recovered]),direct_failure_skipped_near=int(((labs==0)&~out).sum()),
                                  direct_failure_proxy_recovered=int(((labs==0)&recovered).sum()),
                                  already_direct_success_proxy_recovered=int(((labs==1)&recovered).sum()),
                                  actual_rescue="NOT_MEASURED")
        break
    if a.update is not None and "checkpoint" not in result:raise RuntimeError("Requested checkpoint not found")
    print(json.dumps(result,indent=2,allow_nan=False))
    if a.out:
        a.out.parent.mkdir(parents=True,exist_ok=True)
        tmp=a.out.with_suffix(".tmp");tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n");tmp.replace(a.out)
    return 0
if __name__=="__main__":raise SystemExit(main())
