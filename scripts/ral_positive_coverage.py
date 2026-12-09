#!/usr/bin/env python3
"""M1 empirical coverage audit for RAL GraspNet positive-only recovery.

Uses existing data; no physics, GPU, GraspNet inference, or training.
All stable starts are included regardless of grasp label. Labels only select
verified positive reference states and descriptive held-out positive subsets.
Coverage is relative to the independent observed test sample, not a claim
of exhaustive coverage of continuous pose space.
"""
import argparse
import json
from pathlib import Path
import hashlib
import numpy as np

def read(path):
    return json.loads(Path(path).read_text())

def dump(path,x):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)

def check_pose(x):
    if x.ndim!=2 or x.shape[1]!=7 or not np.isfinite(x).all():
        raise ValueError("invalid object pose array")
    if len(x) and not np.allclose(np.linalg.norm(x[:,3:],axis=1),1,atol=1e-4):
        raise ValueError("non-unit quaternion")

def distance(x,y):
    if not len(x) or not len(y):return None,None
    p=np.linalg.norm(x[:,None,:3]-y[None,:,:3],axis=2)
    r=np.degrees(2*np.arccos(np.clip(np.abs(x[:,3:]@y[:,3:].T),0,1)))
    return p,r

def coverage(x,ref,thresholds):
    p,r=distance(x,ref)
    if p is None:
        return dict(query_count=len(x),reference_count=len(ref),coverage=[None]*len(thresholds),
                    nearest_scaled_quantiles=None,per_query=None)
    d=np.sqrt((p/.025)**2+(r/20.)**2)
    ii=np.argmin(d,axis=1)
    j=np.arange(len(x))
    return dict(query_count=len(x),reference_count=len(ref),
        coverage=[float(np.mean(((p<=pt)&(r<=rt)).any(1))) for pt,rt in thresholds],
        nearest_scaled_quantiles=np.quantile(d.min(1),[0,.25,.5,.75,1]).tolist(),
        per_query=dict(distance=d[j,ii].tolist(),nearest_position_m=p[j,ii].tolist(),
                       nearest_rotation_deg=r[j,ii].tolist()))

def support_direction(x):
    # World upward direction expressed in the object body frame.
    # This is a continuous support-orientation descriptor, not a face ID.
    w,a,b,c=x[:,3:].T
    return np.stack((2*(a*c-w*b),2*(b*c+w*a),1-2*(a*a+b*b)),axis=1)

def support_cover(query,ref,angle):
    if not len(query) or not len(ref):return None
    a,b=support_direction(query),support_direction(ref)
    d=np.degrees(np.arccos(np.clip(a@b.T,-1,1)))
    return float(np.mean(d.min(1)<=angle))

def equal_budget(query,random,reverse,thresholds,seed,repeats):
    # Equal total count, sampling WITHOUT replacement within each pool.
    # Mixed uses 70% reverse plus 30% random, integer rounding. Coverage of
    # the same held-out sample is compared across source distributions.
    nmax=min(len(random),len(reverse))
    if not len(query) or nmax<2:return []
    rng=np.random.default_rng(seed);out=[]
    for n in sorted(set([min(nmax,k) for k in (4,8,16,32,64,nmax)])):
        if n<2:continue
        nr=max(1,min(n-1,round(.7*n)));ng=n-nr
        vals={k:[] for k in ("random","reverse","mixed")}
        for _ in range(repeats):
            aa=random[rng.choice(len(random),n,replace=False)]
            bb=reverse[rng.choice(len(reverse),n,replace=False)]
            cc=np.concatenate((random[rng.choice(len(random),ng,replace=False)],
                               reverse[rng.choice(len(reverse),nr,replace=False)]))
            for key,refs in (("random",aa),("reverse",bb),("mixed",cc)):
                vals[key].append(coverage(query,refs,thresholds)["coverage"])
        out.append(dict(budget=n,mixed_random=ng,mixed_reverse=nr,repeats=repeats,
                        coverage={k:dict(mean=np.mean(v,0).tolist(),std=np.std(v,0).tolist())
                                  for k,v in vals.items()}))
    return out

def analyze(name,train_positive,random,reverse,test,test_positive,thresholds,seed,repeats,meta):
    for arr in (train_positive,random,reverse,test,test_positive):check_pose(arr)
    refs=dict(random=random,reverse=reverse,mixed=np.concatenate((random,reverse)),
              positive=train_positive)
    result=dict(scene=name,**meta,
        counts=dict(positive=len(train_positive),random=len(random),reverse=len(reverse),
                    test=len(test),test_positive=len(test_positive)),
        thresholds=[dict(position_m=p,rotation_deg=r) for p,r in thresholds],
        test_coverage={k:coverage(test,v,thresholds) for k,v in refs.items()},
        support_direction_coverage={k:{str(a):support_cover(test,v,a) for a in (10,20,45)}
                                    for k,v in refs.items()},
        positive_reference_coverage_on_heldout_successes=coverage(test_positive,train_positive,thresholds),
        equal_budget=equal_budget(test,random,reverse,thresholds,seed,repeats))
    return result

def collect(path,thresholds,seed,repeats):
    with np.load(path,allow_pickle=False) as f:z={k:f[k] for k in f.files}
    q=z["object_pose"];phase=z["phase"];split=z["split"];label=z["labels"]
    if not len(q)==len(phase)==len(split)==len(label):raise RuntimeError("array length mismatch")
    if str(z["provider"].item())!="graspnet_topk_rgbd_physical_sr5_v1":
        raise RuntimeError("expected physical GraspNet dataset")
    train=split=="train";test=(split=="test")&(phase=="discover")
    return analyze(str(z["scene"].item()),q[train&(label==1)],
                   q[train&(phase=="discover")],q[train&(phase=="perturb")],
                   q[test],q[test&(label==1)],thresholds,seed,repeats,
                   dict(source="native_collected_stable_poses",
                        dataset_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        independent_test_source_ids=np.flatnonzero(test).tolist(),
                        reference_source_ids=np.flatnonzero(train&(label==1)).tolist()))

def frozen(path,dataset,thresholds,seed,repeats):
    with np.load(path,allow_pickle=False) as f:z={k:f[k] for k in f.files}
    with np.load(dataset,allow_pickle=False) as f:raw={k:f[k] for k in f.files}
    if str(z["signature"].item())!=str(raw["signature"].item()):raise RuntimeError("model mismatch")
    free=int(raw["free"]);test_ids=z["eval_source_id"].astype(int)
    ref_ids=z["ref_source_id"].astype(int)
    if not np.all((raw["split"][test_ids]=="test")&(raw["phase"][test_ids]=="discover")):
        raise RuntimeError("test leakage")
    if not np.all((raw["split"][ref_ids]=="train")&(raw["labels"][ref_ids]==1)):
        raise RuntimeError("reference leakage")
    def pose(k):return z[k][:,free:free+7].astype(float)
    # float32 reset states may round quaternion components; normalize to
    # compare rotations without artificial angular error.
    arr={k:pose(k) for k in ("refs","random","reverse","eval")}
    for v in arr.values():
        v[:,3:]/=np.linalg.norm(v[:,3:],axis=1,keepdims=True)
    all_test=(raw["split"]=="test")&(raw["phase"]=="discover")
    return analyze(str(z["scene"].item()),arr["refs"],arr["random"],arr["reverse"],
                   arr["eval"],arr["eval"][raw["labels"][test_ids]==1],
                   thresholds,seed,repeats,dict(source="frozen_gpu_near_reset_pool",
                        dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
                        pool_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        independent_test_source_ids=test_ids.tolist(),
                        reference_source_ids=ref_ids.tolist(),
                        original_test_count=int(all_test.sum()),
                        dropped_test_source_ids=sorted(set(np.flatnonzero(all_test))-set(test_ids))))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-root",type=Path,default=Path("outputs/ral_graspnet_dataset"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--frozen-pool",type=Path,default=None)
    p.add_argument("--dataset",type=Path,default=None)
    p.add_argument("--seed",type=int,default=3109)
    p.add_argument("--repeats",type=int,default=40)
    a=p.parse_args()
    if a.repeats<1:p.error("positive repeat count required")
    thresholds=[(.01,10.),(.025,20.),(.05,45.),(.10,90.)]
    if a.frozen_pool:
        if not a.dataset:p.error("--dataset is required for frozen audit")
        rows=[frozen(a.frozen_pool,a.dataset,thresholds,a.seed,a.repeats)]
    else:
        paths=sorted(a.dataset_root.glob("*/dataset.npz"))
        if not paths:raise RuntimeError("no datasets under "+str(a.dataset_root))
        rows=[collect(path,thresholds,a.seed+i,a.repeats) for i,path in enumerate(paths)]
    # Numpy int64 IDs from set operations must be converted before serialization.
    for r in rows:
        if "dropped_test_source_ids" in r:
            r["dropped_test_source_ids"]=[int(i) for i in r["dropped_test_source_ids"]]
    report=dict(protocol="empirical_state_coverage_v1",results=rows,
        limits="finite independent stable test states only; no exhaustive state-space or graspability claim; no symmetry quotient")
    dump(a.out,report)
    for r in rows:
        print("RAL_COVERAGE",json.dumps(dict(scene=r["scene"],source=r["source"],
            counts=r["counts"],coverage_at_25mm_20deg={k:v["coverage"][1] for k,v in r["test_coverage"].items()},
            positive_coverage_at_25mm_20deg=r["positive_reference_coverage_on_heldout_successes"]["coverage"][1],
            equal_budget=r["equal_budget"][-1] if r["equal_budget"] else None)),flush=True)
    return 0
if __name__=="__main__":
    raise SystemExit(main())
