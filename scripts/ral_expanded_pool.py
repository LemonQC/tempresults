#!/usr/bin/env python3
"""Expanded positive-only SR5 frozen pool preparation (no PPO or grasp labels for resets).

Reuse the original RecoveryTask physical gates, near reset and pose proxy.
Build in bounded batches, save atomic progress, stop if actual unique accepted
counts do not meet targets. Keep independently collected test states separate.
Run from project root.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from ral_positive_ppo import RecoveryTask, load_data, save_npz, read
from ral_graspability_collect import write_json
from ral_expanded_collect import unique_indices


def dedup_new(q, existing, free):
    """Only admit new SE(3) states (5mm/5deg), never duplicate to fill a pool."""
    if not len(q):return np.empty(0,dtype=int)
    both=np.concatenate((existing,q))
    # Existing rows are already unique; greedy comparison with all prior
    # accepted rows, not merely the last batch.
    xyz=both[:,free:free+3].astype(float)
    rot=both[:,free+3:free+7].astype(float)
    rot/=np.linalg.norm(rot,axis=1,keepdims=True).clip(1e-12)
    threshold=np.cos(np.radians(5.)/2)
    keep=list(range(len(existing)));out=[]
    for i in range(len(existing),len(both)):
        if keep and np.any((np.linalg.norm(xyz[keep]-xyz[i],axis=1)<.005)&
                           (np.abs(rot[keep]@rot[i])>threshold)):continue
        keep.append(i);out.append(i-len(existing))
    return np.asarray(out,dtype=int)


class OrientationPoolTask(RecoveryTask):
    def measure(self,q):
        f=self.free
        x=q[:,f+3:f+7];y=self.refs[:,f+3:f+7]
        x=x/x.norm(dim=1,keepdim=True).clamp_min(1e-8)
        y=y/y.norm(dim=1,keepdim=True).clamp_min(1e-8)
        r,idx=(2*torch.acos((x@y.T).abs().clamp(0,1))).min(1)
        p=(q[:,f:f+3]-self.refs[idx,f:f+3]).norm(dim=1)
        return r/self.rotation_tol,r<=np.radians(self.a.orientation_threshold),p,r

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--template",type=Path,default=Path("outputs/ral_positive_ppo_m3_seen_011/config.json"))
    p.add_argument("--envs",type=int,default=512)
    p.add_argument("--random-target",type=int,default=2000)
    p.add_argument("--reverse-target",type=int,default=4000)
    p.add_argument("--min-refs",type=int,default=300)
    p.add_argument("--min-eval",type=int,default=80)
    p.add_argument("--max-batches",type=int,default=100,help="Total generated batches per mode, can increase on resume")
    p.add_argument("--no-graph",action="store_true")
    p.add_argument("--orientation-only",action="store_true",help="Exclude initial poses using rotation only, not XYZ")
    p.add_argument("--orientation-threshold",type=float,default=15.)
    cli=p.parse_args()
    if min(cli.envs,cli.random_target,cli.reverse_target,cli.min_refs,cli.min_eval,cli.max_batches)<1:p.error("positive budgets required")
    cfg=read(cli.dataset.parent.parent/"config.json")
    summary=read(cli.dataset.parent/"expanded_summary.json")
    if not summary["discovery_done"]:raise RuntimeError("Complete collection first")
    z=load_data(cli.dataset)
    settings=dict(read(cli.template)["settings"],envs=cli.envs,minibatch=cli.envs,
        min_refs=cli.min_refs,min_pool=min(cli.random_target,cli.reverse_target),
        min_eval=cli.min_eval,extra_drops=0,no_graph=cli.no_graph)
    if cli.orientation_only:
        if not 0<cli.orientation_threshold<180:p.error("invalid orientation threshold")
        settings["orientation_threshold"]=cli.orientation_threshold
    a=SimpleNamespace(**settings)
    protocol="positive_orientation_pool_v1" if cli.orientation_only else "positive_set_recovery_v1"
    manifest=dict(protocol=protocol,dataset=str(cli.dataset.resolve()),
        dataset_sha256=hashlib.sha256(cli.dataset.read_bytes()).hexdigest(),
        collection_config=cfg,settings=settings,expanded_pool=dict(random_target=cli.random_target,
            reverse_target=cli.reverse_target,dedup_pos=.005,dedup_deg=5.,exclude_pos=a.pos_tol,
            exclude_deg=a.orientation_threshold if cli.orientation_only else a.rot_tol,seed=a.seed))
    if cli.orientation_only:manifest["expanded_pool"].update(exclude_pos=None,distance_metric="SO3_geodesic")
    cli.out.mkdir(parents=True,exist_ok=True)
    cp=cli.out/"config.json";partial=cli.out/"pool_progress.npz"
    if cp.exists() and read(cp)!=manifest:raise RuntimeError("Pool configuration changed; use a fresh directory")
    if not cp.exists():write_json(cp,manifest)
    if (cli.out/"pool_report.json").exists() and read(cli.out/"pool_report.json")["status"]=="READY":
        if not (cli.out/"frozen_pool.npz").exists():raise RuntimeError("Missing frozen pool")
        print("RAL_EXPANDED_POOL_ALREADY_READY",flush=True);return 0
    torch.manual_seed(a.seed);np.random.seed(a.seed)
    task=(OrientationPoolTask if cli.orientation_only else RecoveryTask)(a,z,cfg);e=task.e
    train=z["split"]=="train";test=(z["split"]=="test")&(z["phase"]=="discover")
    nq=z["qpos"].shape[1];empty=np.empty((0,nq),dtype=np.float32)
    empty_i=np.empty(0,dtype=int)
    if partial.exists():
        with np.load(partial,allow_pickle=False) as f:
            pools={k:f[k].copy() for k in f.files if k!="counters"}
            stats=json.loads(str(f["counters"].item()))
        task.refs=e.t(pools["refs"]);task.source_refs=pools["ref_source_id"]
    else:
        source=np.flatnonzero(train&(z["labels"]==1))
        keep,checks=task.gate(z["qpos"][source])
        source=source[keep]
        source=source[unique_indices(z["qpos"][source],task.free)]
        if len(source)<cli.min_refs:raise RuntimeError(f"Only {len(source)} GPU-stable unique references")
        task.source_refs=source;task.refs=e.t(z["qpos"][source])
        pools=dict(refs=task.refs.cpu().numpy(),ref_source_id=source,
                   random=empty.copy(),reverse=empty.copy(),
                   random_source_id=empty_i.copy(),reverse_source_id=empty_i.copy())
        ids=np.flatnonzero(test);ev=[];ei=[]
        for start in range(0,len(ids),cli.envs):
            sub=ids[start:start+cli.envs]
            q,ix,_=task.near(z["qpos"][sub]);ev.extend(q);ei.extend(sub[ix])
        pools["eval"]=np.asarray(ev,dtype=np.float32).reshape(-1,nq)
        pools["eval_source_id"]=np.asarray(ei,dtype=int)
        stats=dict(reference_source=int((train&(z["labels"]==1)).sum()),
            reference_gpu_accepted=len(keep),reference_unique=len(source),
            test_source=len(ids),test_accepted=len(ei),
            random=dict(batches=0,source_done=False,raw=0,settled=0,outside_proxy=0,near=0),
            reverse=dict(batches=0,source_done=True,raw=0,settled=0,outside_proxy=0,near=0))
        save_npz(partial,**pools,counters=np.array(json.dumps(stats)))
        print("RAL_EXPANDED_POOL_REFS",json.dumps({k:v for k,v in stats.items() if k not in ("random","reverse")}),flush=True)
    if len(pools["eval"])<cli.min_eval:
        raise RuntimeError(f"Only {len(pools['eval'])} independent GPU-feasible evaluation states")
    def commit():
        save_npz(partial,**pools,counters=np.array(json.dumps(stats)))
    @torch.no_grad()
    def add(mode,qs,ids,target):
        st=stats[mode]
        for start in range(0,len(qs),cli.envs):
            if len(pools[mode])>=target:break
            sub=qs[start:start+cli.envs];sid=ids[start:start+cli.envs]
            outside=(~task.measure(e.t(sub))[1]).cpu().numpy()
            sub=sub[outside];sid=sid[outside];st["outside_proxy"]+=len(sub)
            if not len(sub):continue
            # Keep all independent source states eligible regardless of label.
            j=dedup_new(sub,pools[mode],task.free)
            if not len(j):continue
            near,ni,_=task.near(sub[j]);sid=sid[j][ni];st["near"]+=len(near)
            if not len(near):continue
            # Recheck after near initialization and deduplicate accepted states.
            outside=(~task.measure(e.t(near))[1]).cpu().numpy()
            near=near[outside];sid=sid[outside]
            k=dedup_new(near,pools[mode],task.free)[:target-len(pools[mode])]
            pools[mode]=np.concatenate((pools[mode],near[k]))
            pools[mode+"_source_id"]=np.concatenate((pools[mode+"_source_id"],sid[k]))
    for mode,target in (("random",cli.random_target),("reverse",cli.reverse_target)):
        st=stats[mode]
        if not st["source_done"]:
            ids=np.flatnonzero(train&(z["phase"]=="discover"))
            add(mode,z["qpos"][ids],ids,target);st["source_done"]=True;commit()
        while len(pools[mode])<target and st["batches"]<cli.max_batches:
            j=st["batches"]
            seed=a.seed+(100000 if mode=="random" else 200000)+104729*j
            raw=(task.random_drops if mode=="random" else task.reverse_drops)(cli.envs,seed)
            settled=e.settle(raw) if len(raw) else empty
            st["raw"]+=len(raw);st["settled"]+=len(settled)
            add(mode,settled,np.full(len(settled),-1,dtype=int),target)
            st["batches"]+=1;commit()
            print("RAL_EXPANDED_POOL_PROGRESS",json.dumps(dict(mode=mode,accepted=len(pools[mode]),target=target,**st)),flush=True)
    ready=len(pools["random"])>=cli.random_target and len(pools["reverse"])>=cli.reverse_target
    for mode in ("random","reverse"):
        q=pools[mode]
        d=np.concatenate([task.measure(e.t(q[j:j+cli.envs]))[0].detach().cpu().numpy()
            for j in range(0,len(q),cli.envs)]) if len(q) else np.empty(0)
        order=np.argsort(d,kind="stable")
        pools[mode]=q[order];pools[mode+"_source_id"]=pools[mode+"_source_id"][order]
        pools[mode+"_difficulty"]=d[order]
    report=dict(status="READY" if ready else "INSUFFICIENT_SHARED_POOL",
        protocol=protocol,reference_count=len(pools["refs"]),
        reference_source_ids=pools["ref_source_id"].tolist(),
        pools={m:dict(accepted=len(pools[m]),target=t,**stats[m],
            difficulty_quantiles=np.quantile(pools[m+"_difficulty"],[0,.25,.5,.75,1]).tolist() if len(pools[m]) else [])
            for m,t in (("random",cli.random_target),("reverse",cli.reverse_target))},
        test=dict(source=stats["test_source"],accepted=len(pools["eval"]),source_ids=pools["eval_source_id"].tolist()),
        reference_stats={k:v for k,v in stats.items() if k not in ("random","reverse")},
        note=("Orientation-only reset exclusion; not a grasp-failure label. " if cli.orientation_only else "Original position+orientation proxy exclusion. ")+"No test states used for training. No reset labels used. Dedup within each pool, not across pools. Evaluation is development only.")
    if ready:
        save_npz(cli.out/"frozen_pool.npz",**pools,signature=z["signature"],scene=z["scene"])
    write_json(cli.out/"pool_report.json",report)
    print("RAL_EXPANDED_POOL_SUMMARY",json.dumps(report),flush=True)
    if not ready:
        print("Pool below target. Increase --max-batches with identical other arguments or inspect acceptance before changing criteria.",flush=True)
        return 2
    return 0


if __name__=="__main__":
    raise SystemExit(main())
