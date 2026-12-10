#!/usr/bin/env python3
"""Independent expanded GraspNet state collection for SR5, with atomic resume.

Reuses the existing physical evaluator. The journal is authoritative; dataset.npz
and samples.json are derived exports. No PPO, no negative classifier.
Run from repository root. --limit is a per-invocation smoke/resume budget.
"""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from ral_graspability_collect import Collector, write_json, read_json
from ral_graspnet_physical import GraspNetProvider
from ral_sr5_v9_grasp_audit import serial


def unique_indices(q, free, pos=.005, deg=5.):
    """Greedy SE(3) dedup after settling; antipodal quaternion invariant."""
    q=np.asarray(q)
    if not len(q):
        return np.empty(0,dtype=int)
    xyz=q[:,free:free+3].astype(float)
    rot=q[:,free+3:free+7].astype(float)
    rot/=np.linalg.norm(rot,axis=1,keepdims=True).clip(1e-12)
    threshold=np.cos(np.radians(deg)/2)
    keep=[]
    for i in range(len(q)):
        if keep and np.any((np.linalg.norm(xyz[keep]-xyz[i],axis=1)<pos)&
                           (np.abs(rot[keep]@rot[i])>threshold)):
            continue
        keep.append(i)
    return np.asarray(keep,dtype=int)


class ExpandedCollector(Collector):
    def __init__(self,*args):
        super().__init__(*args)
        self.journal=self.root/"atomic_collection.npz"
        self.original_drop=self.a.drop

    def load_journal(self):
        with np.load(self.journal,allow_pickle=False) as f:
            if str(f["signature"].item())!=self.a.signature:
                raise RuntimeError("model signature differs")
            self.records=json.loads(str(f["records"].item()))
            self.qpos=list(f["qpos"].copy())
            self.states=list(f["states"].copy())
            self.discovery_done=bool(f["discovery_done"].item())
        ix=[r["state_index"] for r in self.records if r["state_index"] is not None]
        if ix!=list(range(len(self.qpos))) or len(self.qpos)!=len(self.states):
            raise RuntimeError("journal inconsistent")
        self.save()

    def save(self):
        tmp=self.root/"atomic_collection.tmp.npz"
        np.savez_compressed(tmp,signature=np.array(self.a.signature),
            records=np.array(json.dumps(self.records,default=serial,allow_nan=False)),
            qpos=np.asarray(self.qpos,dtype=float).reshape(-1,self.a.m.nq),
            states=np.asarray(self.states,dtype=float).reshape(-1,self.ns),
            discovery_done=np.array(self.discovery_done))
        os.replace(tmp,self.journal)
        report=super().save()
        f=self.a.free
        ids=[r["state_index"] for r in self.records if r["split"]=="train" and r["label"]==1]
        q=np.asarray(self.qpos,dtype=float).reshape(-1,self.a.m.nq)
        keep=np.asarray(ids,dtype=int)[unique_indices(q[ids],f)]
        test_ids=[r["state_index"] for r in self.records if r["split"]=="test" and r["state_index"] is not None]
        report.update(unique_train_positives=len(keep),train_positive_indices=keep.tolist(),
            test_stable=len(test_ids),dedup_position_m=.005,dedup_rotation_deg=5.,
            status="EXPANDED_DISCOVERY_COMPLETE" if self.discovery_done else "EXPANDED_COLLECTING")
        write_json(self.root/"expanded_summary.json",report)
        return report

    def stratified_drop(self,rng,original=False):
        # The same initial workspace and physical release as GoalAudit.drop.
        a=self.a; d,m=a.d,a.m
        a.branch_state=None;a.reset()
        i=self.sample_index
        if i%2==0:
            # Independently shuffled canonical orientations per 24 samples.
            b=i//2
            prng=np.random.default_rng(np.random.SeedSequence([self.seed,42,b//24]))
            orientation=prng.permutation(24)[b%24]
            yaw_bin=prng.permutation(24)[b%24]
            yaw=-np.pi+(yaw_bin+rng.random())*2*np.pi/24
            R=Rotation.from_euler("z",yaw).as_matrix()@Rotation.create_group("O").as_matrix()[orientation]
        else:
            R=Rotation.random(random_state=rng).as_matrix()
        pts=a.support@R.T
        base=a.initial_q[a.free:a.free+2]
        table=d.geom_xpos[a.table];size=m.geom_size[a.table]
        lo=np.maximum(base-.05,table[:2]-size[:2]+.025-pts[:,:2].min(0))
        hi=np.minimum(base+.05,table[:2]+size[:2]-.025-pts[:,:2].max(0))
        if np.any(lo>hi):raise RuntimeError("drop outside table")
        prng=np.random.default_rng(np.random.SeedSequence([self.seed,73,i//25]))
        cell=int(prng.permutation(25)[i%25])
        xy=(np.array([cell//5,cell%5])+rng.random(2))/5
        d.qpos[a.free:a.free+2]=lo+(hi-lo)*xy
        d.qpos[a.free+2]=table[2]+size[2]-pts[:,2].min()+rng.uniform(.015,.035)
        d.qpos[a.free+3:a.free+7]=Rotation.from_matrix(R).as_quat()[[3,0,1,2]]
        d.qvel[:]=0
        mj.mj_forward(m,d)

    def run(self,limit):
        done={(r["split"],r["attempt"]) for r in self.records}
        budget=limit
        for split,n,tag in (("train",self.args.drops,1),("test",self.args.eval_drops,2)):
            self.a.drop=self.stratified_drop if split=="train" else self.original_drop
            for i in range(n):
                if (split,i) in done:continue
                if limit and budget==0:return
                self.sample_index=i
                rng=np.random.default_rng(np.random.SeedSequence([self.seed,tag,i]))
                self.sample("discover",split,i,rng)
                budget-=1
                rep=read_json(self.root/"expanded_summary.json")
                print("RAL_EXPANDED_PROGRESS",json.dumps(dict(split=split,attempt=i+1,
                    target=n,total=len(self.records),unique_positive=rep["unique_train_positives"],
                    counts=rep["counts"])),flush=True)
                if len(self.records)>=3 and all(r["status"]=="ERROR" for r in self.records[-3:]):
                    raise RuntimeError("Three consecutive evaluator errors; inspect trace before resuming")
        self.discovery_done=True
        self.save()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-config",type=Path,default=Path("outputs/ral_graspnet_dataset/config.json"))
    p.add_argument("--scene",type=Path,default=Path("scenes/m3_seen_011.xml"))
    p.add_argument("--out",type=Path,default=Path("outputs/ral_expanded_medium_v1"))
    p.add_argument("--drops",type=int,default=1000)
    p.add_argument("--eval-drops",type=int,default=200)
    p.add_argument("--seed",type=int,default=173031)
    p.add_argument("--limit",type=int,default=0)
    p.add_argument("--graspnet-root",type=Path,default=Path("third_party/graspnet-baseline"))
    p.add_argument("--graspnet-checkpoint",type=Path,default=Path("third_party/graspnet-baseline/checkpoint-rs.tar"))
    cli=p.parse_args()
    if min(cli.drops,cli.eval_drops)<1 or min(cli.seed,cli.limit)<0:p.error("invalid budget")
    src=read_json(cli.source_config)
    cfg=dict(src,scenes=[str(cli.scene)],seed=cli.seed,drops=cli.drops,
        eval_drops=cli.eval_drops,perturb_per_positive=0,
        graspnet_root=str(cli.graspnet_root.resolve()),
        graspnet_checkpoint=str(cli.graspnet_checkpoint.resolve()),
        strict_settle_only=True,push_distance=.09,mujoco_version=mj.__version__,
        mujoco_path=mj.__file__,collection_protocol="expanded_stratified_independent_v1")
    a=SimpleNamespace(**cfg)
    provider=GraspNetProvider(a)
    if provider.identity["checkpoint_sha256"]!=src["graspnet"]["checkpoint_sha256"]:
        raise RuntimeError("GraspNet weights changed")
    cfg["graspnet"]=provider.identity
    cli.out.mkdir(parents=True,exist_ok=True)
    cp=cli.out/"config.json"
    if cp.exists() and read_json(cp)!=cfg:raise RuntimeError("configuration differs; use new output")
    if not cp.exists():write_json(cp,cfg)
    c=ExpandedCollector(cli.scene,a,cli.out/cli.scene.stem,cli.seed,provider)
    if c.journal.exists():c.load_journal()
    elif c.file.exists() or c.metadata.exists():raise RuntimeError("missing authoritative journal")
    try:
        c.run(cli.limit)
    finally:
        c.a.close_renderer()
    print("RAL_EXPANDED_SUMMARY",json.dumps(c.save(),default=serial),flush=True)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
