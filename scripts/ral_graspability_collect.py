#!/usr/bin/env python3
"""RAL push/grasp data collection: discover positive states, then perturb.

Stage 1: independent random placements, physical settling and actual grasp
         execution. Record every result, without a positive-count cap.
Stage 2: perturb each successful training pose at initialization, settle,
         re-run exactly the same physical grasp evaluator, keep failed states.
No PPO, goal-pose recovery, inverse trajectories or learned reward yet.
GraspNet predicts Top-K 6DoF candidates from rendered RGB-D; physical SR5
execution defines labels. Labels are evaluator-relative, not global.
"""
import argparse
from collections import Counter
from pathlib import Path
import json
import traceback
import os
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from ral_reverse_bank import pose_gap
from ral_graspnet_physical import GraspNetProvider, GraspNetAudit, PROVIDER
from ral_sr5_v10_local_grasp import SCENES
from ral_sr5_v9_grasp_audit import serial

SCHEMA=2

def write_json(path,data):
    path=Path(path)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2,default=serial,allow_nan=False)+"\n")
    os.replace(tmp,path)

def read_json(path):
    return json.loads(Path(path).read_text())

def classify(r):
    """Operational label, not global geometric graspability."""
    if r["label"]==1 and r["status"]=="SUCCESS":return 1
    if r["label"]!=0:return -1
    if r["status"]=="NO_CANDIDATE":return 0
    if r["status"]!="BOUNDED_EVALUATOR_FAILED" or not r["trials"]:return -1
    # A controller tracking defect is not evidence of a negative grasp label.
    if any(any(s in t["status"] for s in ("TRACKING_FAILED","NONFINITE",
                "DIVERGENCE","AUDIT_ERROR")) for t in r["trials"]):return -1
    return 0

class Collector:
    def __init__(self,scene,args,root,seed,provider):
        self.scene=scene;self.args=args;self.root=root;self.seed=seed
        self.root.mkdir(parents=True,exist_ok=True)
        self.a=GraspNetAudit(scene,args,provider)
        self.records=[];self.qpos=[];self.states=[]
        self.discovery_done=False;self.perturb_done=False
        self.ns=mj.mj_stateSize(self.a.m,self.a.spec)
        self.file=root/"dataset.npz"
        self.metadata=root/"samples.json"
    def load(self):
        meta=read_json(self.metadata)
        with np.load(self.file,allow_pickle=False) as f:
            if int(f["schema"])!=SCHEMA or str(f["signature"].item())!=self.a.signature:
                raise RuntimeError("dataset schema/model mismatch; use matching runtime")
            if str(f["provider"].item())!=PROVIDER or str(f["scene"].item())!=str(self.scene):
                raise RuntimeError("dataset provider/scene mismatch")
            self.qpos=list(f["qpos"].copy())
            self.states=list(f["integration_state"].copy())
        self.records=meta["records"]
        self.discovery_done=bool(meta["discovery_done"])
        self.perturb_done=bool(meta["perturb_done"])
        indices=[r["state_index"] for r in self.records if r["state_index"] is not None]
        if len(self.qpos)!=len(self.states) or indices!=list(range(len(self.qpos))):
            raise RuntimeError("incomplete checkpoint; retain original files and start fresh")
    def counts(self):
        out={}
        for phase in ("discover","perturb"):
            for split in ("train","test"):
                rows=[r for r in self.records if r["phase"]==phase and r["split"]==split]
                if rows:
                    out[phase+"_"+split]=dict(attempts=len(rows),
                        settled=sum(r["state_index"] is not None for r in rows),
                        positive=sum(r["label"]==1 for r in rows),
                        negative=sum(r["label"]==0 for r in rows),
                        unknown=sum(r["label"]==-1 for r in rows),
                        statuses=dict(Counter(r["status"] for r in rows)))
        return out
    def save(self):
        a=self.a;n=a.m.nq;free=a.free
        qs=np.asarray(self.qpos,dtype=np.float64).reshape(-1,n)
        ss=np.asarray(self.states,dtype=np.float64).reshape(-1,self.ns)
        rs=[r for r in self.records if r["state_index"] is not None]
        # Stable states include unknowns for auditing; consumers must filter -1.
        label=np.asarray([r["label"] for r in rs],dtype=np.int8)
        phase=np.asarray([r["phase"] for r in rs],dtype="U8")
        split=np.asarray([r["split"] for r in rs],dtype="U5")
        parent=np.asarray([r["parent_state_index"] for r in rs],dtype=np.int64)
        tmp=self.root/"dataset.tmp.npz"
        np.savez_compressed(tmp,schema=np.int32(SCHEMA),scene=np.array(str(self.scene)),
            provider=np.array(PROVIDER),signature=np.array(a.signature),
            mujoco_version=np.array(mj.__version__),free=np.int32(free),
            corners=a.bbox,support=a.support,qpos=qs,integration_state=ss,
            object_pose=qs[:,free:free+7],labels=label,phase=phase,split=split,
            parent_state_index=parent,
            positive_indices=np.flatnonzero((label==1)&(phase=="discover")&(split=="train")),
            reverse_negative_indices=np.flatnonzero((label==0)&(phase=="perturb")&(split=="train")),
            random_negative_indices=np.flatnonzero((label==0)&(phase=="discover")&(split=="train")),
            test_indices=np.flatnonzero((label>=0)&(split=="test")))
        os.replace(tmp,self.file)
        meta=dict(schema=SCHEMA,scene=str(self.scene),provider=PROVIDER,
            model_signature=a.signature,mujoco_version=mj.__version__,
            discovery_done=self.discovery_done,perturb_done=self.perturb_done,
            records=self.records)
        write_json(self.metadata,meta)
        counts=self.counts()
        seeds=counts.get("discover_train",{}).get("positive",0)
        neg=counts.get("perturb_train",{}).get("negative",0)
        testneg=counts.get("discover_test",{}).get("negative",0)
        distinct_parents=len({r["parent_state_index"] for r in self.records
                           if r["phase"]=="perturb" and r["label"]==0})
        report=dict(scene=str(self.scene),provider=PROVIDER,
            signature=a.signature,mujoco_version=mj.__version__,
            discovery_done=self.discovery_done,perturb_done=self.perturb_done,
            counts=counts,positive_seeds=seeds,reverse_negatives=neg,
            positive_parents_with_negative_children=distinct_parents,
            independent_test_negatives=testneg,
            status=("READY_FOR_REWARD_DESIGN" if self.perturb_done and seeds and neg and testneg
                    else "COLLECTED_NO_COMPLETE_POSITIVE_NEGATIVE_TEST_SET" if self.perturb_done
                    else "DISCOVERY_COMPLETE" if self.discovery_done else "COLLECTING"))
        write_json(self.root/"summary.json",report)
        return report

    def perturb_reset(self,parent,rng,attempt):
        a=self.a;m,d=a.m,a.d;f=a.free
        # This is an INITIALIZATION transform, not a robot action demonstration.
        # Start from the saved stable positive pose, sample a relative transform,
        # place slightly above table and release under normal dynamics.
        a.branch_state=None;a.active_diag=None;a.stage=None;a.reset()
        base=self.qpos[parent][f:f+7].copy()
        R0=Rotation.from_quat(base[[4,5,6,3]])
        levels=((5.,30.,.015),(30.,90.,.035),(90.,180.,.05))
        low,high,xy=levels[attempt%len(levels)]
        axis=rng.normal(size=3);axis/=max(np.linalg.norm(axis),1e-12)
        angle=float(rng.uniform(low,high))
        R=Rotation.from_rotvec(axis*np.radians(angle))*R0
        mat=R.as_matrix();pts=a.support@mat.T
        table=d.geom_xpos[a.table];size=m.geom_size[a.table]
        lo=table[:2]-size[:2]+.025-pts[:,:2].min(0)
        hi=table[:2]+size[:2]-.025-pts[:,:2].max(0)
        lo=np.maximum(lo,a.initial_q[f:f+2]-.10)
        hi=np.minimum(hi,a.initial_q[f:f+2]+.10)
        if np.any(lo>hi):raise RuntimeError("perturb placement outside allowed workspace")
        p=np.clip(base[:2]+rng.uniform(-xy,xy,2),lo,hi)
        d.qpos[f:f+2]=p
        d.qpos[f+2]=table[2]+size[2]-pts[:,2].min()+rng.uniform(.010,.030)
        d.qpos[f+3:f+7]=R.as_quat()[[3,0,1,2]]
        d.qvel[:]=0.
        mj.mj_forward(m,d)
        return dict(requested_rotation_deg=angle,requested_axis=axis,
            requested_xy_change_m=p-base[:2],level=attempt%len(levels))

    def sample(self,phase,split,index,rng,parent=-1):
        a=self.a
        rel=Path("details")/phase/split/(f"parent_{parent:05d}_{index:03d}"
                  if phase=="perturb" else f"drop_{index:04d}")
        folder=self.root/rel;folder.mkdir(parents=True,exist_ok=True)
        row=dict(sample_id=len(self.records),phase=phase,split=split,attempt=index,
            parent_state_index=parent,state_index=None,label=-1,status="UNKNOWN",
            detail_dir=str(rel))
        try:
            if phase=="discover":
                a.active_diag=None;a.stage=None
                a.drop(rng,original=False)
            else:
                row["perturbation"]=self.perturb_reset(parent,rng,index)
            row["initial_pose"]=a.d.qpos[a.free:a.free+7].copy()
            status,state=a.settle_until(folder,"initial")
            row["settle_status"]=status
            if state is None:
                row["status"]="SETTLE_"+status
            else:
                a.restore(state)
                q=a.d.qpos.copy()
                row["state_index"]=len(self.qpos)
                row["object_pose"]=q[a.free:a.free+7].copy()
                if parent>=0:
                    dp,dr=pose_gap(q,self.qpos[parent],a.free)
                    row.update(actual_displacement_m=dp,actual_rotation_deg=dr)
                self.qpos.append(q);self.states.append(state.copy())
                r=a.evaluate_grasp(state,folder/"grasp")
                label=classify(r)
                row.update(label=label,status=r["status"],
                    grasp_candidates=r["available_candidates"],
                    grasp_attempts=r["executed"],
                    graspnet_proposal_counts=r.get("proposal_counts",{}),
                    graspnet_views=r.get("views",[]),
                    candidate_scores=[t.get("score") for t in r["trials"]],
                    candidate_statuses=dict(Counter(t["status"] for t in r["trials"])),
                    grasp_summary=str(rel/"grasp"/"grasp_summary.json"))
                if label==1:
                    w=next(t for t in r["trials"] if t["success"])
                    detail=read_json(w["trace_file"])
                    row["success_witness"]=dict(rank=w.get("rank"),score=w.get("score"),yaw_index=w["yaw_index"],
                        candidate_index=w["candidate_index"],kind=w["kind"],
                        final_lift_m=w["final_lift_m"],
                        proposal=detail["proposal"],
                        trace_file=str(Path(w["trace_file"]).relative_to(self.root)))
        except Exception as exc:
            traceback.print_exc()
            row.update(label=-1,status="ERROR",error=str(exc))
        self.records.append(row)
        self.save()
        print("RAL_DATA_SAMPLE",json.dumps(dict(scene=str(self.scene),**row),
            default=serial,allow_nan=False),flush=True)

    def discover(self):
        if self.discovery_done:return
        if self.records:raise RuntimeError("partial discovery exists; use new output directory")
        # Different random streams; evaluation is NOT generated from training positives.
        for split,count,offset in (("train",self.args.drops,0),("test",self.args.eval_drops,1000003)):
            rng=np.random.default_rng(self.seed+offset)
            for k in range(count):self.sample("discover",split,k,rng)
        self.discovery_done=True;self.save()

    def perturb(self):
        if not self.discovery_done:raise RuntimeError("finish discovery first")
        if self.perturb_done:return
        seeds=[r["state_index"] for r in self.records if r["phase"]=="discover"
               and r["split"]=="train" and r["label"]==1]
        existing={(r["parent_state_index"],r["attempt"]) for r in self.records if r["phase"]=="perturb"}
        # Freeze the stage-1 seeds: positive perturbations are recorded, but
        # not recursively expanded. Each seed gets the same attempt budget.
        for parent in seeds:
            for j in range(self.args.perturb_per_positive):
                if (parent,j) in existing:continue
                rng=np.random.default_rng(self.seed+2000003+1009*parent+j)
                self.sample("perturb","train",j,rng,parent)
        self.perturb_done=True;self.save()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenes",nargs="+",default=SCENES)
    p.add_argument("--out",type=Path,default=Path("outputs/ral_graspability_data"))
    p.add_argument("--stage",choices=("discover","perturb","all"),default="all")
    p.add_argument("--seed",type=int,default=73)
    p.add_argument("--drops",type=int,default=24)
    p.add_argument("--eval-drops",type=int,default=8)
    p.add_argument("--perturb-per-positive",type=int,default=4)
    p.add_argument("--yaw-count",type=int,default=12)
    p.add_argument("--local-per-yaw",type=int,default=2)
    p.add_argument("--grasp-budget",type=int,default=10)
    p.add_argument("--graspnet-root",required=True)
    p.add_argument("--graspnet-checkpoint",required=True)
    p.add_argument("--graspnet-device",default="cuda:0")
    p.add_argument("--graspnet-points",type=int,default=20000)
    p.add_argument("--graspnet-collision-thresh",type=float,default=.01)
    p.add_argument("--cameras",nargs="+",default=None,help="Named model cameras; auto-select external and wrist when available")
    p.add_argument("--camera-width",type=int,default=640)
    p.add_argument("--camera-height",type=int,default=480)
    p.add_argument("--servo-profile",choices=["retuned"],default="retuned")
    p.add_argument("--close-ramp-s",type=float,default=.6)
    p.add_argument("--settle-max-s",type=float,default=10.)
    p.add_argument("--settle-window-s",type=float,default=2.)
    a=p.parse_args()
    a.strict_settle_only=True;a.push_distance=.09
    if not 1<=a.grasp_budget<=10 or a.graspnet_points<1024 or min(a.camera_width,a.camera_height)<128:
        p.error('invalid GraspNet / RGB-D settings')
    a.graspnet_root=str(Path(a.graspnet_root).expanduser().resolve())
    a.graspnet_checkpoint=str(Path(a.graspnet_checkpoint).expanduser().resolve())
    provider=GraspNetProvider(a)
    if min(a.drops,a.eval_drops,a.perturb_per_positive,a.yaw_count,a.grasp_budget)<1:
        p.error("positive sampling budget required")
    if a.seed<0 or not 0<=a.local_per_yaw<=12 or not .5<=a.settle_window_s<=5 or a.settle_max_s<a.settle_window_s+.1 or not 0<a.close_ramp_s<1:
        p.error("invalid collection parameters")
    if len({Path(s).stem for s in a.scenes})!=len(a.scenes):
        p.error("scene names must be distinct")
    a.out.mkdir(parents=True,exist_ok=True)
    cfg={k:v for k,v in vars(a).items() if k not in ("stage","out")}
    cfg.update(provider=PROVIDER,schema=SCHEMA,mujoco_version=mj.__version__,
               mujoco_path=mj.__file__,graspnet=provider.identity)
    config_path=a.out/"config.json"
    if config_path.exists():
        if read_json(config_path)!=cfg:raise RuntimeError("collection configuration differs; use fresh output directory")
    else:
        if a.stage=="perturb":raise RuntimeError("run discover stage first")
        write_json(config_path,cfg)
    rows=[]
    # Complete discovery across ALL requested objects before perturbing any.
    collectors=[]
    errors=[]
    for i,scene in enumerate(map(Path,a.scenes)):
        try:
            c=Collector(scene,a,a.out/scene.stem,a.seed+10007*i,provider)
            if c.file.exists() or c.metadata.exists():c.load()
            if a.stage in ("all","discover"):c.discover()
            elif not c.discovery_done:raise RuntimeError("discovery incomplete")
            c.a.close_renderer()
            collectors.append(c)
        except Exception as exc:
            traceback.print_exc();errors.append(dict(scene=str(scene),status="ERROR",error=str(exc)))
    if a.stage in ("all","perturb"):
        for c in collectors:
            try:
                c.perturb()
                c.a.close_renderer()
            except Exception as exc:
                traceback.print_exc();errors.append(dict(scene=str(c.scene),status="ERROR",error=str(exc)))
    for c in collectors:
        r=c.save();rows.append(r);print("RAL_DATA_SCENE",json.dumps(r),flush=True)
    total=dict(protocol="ral_graspnet_topk_positive_reverse_negative_v2",config=cfg,
        scenes=rows,errors=errors,
        positive_seeds=sum(r["positive_seeds"] for r in rows),
        reverse_negatives=sum(r["reverse_negatives"] for r in rows),
        independent_test_negatives=sum(r["independent_test_negatives"] for r in rows))
    write_json(a.out/"summary.json",total)
    print("RAL_DATA_SUMMARY",json.dumps({k:v for k,v in total.items() if k!="config"}),flush=True)
    return int(bool(errors))

if __name__=="__main__":
    raise SystemExit(main())
