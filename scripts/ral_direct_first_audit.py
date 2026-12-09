#!/usr/bin/env python3
"""Audit existing PPO run before any more training. No GPU physics rollout.
Physical direct-first grasping on exactly the held-out source states, with
actual sampled qpos traces for successful and failed GraspNet candidates.
Only meaningful, contact-induced terminal pose changes qualify for a rescue
test. Terminal transfer is explicitly separate from continuous manipulation.
"""
import argparse
from datetime import datetime
import time
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import mujoco as mj
from ral_graspnet_physical import GraspNetProvider,GraspNetAudit
from ral_reverse_bank import pose_gap
from ral_sr5_v9_grasp_audit import dump

def read(p):return json.loads(Path(p).read_text())
def load(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}

class RecordedAudit(GraspNetAudit):
    def contacts(self,d):
        result=super().contacts(d)
        if getattr(self,"recording",False):
            t=float(d.time)
            if t>=self.next_frame-1e-8:
                self.frames.append(d.qpos.copy())
                self.times.append(t)
                self.next_frame=t+.05
        return result
    def physical_candidate(self,g,origin,Rcam):
        self.frames=[self.d.qpos.copy()]
        self.times=[float(self.d.time)]
        self.next_frame=float(self.d.time)+.05
        self.recording=True
        try:return super().physical_candidate(g,origin,Rcam)
        finally:
            self.recording=False
            self.frames.append(self.d.qpos.copy())
            self.times.append(float(self.d.time))
            self.candidate_frames.append((np.asarray(self.frames),np.asarray(self.times)))
    def evaluate_grasp(self,state,folder):
        self.candidate_frames=[]
        r=super().evaluate_grasp(state,folder)
        if len(self.candidate_frames)!=len(r["trials"]):
            raise RuntimeError("candidate trace count mismatch")
        for t,(q,ts) in zip(r["trials"],self.candidate_frames):
            name=f"grasp_rank_{t['rank']:02d}.npz"
            np.savez_compressed(Path(folder)/name,qpos=q[:,None,:],time_s=ts,
                dt=np.array(.05),scene=np.array(str(self.scene_path)),success=np.array(t["success"]))
            t["motion_trace"]=name
        dump(Path(folder)/"grasp_summary.json",r)
        return r

def compact(r,folder,out):
    label=int(r["label"])
    witnesses=[t for t in r["trials"] if t["success"]]
    w=witnesses[0] if witnesses else None
    return dict(status=r["status"],grasp_success=True if label==1 else False if label==0 else None,
        candidates=r["available_candidates"],attempts=r["executed"],
        winning_rank=w["rank"] if w else None,final_lift_m=w["final_lift_m"] if w else None,
        motion_trace=str((folder/w["motion_trace"]).relative_to(out)) if w else None)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--modes",nargs="+",choices=("random","reverse"),default=("random","reverse"))
    p.add_argument("--until",default=None,help="Stop between complete test states at this offset-aware deadline")
    a=p.parse_args();out=a.out
    end=None
    if a.until:
        dt=datetime.fromisoformat(a.until)
        if dt.tzinfo is None:p.error("--until requires UTC offset")
        end=dt.timestamp()
    out.mkdir(parents=True,exist_ok=False)
    z=load(a.dataset);pool=load(a.run/"frozen_pool.npz")
    cfg=read(a.dataset.parent.parent/"config.json")
    args=SimpleNamespace(**cfg);args.strict_settle_only=True;args.push_distance=.09
    provider=GraspNetProvider(args)
    if provider.identity["checkpoint_sha256"]!=cfg["graspnet"]["checkpoint_sha256"]:
        raise RuntimeError("GraspNet checkpoint differs")
    scene=str(z["scene"].item())
    cpu=RecordedAudit(Path(scene),args,provider);cpu.scene_path=scene
    if cpu.signature!=str(z["signature"].item()) or str(pool["signature"].item())!=cpu.signature:
        raise RuntimeError("physics signature mismatch")
    ids=pool["eval_source_id"].astype(int)
    if not np.all((z["split"][ids]=="test")&(z["phase"][ids]=="discover")):
        raise RuntimeError("test split mismatch")
    trials={}
    try:
        for mode in dict.fromkeys(a.modes):
            r=read(a.run/mode/"eval_summary.json")["results"];q=load(a.run/mode/"eval_poses.npz")
            if len(r)!=len(ids) or not np.array_equal(q["eval_source_id"],ids) or not np.allclose(q["start_qpos"],pool["eval"],atol=1e-7,rtol=0):
                raise RuntimeError("paired test manifest mismatch")
            trials[mode]=(r,q)
        direct={};runs={m:[] for m in trials}
        def transfer(q,folder):
            folder.mkdir(parents=True,exist_ok=True)
            cpu.branch_state=None;cpu.active_diag=None;cpu.stage=None;cpu.reset()
            cpu.d.qpos[cpu.free:cpu.free+7]=q[cpu.free:cpu.free+7];cpu.d.qvel[:]=0
            mj.mj_forward(cpu.m,cpu.d)
            status,state=cpu.settle_until(folder,"transfer")
            if state is None:return dict(status="TRANSFER_"+status,grasp_success=None)
            cpu.restore(state);dp,dr=pose_gap(cpu.d.qpos,q,cpu.free)
            if dp>.003 or dr>3:return dict(status="TRANSFER_DRIFT",grasp_success=None,transfer_position_m=dp,transfer_rotation_deg=dr)
            return compact(cpu.evaluate_grasp(state,folder/"grasp"),folder/"grasp",out)
        for j,i in enumerate(ids):
            if end is not None and time.time()>=end-30:
                print("RAL_DIRECT_FIRST_DEADLINE",j,len(ids),flush=True);break
            i=int(i);folder=out/"direct"/f"state_{i:04d}"
            try:
                d=compact(cpu.evaluate_grasp(z["integration_state"][i],folder),folder,out)
            except Exception as exc:d=dict(status="AUDIT_ERROR",grasp_success=None,error=str(exc))
            direct[str(i)]=d;dump(out/"direct.json",direct)
            for mode,(r,q) in trials.items():
                rec=r[j]
                if int(rec["eval_source_id"])!=i:raise RuntimeError("row mismatch")
                dp,dr=pose_gap(q["end_qpos"][j],q["start_qpos"][j],cpu.free)
                # A static/no-contact timeout is not a legitimate rescue.
                moved=bool(rec["touched"]) and (dp>=.004 or dr>=3.)
                if d["grasp_success"] is True:
                    f=dict(status="SKIP_ALREADY_GRASPABLE",grasp_success=None)
                    outcome=True
                elif d["grasp_success"] is None:
                    f=dict(status="SKIP_DIRECT_UNKNOWN",grasp_success=None)
                    outcome=None
                elif rec["invalid"] or not moved:
                    f=dict(status="INVALID_POLICY" if rec["invalid"] else "NO_EFFECTIVE_MANIPULATION",grasp_success=False)
                    outcome=False
                else:
                    try:f=transfer(q["end_qpos"][j],out/mode/f"state_{i:04d}")
                    except Exception as exc:f=dict(status="AUDIT_ERROR",grasp_success=None,error=str(exc))
                    outcome=f["grasp_success"]
                runs[mode].append(dict(eval_source_id=i,direct=d,terminal=f,task_success=outcome,
                    touched=bool(rec["touched"]),effective_motion=moved,position_change_m=dp,rotation_change_deg=dr,
                    proxy_recovered=bool(rec["proxy_recovered"])))
                dump(out/(mode+"_results.json"),runs[mode])
            print(f"RAL_DIRECT_FIRST [{j+1}/{len(ids)}] state={i} direct={d['status']} | "+
                  " | ".join(f"{m}: {v[-1]['terminal']['status']}" for m,v in runs.items()),flush=True)
        summaries=[]
        for mode,rows in runs.items():
            fails=[r for r in rows if r["direct"]["grasp_success"] is False]
            summaries.append(dict(mode=mode,total=len(rows),direct_success=sum(r["direct"]["grasp_success"] is True for r in rows),
                direct_unknown=sum(r["direct"]["grasp_success"] is None for r in rows),
                direct_failed=len(fails),effective_manipulation=sum(r["effective_motion"] for r in fails),
                rescued=sum(r["terminal"]["grasp_success"] is True for r in fails),
                task_success=sum(r["task_success"] is True for r in rows),task_unknown=sum(r["task_success"] is None for r in rows),
                no_effective_manipulation=sum(r["terminal"]["status"]=="NO_EFFECTIVE_MANIPULATION" for r in rows)))
        summary=dict(protocol="direct_first_existing_policy_audit_v1",runs=summaries,
            expected_states=len(ids),completed_states=len(direct),complete=len(direct)==len(ids),
            limitation="offline direct-first accounting of previously collected policy rollouts; terminal transfer is not continuous execution; no-contact no-motion cannot count as rescue")
        dump(out/"summary.json",summary);print("RAL_DIRECT_FIRST_SUMMARY",json.dumps(summary),flush=True)
    finally:cpu.close_renderer()
    return 0
if __name__=="__main__":raise SystemExit(main())
