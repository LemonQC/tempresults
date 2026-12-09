#!/usr/bin/env python3
"""Physically verify held-out reverse-start PPO outcomes on native SR5 MuJoCo.

Both modes use the same held-out initial states and goal assignments.
Terminal GPU pose is transferred to a fresh CPU evaluation with the robot at
home, not represented as continuous same-episode GPU-to-CPU execution.
Only goal-reached, non-invalid episodes proceed to the final grasp. The direct
grasp result is reported separately. Current provider is V10 geometry oracle.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import mujoco as mj
from ral_reverse_bank import GoalAudit, pose_gap
from ral_sr5_v9_grasp_audit import dump, serial

def check_final(a,q,folder,config):
    folder.mkdir(parents=True,exist_ok=True)
    a.branch_state=None
    a.reset()
    # Standardized grasp evaluation resets the arm to the same home state.
    # This transfer is explicit; it does not demonstrate continuous execution.
    a.d.qpos[a.free:a.free+7]=q[a.free:a.free+7]
    a.d.qvel[:]=0.
    mj.mj_forward(a.m,a.d)
    status,state=a.settle_until(folder,"transfer")
    if state is None:
        return dict(status="TRANSFER_"+status,physical_grasp=None)
    a.restore(state)
    dp,dr=pose_gap(a.d.qpos,q,a.free)
    if dp>.003 or dr>3.:
        return dict(status="TRANSFER_POSE_CHANGED",physical_grasp=None,
                    transfer_position_m=dp,transfer_rotation_deg=dr)
    result=a.evaluate_grasp(state,folder/"grasp")
    return dict(status=result["status"],physical_grasp=bool(result["label"]),
                transfer_position_m=dp,transfer_rotation_deg=dr,
                executed_candidates=result["executed"])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--runs",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    cfg=json.loads((args.bank.parent.parent/"config.json").read_text())
    cfg["strict_settle_only"]=True
    cfg["push_distance"]=.09
    with np.load(args.bank,allow_pickle=False) as f:z={k:f[k] for k in f.files}
    a=GoalAudit(Path(str(z["scene"].item())),SimpleNamespace(**cfg))
    if a.signature!=str(z["signature"].item()):
        raise RuntimeError("bank and verification model signatures differ")
    args.out.mkdir(parents=True,exist_ok=True)
    all_runs=[];direct_cache={};reference_pairs=None
    for run in args.runs:
        report=json.loads((run/"eval_summary.json").read_text())
        run_cfg=json.loads((run/"config.json").read_text())
        if run_cfg["model_signature"]!=a.signature:
            raise RuntimeError("PPO run uses different model")
        pairs=[(x["eval_index"],x["goal_id"]) for x in report["results"]]
        if reference_pairs is None:reference_pairs=pairs
        elif pairs!=reference_pairs:raise RuntimeError("evaluation pairs differ across modes")
        with np.load(run/"eval_poses.npz",allow_pickle=False) as f:poses={k:f[k] for k in f.files}
        if len(poses["end_qpos"])!=len(pairs):raise RuntimeError("incomplete terminal pose file")
        rows=[]
        # Run names must be unique for independent output directories.
        folder=args.out/run.name
        if folder.exists() and (folder/"summary.json").exists():
            raise RuntimeError("verification output already exists: "+str(folder))
        folder.mkdir(parents=True,exist_ok=True)
        for j,r in enumerate(report["results"]):
            i,gid=pairs[j]
            if not np.allclose(poses["start_qpos"][j],z["eval_pool"][i],atol=1e-7):
                raise RuntimeError("start state mismatch")
            if not np.allclose(poses["goal_qpos"][j],z["goals"][gid],atol=1e-7):
                raise RuntimeError("goal state mismatch")
            if i not in direct_cache:
                ff=args.out/"direct"/f"eval_{i:04d}"
                direct=a.evaluate_grasp(z["eval_states"][i],ff)
                direct_cache[i]=dict(status=direct["status"],physical_grasp=bool(direct["label"]))
            direct=direct_cache[i]
            if r["invalid"] or not r["goal_reached"]:
                final=dict(status="POLICY_DID_NOT_REACH_VALID_GOAL",physical_grasp=False)
            else:
                final=check_final(a,poses["end_qpos"][j],folder/f"episode_{j:04d}",cfg)
            row=dict(eval_index=i,goal_id=gid,goal_reached=r["goal_reached"],
                     invalid=r["invalid"],direct=direct,final=final)
            rows.append(row)
            print("REVERSE_VERIFY",json.dumps(dict(run=str(run),**row),default=serial),flush=True)
        failures=[r for r in rows if not r["direct"]["physical_grasp"]]
        summary=dict(run=str(run),mode=run_cfg["mode"],episodes=len(rows),
                     direct_grasp_successes=sum(r["direct"]["physical_grasp"] for r in rows),
                     goal_reached=sum(r["goal_reached"] for r in rows),
                     verified_physical_successes=sum(r["final"]["physical_grasp"] is True for r in rows),
                     unknown_transfer=sum(r["final"]["physical_grasp"] is None for r in rows),
                     direct_failed_episodes=len(failures),
                     verified_success_on_direct_failed=sum(r["final"]["physical_grasp"] is True for r in failures),
                     protocol="standardized_native_physical_grasp_after_gpu_pose_transfer",
                     provider="v10_geometry_physical_oracle_not_graspnet",results=rows)
        dump(folder/"summary.json",summary);all_runs.append(summary)
        dump(args.out/"summary.json",dict(runs=all_runs))
    print("REVERSE_VERIFY_SUMMARY",json.dumps([ {k:v for k,v in r.items() if k!="results"} for r in all_runs]),flush=True)
    return 0
if __name__=="__main__":
    raise SystemExit(main())
