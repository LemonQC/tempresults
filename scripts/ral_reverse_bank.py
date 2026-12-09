#!/usr/bin/env python3
"""RAL reverse-start pilot: discover physically verified grasp goals, then perturb them.

Uses the existing SR5 native MuJoCo V10 grasp executor and V11.1 physical
motion/settling helpers only. No counterfactual grasp labels, no PPO yet.
The current grasp provider is privileged geometry (NOT GraspNet).
No XML modifications. CPU profile intentionally matches JointEnv V4.
"""
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from ral_sr5_v111_push_grasp import BranchAudit
from ral_sr5_v9_grasp_audit import dump, serial
from ral_sr5_v10_local_grasp import SCENES, transform, corners

def angle_deg(q,r):
    return float(np.degrees(2*np.arccos(np.clip(abs(np.dot(q/np.linalg.norm(q),r/np.linalg.norm(r))),0,1))))

def pose_gap(x,y,free):
    return float(np.linalg.norm(x[free:free+3]-y[free:free+3])), angle_deg(x[free+3:free+7],y[free+3:free+7])

def model_signature(m):
    h=hashlib.sha256()
    # Verify identical scene content, not just path / nq.
    for key in ("body_mass","body_inertia","body_pos","body_quat","geom_pos","geom_quat",
                "geom_size","geom_type","geom_friction","geom_solref","geom_solimp",
                "geom_priority","geom_condim","jnt_range","mesh_vert","mesh_face",
                "dof_damping","dof_frictionloss","actuator_gainprm","actuator_biasprm",
                "actuator_forcerange"):
        a=np.ascontiguousarray(getattr(m,key))
        h.update(key.encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    h.update(str((int(m.opt.enableflags),int(m.opt.disableflags),float(m.opt.timestep),
                  int(m.opt.solver),int(m.opt.cone),int(m.opt.integrator))).encode())
    return h.hexdigest()

def configure_model(a):
    m=a.m
    if hasattr(mj.mjtEnableBit,"mjENBL_MULTICCD"):
        m.opt.enableflags |= int(mj.mjtEnableBit.mjENBL_MULTICCD)
    elif hasattr(mj.mjtDisableBit,"mjDSBL_MULTICCD"):
        m.opt.disableflags &= ~int(mj.mjtDisableBit.mjDSBL_MULTICCD)
    else:
        raise RuntimeError("MULTICCD unavailable")
    # Exact finger collision profile in ral_upstream_env_v4.JointEnv.
    for g in a.f:
        m.geom_priority[g]=max(int(m.geom_priority[g]),int(m.geom_priority[a.tg]),int(m.geom_priority[a.table]))+1
        m.geom_solref[g]=[max(.004,2*a.dt),1.]
    a.reset()

class GoalAudit(BranchAudit):
    def __init__(self,scene,args):
        super().__init__(scene,args)
        configure_model(self)
        self.free=self.obj_q
        d=self.d
        body_R=d.xmat[self.obj].reshape(3,3)
        self.support=(transform(d,self.tg,self.vertices)-d.xpos[self.obj])@body_R
        lo,hi=self.support.min(0),self.support.max(0)
        self.bbox=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
        self.initial_q=d.qpos.copy()
        self.signature=model_signature(self.m)

    def drop(self,rng,original=False):
        self.branch_state=None
        self.reset()
        if original:return
        d,m=self.d,self.m
        if rng.random()<.5:
            # Random canonical orientations plus arbitrary yaw for rare stable faces.
            R=Rotation.from_euler("z",rng.uniform(-np.pi,np.pi)).as_matrix()@Rotation.create_group("O").as_matrix()[rng.integers(24)]
        else:R=Rotation.random(random_state=rng).as_matrix()
        base=self.initial_q[self.free:self.free+2]
        pts=self.support@R.T
        table=d.geom_xpos[self.table]; size=m.geom_size[self.table]
        lo=np.maximum(base-.05,table[:2]-size[:2]+.025-pts[:,:2].min(0))
        hi=np.minimum(base+.05,table[:2]+size[:2]-.025-pts[:,:2].max(0))
        if np.any(lo>hi):raise RuntimeError("drop outside table")
        d.qpos[self.free:self.free+2]=rng.uniform(lo,hi)
        d.qpos[self.free+2]=table[2]+size[2]-pts[:,2].min()+rng.uniform(.015,.035)
        d.qpos[self.free+3:self.free+7]=Rotation.from_matrix(R).as_quat()[[3,0,1,2]]
        # Only initial episode state is sampled; no velocity/pose edits after release.
        d.qvel[:]=0
        mj.mj_forward(m,d)

    def verified_goal(self,state,folder):
        result=self.evaluate_grasp(state,folder)
        good=next((t for t in result["trials"] if t["success"]),None)
        if good is None:return result,None
        trace=json.loads(Path(good["trace_file"]).read_text())
        return result,dict(yaw_index=good["yaw_index"],candidate_index=good["candidate_index"],
            proposal=trace["proposal"],geometry=trace["geometry"],
            final_lift_m=trace["final_lift_m"],trace_file=good["trace_file"])

def collect(scene,args,folder,seed):
    folder.mkdir(parents=True,exist_ok=True)
    a=GoalAudit(scene,args)
    rng=np.random.default_rng(seed)
    goals=[];goal_states=[];random_pool=[];random_states=[];reverse=[];reverse_states=[];pairs=[]
    eval_pool=[];eval_states=[];logs=[];push_logs=[]
    def get_q(state):
        a.restore(state);return a.d.qpos.copy()
    def attempt(k,split):
        ff=folder/split/f"drop_{k:03d}";ff.mkdir(parents=True,exist_ok=True)
        a.drop(rng,original=(k==0 and split=="train"))
        status,state=a.settle_until(ff,"drop")
        logs.append(dict(split=split,drop=k,status=status))
        return ff,state
    def save():
        n=a.m.nq
        def arr(xs):return np.asarray(xs,dtype=np.float64).reshape(-1,n)
        def states(xs):return np.asarray(xs,dtype=np.float64).reshape(-1,mj.mj_stateSize(a.m,a.spec))
        np.savez_compressed(folder/"bank.npz",scene=np.array(str(scene)),signature=np.array(a.signature),
            free=np.int32(a.free),corners=a.bbox,support=a.support,
            positions=arr(random_pool)[:,a.free:a.free+3],
            goals=arr(goals),goal_states=states(goal_states),random_pool=arr(random_pool),
            random_states=states(random_states),reverse_pool=arr(reverse),reverse_states=states(reverse_states),
            goal_ids=np.asarray([x["goal_id"] for x in pairs],dtype=np.int64),
            reverse_difficulty=np.asarray([x["difficulty"] for x in pairs],dtype=np.float32),
            eval_pool=arr(eval_pool),eval_states=states(eval_states))
        result=dict(scene=str(scene),signature=a.signature,physics="v4_multiccd_finger_profile",
            grasp_provider="v10_geometry_physical_oracle_not_graspnet",strict_settle_only=args.strict_settle_only,
            goals=len(goals),random_pool=len(random_pool),reverse_pool=len(reverse),
            eval_pool=len(eval_pool),goal_metadata=goal_meta,pairs=pairs,drops=logs,pushes=push_logs,
            eligible_goal_ids=sorted(set(x["goal_id"] for x in pairs)),
            status="READY_FOR_PILOT" if goals and reverse and eval_pool and random_pool else "INSUFFICIENT_DATA")
        dump(folder/"summary.json",result)
        return result
    goal_meta=[]
    # Independent random drop pool; successes are saved BEFORE the grasp.
    for k in range(args.drops):
        ff,state=attempt(k,"train")
        if state is None:continue
        q=get_q(state)
        random_pool.append(q);random_states.append(state)
        if len(goals)<args.goals:
            novel=all((lambda gap:gap[0]>.015 or gap[1]>15)(pose_gap(q,g,a.free)) for g in goals)
            if novel:
                result,witness=a.verified_goal(state,ff/"grasp")
                logs[-1]["grasp_status"]=result["status"]
                if witness is not None:
                    gid=len(goals);goals.append(q);goal_states.append(state)
                    goal_meta.append(dict(goal_id=gid,source_drop=k,**witness))
                    print("REVERSE_GOAL",json.dumps(dict(scene=str(scene),goal_id=gid,witness=witness),default=serial),flush=True)
        save()
    # Physical perturbation branches from the verified goal (not from failed grasps).
    # No post-push grasp label is needed or used for PPO training.
    for gid,state in enumerate(goal_states):
        n_ok=0
        for j in range(args.perturb_attempts):
            if n_ok>=args.perturb_per_goal:break
            ff=folder/"perturb"/f"goal_{gid:03d}"/f"attempt_{j:03d}"
            ff.mkdir(parents=True,exist_ok=True)
            angle=float(rng.uniform(0,2*np.pi));height=float(rng.uniform(.20,.80))
            a.args.push_distance=float(rng.uniform(.035,.13))
            info,after=a.push(state,angle,height,ff,[])
            row=dict(goal_id=gid,attempt=j,status=info["status"],stroke_m=a.args.push_distance,
                     angle_deg=info["angle_deg"],height_fraction=height,
                     contacts=info.get("stroke_contact_count",0),trace=str(ff/"push_trace.json"))
            push_logs.append(row)
            if after is None:save();continue
            q=get_q(after);dp,da=pose_gap(q,goals[gid],a.free)
            row.update(displacement_m=dp,rotation_deg=da)
            # Reject no-ops and states already in the training goal tolerance.
            if dp<=args.pos_tol and da<=args.rot_tol:
                row["status"]="ALREADY_WITHIN_GOAL";save();continue
            duplicate=any(x["goal_id"]==gid and (lambda d:d[0]<.005 and d[1]<5)(pose_gap(q,z,a.free)) for x,z in zip(pairs,reverse))
            if duplicate:row["status"]="DUPLICATE_START";save();continue
            # Pose displacement is only a curriculum proxy, NOT reachability.
            difficulty=float(dp/args.pos_tol+da/args.rot_tol)
            pairs.append(dict(goal_id=gid,attempt=j,displacement_m=dp,rotation_deg=da,
                              difficulty=difficulty,source=str(ff)))
            reverse.append(q);reverse_states.append(after);n_ok+=1
            row["status"]="ACCEPTED";save()
    # Independent eval RNG; no use of success labels to select easy eval states.
    rng=np.random.default_rng(seed+1000003)
    for k in range(args.eval_drops):
        ff,state=attempt(k,"eval")
        if state is None:continue
        q=get_q(state)
        # Ensure held-out states aren't duplicates of training starts.
        if any((lambda d:d[0]<.005 and d[1]<5)(pose_gap(q,z,a.free)) for z in random_pool+reverse+eval_pool):
            logs[-1]["status"]="DUPLICATE_EVAL";continue
        eval_pool.append(q);eval_states.append(state)
        save()
    return save()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenes",nargs="+",default=SCENES)
    p.add_argument("--out",default="outputs/ral_reverse_bank")
    p.add_argument("--seed",type=int,default=31)
    p.add_argument("--drops",type=int,default=20)
    p.add_argument("--goals",type=int,default=4)
    p.add_argument("--perturb-attempts",type=int,default=12)
    p.add_argument("--perturb-per-goal",type=int,default=4)
    p.add_argument("--eval-drops",type=int,default=10)
    p.add_argument("--yaw-count",type=int,default=12)
    p.add_argument("--local-per-yaw",type=int,default=2)
    p.add_argument("--grasp-budget",type=int,default=12)
    p.add_argument("--servo-profile",choices=["retuned"],default="retuned")
    p.add_argument("--close-ramp-s",type=float,default=.6)
    p.add_argument("--settle-max-s",type=float,default=10.)
    p.add_argument("--settle-window-s",type=float,default=2.)
    p.add_argument("--pos-tol",type=float,default=.02)
    p.add_argument("--rot-tol",type=float,default=15.)
    args=p.parse_args()
    args.strict_settle_only=True
    args.push_distance=.09
    if min(args.drops,args.goals,args.perturb_attempts,args.perturb_per_goal,args.eval_drops,args.grasp_budget)<1:
        p.error("positive sample counts required")
    if not 0<args.pos_tol<=.05 or not 0<args.rot_tol<=30 or not 1<=args.yaw_count<=36 or not 0<=args.local_per_yaw<=12:
        p.error("invalid tolerances/candidate budget")
    if not .5<=args.settle_window_s<=5 or args.settle_max_s<args.settle_window_s+.1 or not 0<args.close_ramp_s<1:
        p.error("invalid settle / close configuration")
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    dump(out/"config.json",vars(args))
    rows=[]
    for i,scene in enumerate(map(Path,args.scenes)):
        try:
            r=collect(scene,args,out/scene.stem,args.seed+1009*i)
            row={k:v for k,v in r.items() if k not in ("goal_metadata","pairs","drops","pushes")}
        except Exception as exc:
            import traceback;traceback.print_exc()
            row=dict(scene=str(scene),status="ERROR",error=str(exc))
        rows.append(row);dump(out/"summary.json",dict(protocol="reverse_start_bank_v1",config=vars(args),scenes=rows))
        print("REVERSE_BANK_SCENE",json.dumps(row,default=serial),flush=True)
    return int(any(x["status"]=="ERROR" for x in rows))
if __name__=="__main__":
    raise SystemExit(main())
