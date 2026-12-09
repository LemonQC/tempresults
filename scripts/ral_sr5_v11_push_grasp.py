#!/usr/bin/env python3
"""SR5 V11: paired physical push -> grasp pilot; no training, no Franka.

All branches restore the same native MuJoCo integration state. Pushes are
executed by the SR5 position actuators, never by object teleportation.
The grasp evaluator is the frozen V10 privileged geometry diagnostic with
a fixed candidate budget and a 0.6 s closing ramp. Labels refer only to
this bounded evaluator, not to physical impossibility of other grasps.
"""
import argparse
import json
import traceback
from pathlib import Path
from collections import Counter
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from ral_sr5_v10_local_grasp import LocalAudit, SCENES, corners, transform
from ral_sr5_v9_grasp_audit import dump, serial

class BranchAudit(LocalAudit):
    def __init__(self,scene,args):
        self.branch_state=None
        super().__init__(scene,args)
        self.spec=mj.mjtState.mjSTATE_INTEGRATION
        self.obj_joint=int(self.m.body_jntadr[self.obj])
        if self.obj_joint<0 or int(self.m.jnt_type[self.obj_joint])!=int(mj.mjtJoint.mjJNT_FREE):
            raise RuntimeError("target_object must have a free joint")
        self.obj_q=int(self.m.jnt_qposadr[self.obj_joint])
        self.obj_v=int(self.m.jnt_dofadr[self.obj_joint])

    def snapshot(self):
        state=np.zeros(mj.mj_stateSize(self.m,self.spec),dtype=np.float64)
        mj.mj_getState(self.m,self.d,state,self.spec)
        return state

    def restore(self,state):
        mj.mj_setState(self.m,self.d,state,self.spec)
        mj.mj_forward(self.m,self.d)

    def fresh(self):
        # V10.run_candidate calls fresh before each physical grasp.
        # Restore the branch's post-interaction state, not the XML home object.
        if self.branch_state is None:
            return super().fresh()
        self.active_diag=None
        self.stage=None
        self.restore(self.branch_state)
        stats=dict(start_z=float(self.d.xpos[self.obj,2]),peak_lift_m=0.,
            bilateral_steps=0,any_finger_steps=0,palm_only_or_one_finger_steps=0,
            table_contact_steps=0,other_pairs=set(),hold_run=0,max_hold_run=0,
            stage_tracking_rad={})
        return None,[],stats

    def pose(self):
        return dict(position_m=self.d.qpos[self.obj_q:self.obj_q+3].copy(),
                    quaternion_wxyz=self.d.qpos[self.obj_q+3:self.obj_q+7].copy(),
                    velocity=self.d.qvel[self.obj_v:self.obj_v+6].copy())

    def geometry_ok(self):
        d,m=self.d,self.m
        p=transform(d,self.tg,self.vertices)
        top=d.geom_xpos[self.table,2]+m.geom_size[self.table,2]
        # This pilot uses the existing axis-aligned box tabletop.
        R=d.geom_xmat[self.table].reshape(3,3)
        if not np.allclose(R,np.eye(3),atol=1e-4):
            raise RuntimeError("pilot requires axis-aligned tabletop")
        center=d.geom_xpos[self.table,:2]; half=m.geom_size[self.table,:2]
        return bool(np.isfinite(p).all() and
            (np.abs(p[:,:2]-center)<=half-.002).all() and
            p[:,2].min()>=top-.015)

    def stable(self):
        v=self.d.qvel[self.obj_v:self.obj_v+6]
        return self.geometry_ok() and np.linalg.norm(v[:3])<.015 and np.linalg.norm(v[3:])<.10

    def evaluate_grasp(self,state,folder):
        folder.mkdir(parents=True,exist_ok=True)
        self.branch_state=state
        candidates=[]; reports=[]
        try:
            for k,yaw in enumerate(np.linspace(0,np.pi,self.args.yaw_count,endpoint=False)):
                self.restore(state)
                report,cs=self.proposals(yaw)
                report["yaw_index"]=k
                reports.append(report)
                candidates.append(cs)
            # Round robin across yaw angles so no single yaw consumes budget.
            order=[]
            for j in range(max((len(x) for x in candidates),default=0)):
                for k,cs in enumerate(candidates):
                    if j<len(cs): order.append((k,j,cs[j]))
            trials=[]
            for k,j,c in order[:self.args.grasp_budget]:
                r=self.run_candidate(c,reports[k],"ramp")
                fn=folder/f"yaw{k:02d}_c{j:02d}.json"
                dump(fn,r)
                trials.append(dict(yaw_index=k,candidate_index=j,kind=c["kind"],
                    status=r["status"],success=r["success"],
                    final_lift_m=r["final_lift_m"],trace_file=str(fn)))
                if r["success"]: break
            result=dict(label=int(any(t["success"] for t in trials)),
                available_candidates=len(order),executed=len(trials),
                budget=self.args.grasp_budget,
                status="SUCCESS" if any(t["success"] for t in trials) else
                    "NO_CANDIDATE" if not order else "BOUNDED_EVALUATOR_FAILED",
                proposals=reports,trials=trials)
            dump(folder/"grasp_summary.json",result)
            return result
        finally:
            self.branch_state=None
            self.restore(state)

    def push(self,state,angle,height_fraction,folder):
        self.branch_state=None
        self.restore(state)
        self.mode="ramp"
        self.active_diag={}
        d,m=self.d,self.m
        start=self.pose()
        trace=[]
        stats=dict(start_z=float(d.xpos[self.obj,2]),peak_lift_m=0.,
            bilateral_steps=0,any_finger_steps=0,palm_only_or_one_finger_steps=0,
            table_contact_steps=0,other_pairs=set(),hold_run=0,max_hold_run=0,
            stage_tracking_rad={})
        rec=dict(angle_deg=float(np.degrees(angle)),height_fraction=height_fraction,
                 stroke_m=self.args.push_distance,initial_pose=start,ik={},trace=trace)
        robot_names={mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,g) or str(g) for g in self.robot}
        target_name=mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,self.tg)
        palm_name=mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,self.palm)
        fingers={mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,int(g)) for g in self.f}
        def execute(name,q,jaw,sec):
            reason=self.move(name,q,jaw,sec,trace,stats)
            if reason: return reason
            if stats["stage_tracking_rad"].get(name,0)>.06:
                return "TRACKING_FAILED_"+name.upper()
            # Palm-target contact is permitted for nonprehensile manipulation.
            for pair in stats["other_pairs"]:
                ps=set(pair)
                if ps=={target_name,palm_name}: continue
                if ps&robot_names: return "UNEXPECTED_ROBOT_CONTACT"
            if not self.geometry_ok(): return "OBJECT_OUT_OF_WORKSPACE"
            return None
        def finish(status):
            diagnostics=self.active_diag
            self.active_diag=None
            end=self.pose()
            dp=end["position_m"]-start["position_m"]
            rot=Rotation.from_quat(end["quaternion_wxyz"][[1,2,3,0]])*Rotation.from_quat(start["quaternion_wxyz"][[1,2,3,0]]).inv()
            rec.update(status=status,final_pose=end,translation_m=float(np.linalg.norm(dp)),
                rotation_deg=float(np.degrees(rot.magnitude())),
                stats={k:v for k,v in stats.items() if k!="other_pairs"},
                stage_contact_diagnostics=diagnostics,
                other_pairs=sorted(stats["other_pairs"]))
            dump(folder/"push_trace.json",rec)
            return rec, self.snapshot() if status=="INTERACTION_COMPLETE" else None
        # Gradually close the hand in free space, without increasing force.
        reason=execute("close",self.home,0.,1.)
        if reason: return finish(reason)
        forward=np.array([np.cos(angle),np.sin(angle),0.])
        down=np.array([0.,0.,-1.])
        closing=np.cross(down,forward)
        frame=np.column_stack((closing,np.cross(down,closing),down))
        R=frame@self.local.T
        current_R=d.site_xmat[self.site].reshape(3,3).copy()
        mid=d.geom_xpos[self.f].mean(0)
        offset=current_R.T@(mid-d.site_xpos[self.site])
        # Closed-hand footprint including both fingers and palm, in the
        # requested tool orientation. This is a conservative start clearance.
        hand=np.concatenate([transform(d,int(g),corners(m,int(g))) for g in [*self.f,self.palm]])
        hand=(hand-mid)@current_R@R.T
        pts=transform(d,self.tg,self.vertices)
        u=pts@forward
        transverse=closing
        v=pts@transverse
        zmin,zmax=pts[:,2].min(),pts[:,2].max()
        top=d.geom_xpos[self.table,2]+m.geom_size[self.table,2]
        z=max(zmin+height_fraction*(zmax-zmin),top+.008-hand[:,2].min())
        if z+hand[:,2].min()>zmax-.003:
            return finish("NO_SAFE_PUSH_HEIGHT")
        center=(u.min()-(hand@forward).max()-.015)*forward+((v.min()+v.max())/2)*transverse
        center[2]=z
        p=center-R@offset
        rec.update(push_start_tcp_m=p,planned_center_m=center,planned_height_m=float(z))
        goals=[("push_pre",p+[0,0,.10]),("push_descend",p)]
        steps=max(1,int(np.ceil(self.args.push_distance/.02)))
        goals += [(f"push_{i:02d}",p+forward*self.args.push_distance*i/steps)
                  for i in range(1,steps+1)]
        goals += [("withdraw",p+forward*self.args.push_distance+[0,0,.12])]
        q=d.qpos[self.q].copy(); sols=[]
        for name,pos in goals:
            q,pe,re,ok=self.ik(pos,R,q)
            rec["ik"][name]=dict(position_error_m=pe,rotation_error_rad=re,accepted=ok)
            if not ok: return finish("IK_FAILED_"+name.upper())
            sols.append((name,q.copy()))
        rec["stroke_finger_contact_steps"]=0
        rec["stroke_palm_without_bilateral_steps"]=0
        for name,q in sols:
            before_f=stats["any_finger_steps"]
            before_p=stats["palm_only_or_one_finger_steps"]
            reason=execute(name,q,0.,2.5 if name=="push_pre" else 1.5 if name in ("push_descend","withdraw") else .65)
            if name.startswith("push_") and name[5:].isdigit():
                rec["stroke_finger_contact_steps"]+=stats["any_finger_steps"]-before_f
                rec["stroke_palm_without_bilateral_steps"]+=stats["palm_only_or_one_finger_steps"]-before_p
            if reason: return finish(reason)
        reason=execute("return_home",self.home,.04,3.)
        if reason:return finish(reason)
        # Settle at the same arm home configuration used for direct evaluation.
        reason=execute("settle_after",self.home,.04,2.)
        if reason:return finish(reason)
        if not self.stable(): return finish("UNSTABLE_POST_STATE")
        return finish("INTERACTION_COMPLETE")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenes",nargs="+",default=SCENES)
    p.add_argument("--out",default="outputs/sr5_v11_push_grasp")
    p.add_argument("--yaw-count",type=int,default=12)
    p.add_argument("--local-per-yaw",type=int,default=2)
    p.add_argument("--grasp-budget",type=int,default=12)
    p.add_argument("--directions",type=int,default=4)
    p.add_argument("--heights",nargs="+",type=float,default=[.35,.75])
    p.add_argument("--push-distance",type=float,default=.09)
    p.add_argument("--close-ramp-s",type=float,default=.6)
    p.add_argument("--servo-profile",choices=["retuned","original"],default="retuned")
    args=p.parse_args()
    if not (1<=args.yaw_count<=36 and 0<=args.local_per_yaw<=12 and
            1<=args.grasp_budget<=100 and 1<=args.directions<=16 and
            all(0<h<1 for h in args.heights) and .02<=args.push_distance<=.15 and
            0<args.close_ramp_s<1):
        p.error("invalid experiment parameters")
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    rows=[];errors=[]
    def save():
        branches=[b for r in rows for b in r.get("branches",[])]
        known=[b for b in branches if b.get("after_label") is not None]
        eligible=[b for b in known if b["before_label"]==0]
        result=dict(protocol="paired_push_grasp_oracle_pilot_not_policy",config=vars(args),
            mujoco=mj.__version__,scenes_completed=len(rows),branches=len(branches),
            branches_with_grasp_label=len(known),eligible_failed_direct_branches=len(eligible),
            rescued_branches=sum(b["after_label"]==1 for b in eligible),
            degraded_branches=sum(b["before_label"]==1 and b["after_label"]==0 for b in known),
            interaction_statuses=dict(Counter(b["interaction_status"] for b in branches)),
            errors=errors,scenes=rows)
        dump(out/"summary.json",result)
        return result
    for scene in map(Path,args.scenes):
        try:
            a=BranchAudit(scene,args)
            reason,_,_=a.fresh()
            if reason or not a.stable(): raise RuntimeError("invalid initial state: "+str(reason))
            state=a.snapshot()
            folder=out/scene.stem; folder.mkdir(exist_ok=True)
            np.savez_compressed(folder/"initial_state.npz",integration_state=state)
            direct=a.evaluate_grasp(state,folder/"direct")
            row=dict(scene=str(scene),initial_pose=a.pose(),direct=direct,branches=[])
            rows.append(row)
            print("V11_DIRECT",json.dumps(dict(scene=str(scene),label=direct["label"],
                status=direct["status"],executed=direct["executed"]),default=serial),flush=True)
            for k,angle in enumerate(np.linspace(0,2*np.pi,args.directions,endpoint=False)):
                for h,height in enumerate(args.heights):
                    branch=folder/f"dir{k:02d}_height{h:02d}"; branch.mkdir(exist_ok=True)
                    b=dict(direction_index=k,height_fraction=height,before_label=direct["label"],
                           after_label=None,interaction_status="NOT_STARTED")
                    try:
                        info,after=a.push(state,angle,height,branch)
                        b.update(interaction_status=info["status"],translation_m=info["translation_m"],
                                 rotation_deg=info["rotation_deg"],
                                 stroke_finger_contact_steps=info.get("stroke_finger_contact_steps",0),
                                 stroke_palm_without_bilateral_steps=info.get("stroke_palm_without_bilateral_steps",0),
                                 meaningful_motion=bool(info["translation_m"]>=.01 or info["rotation_deg"]>=10.),
                                 push_trace=str(branch/"push_trace.json"))
                        if after is not None:
                            np.savez_compressed(branch/"post_state.npz",integration_state=after)
                            g=a.evaluate_grasp(after,branch/"grasp")
                            b.update(after_label=g["label"],after_status=g["status"],
                                     delta_label=g["label"]-direct["label"],
                                     grasp_summary=str(branch/"grasp"/"grasp_summary.json"))
                    except Exception as exc:
                        b.update(interaction_status="BRANCH_ERROR",error=str(exc))
                        traceback.print_exc()
                        errors.append(dict(scene=str(scene),branch=str(branch),error=str(exc)))
                    row["branches"].append(b)
                    dump(branch/"result.json",b)
                    save()
                    print("V11_BRANCH",json.dumps(dict(scene=str(scene),**b),default=serial),flush=True)
        except Exception as exc:
            errors.append(dict(scene=str(scene),error=str(exc)));traceback.print_exc()
            save()
    result=save()
    print("V11_SUMMARY",json.dumps({k:v for k,v in result.items() if k!="scenes"},default=serial),flush=True)
    return int(bool(errors))

if __name__=="__main__":
    raise SystemExit(main())
