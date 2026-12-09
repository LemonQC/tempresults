#!/usr/bin/env python3
"""V11.2 SR5 passive-contact physics calibration. No pushes or training.

Compare fixed-duration passive rollouts from the existing scene keyframes.
Do not modify scene XML, friction, mass, gravity, actuator settings or object
state. Numerical solver changes are explicitly named. The no-slip variant is
a diagnostic only, since it changes the effective friction constraint solve.
"""
import argparse
from pathlib import Path
from collections import Counter
import json
import traceback
from types import SimpleNamespace
import numpy as np
import mujoco as mj
from ral_sr5_v111_push_grasp import BranchAudit
from ral_sr5_v10_local_grasp import SCENES
from ral_sr5_v9_grasp_audit import dump, serial

PROFILES = ("v111_reference", "observer_isolated", "half_dt", "quarter_dt",
            "solver_high", "half_dt_solver_high", "noslip_diagnostic")

def name(m, kind, i):
    return mj.mj_id2name(m,kind,int(i)) or str(int(i))

def configure(a, profile):
    m=a.m
    if profile in ("half_dt","half_dt_solver_high"):
        m.opt.timestep *= .5
    elif profile=="quarter_dt":
        m.opt.timestep *= .25
    if profile in ("solver_high","half_dt_solver_high"):
        m.opt.iterations=max(150,int(m.opt.iterations))
        m.opt.tolerance=min(1e-10,float(m.opt.tolerance))
        m.opt.ls_iterations=max(50,int(m.opt.ls_iterations))
    if profile=="noslip_diagnostic":
        m.opt.noslip_iterations=max(20,int(m.opt.noslip_iterations))
    a.dt=float(m.opt.timestep)

def model_info(a):
    m,d=a.m,a.d
    def geom(g):
        return dict(name=name(m,mj.mjtObj.mjOBJ_GEOM,g),
            type=int(m.geom_type[g]),body_id=int(m.geom_bodyid[g]),
            friction=m.geom_friction[g].copy(),solref=m.geom_solref[g].copy(),
            solimp=m.geom_solimp[g].copy(),priority=int(m.geom_priority[g]),
            condim=int(m.geom_condim[g]),margin=float(m.geom_margin[g]),
            gap=float(m.geom_gap[g]),contype=int(m.geom_contype[g]),
            conaffinity=int(m.geom_conaffinity[g]),size=m.geom_size[g].copy(),
            position=d.geom_xpos[g].copy(),rotation=d.geom_xmat[g].copy())
    g_ids=np.where(m.geom_bodyid==a.obj)[0]
    pairs=[]
    for i in range(int(m.npair)):
        g1,g2=int(m.pair_geom1[i]),int(m.pair_geom2[i])
        if a.tg not in (g1,g2) and a.table not in (g1,g2):continue
        pairs.append(dict(geoms=[name(m,mj.mjtObj.mjOBJ_GEOM,g) for g in (g1,g2)],
            dim=int(m.pair_dim[i]),friction=m.pair_friction[i].copy(),
            solref=m.pair_solref[i].copy(),solimp=m.pair_solimp[i].copy()))
    return dict(mujoco=mj.__version__,timestep=float(m.opt.timestep),
        gravity=m.opt.gravity.copy(),wind=m.opt.wind.copy(),
        density=float(m.opt.density),viscosity=float(m.opt.viscosity),
        integrator=int(m.opt.integrator),solver=int(m.opt.solver),cone=int(m.opt.cone),
        iterations=int(m.opt.iterations),ls_iterations=int(m.opt.ls_iterations),
        tolerance=float(m.opt.tolerance),noslip_iterations=int(m.opt.noslip_iterations),
        enableflags=int(m.opt.enableflags),disableflags=int(m.opt.disableflags),
        object_mass=float(m.body_mass[a.obj]),object_inertia=m.body_inertia[a.obj].copy(),
        object_gravcomp=float(m.body_gravcomp[a.obj]),
        object_damping=m.dof_damping[a.obj_v:a.obj_v+6].copy(),
        object_frictionloss=m.dof_frictionloss[a.obj_v:a.obj_v+6].copy(),
        object_armature=m.dof_armature[a.obj_v:a.obj_v+6].copy(),
        target_geoms=[geom(int(g)) for g in g_ids],table=geom(a.table),
        explicit_contact_pairs=pairs,servo_profile=a.profile,
        qfrc_applied=d.qfrc_applied.copy(),xfrc_applied=d.xfrc_applied.copy())

def inspect(a, d):
    old=a.d
    a.d=d
    try:
        result=a.state_metrics()
        result["all_finite"]=bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())
        result["qfrc_applied_max"]=float(np.abs(d.qfrc_applied).max())
        result["xfrc_applied_max"]=float(np.abs(d.xfrc_applied).max())
        contacts=[]
        for i,c in enumerate(d.contact):
            if a.tg not in (int(c.geom1),int(c.geom2)):continue
            force=np.zeros(6)
            mj.mj_contactForce(a.m,d,i,force)
            contacts.append(dict(geoms=[name(a.m,mj.mjtObj.mjOBJ_GEOM,g)
                    for g in (c.geom1,c.geom2)],dist_m=float(c.dist),
                position_m=c.pos.copy(),normal=c.frame[:3].copy(),
                dim=int(c.dim),friction=c.friction.copy(),force_local=force))
        result["target_contacts"]=contacts
        return result
    finally:
        a.d=old

def window_metrics(samples):
    P=np.array([x["position_m"] for x in samples])
    Q=np.array([x["quaternion_wxyz"] for x in samples])
    Q=Q/np.maximum(np.linalg.norm(Q,axis=1,keepdims=True),1e-12)
    angles=np.degrees(2*np.arccos(np.clip(np.abs(Q@Q[0]),0,1)))
    lv=np.array([x["linear_speed_m_s"] for x in samples])
    av=np.array([x["angular_speed_rad_s"] for x in samples])
    span=float(np.linalg.norm(np.ptp(P,axis=0)))
    end=float(np.linalg.norm(P[-1]-P[0]))
    angle=float(angles.max())
    support=float(np.mean([x["table_supported"] for x in samples]))
    geom=all(x["geometry_ok"] and x["all_finite"] for x in samples)
    robot=any(x["robot_target_or_table_contact"] for x in samples)
    home=max(x["home_tracking_rad"] for x in samples)
    pose_ok=geom and not robot and support>=.8 and home<=.02 and span<=.001 and angle<=.5
    strict=pose_ok and lv.max()<.015 and av.max()<.10
    bounded=pose_ok and lv.max()<.10 and av.max()<1.
    return dict(duration_s=float(samples[-1]["time_s"]-samples[0]["time_s"]),
        position_span_m=span,net_displacement_m=end,max_angle_deg=angle,
        linear_max=float(lv.max()),angular_max=float(av.max()),
        linear_rms=float(np.sqrt(np.mean(lv**2))),angular_rms=float(np.sqrt(np.mean(av**2))),
        support_fraction=support,geometry_all_ok=geom,robot_contact=robot,
        home_max_error_rad=home,strict=bool(strict),pose_bounded=bool(bounded))

def run(scene, profile, args, folder):
    folder.mkdir(parents=True,exist_ok=True)
    # Only fields used by the inherited physical controller/geometry observer.
    a=BranchAudit(scene,SimpleNamespace(servo_profile="retuned"))
    configure(a,profile)
    a.reset()
    info=model_info(a)
    dump(folder/"model.json",info)
    # Match V111: 2 s passive pre-settle using the original inherited move.
    reason,_,_=a.fresh()
    if reason:
        return dict(scene=str(scene),profile=profile,status="PRESETTLE_"+reason)
    m,d=a.m,a.d
    scratch=mj.MjData(m)
    state=np.zeros(mj.mj_stateSize(m,a.spec))
    samples=[]
    n=max(1,round(args.duration/a.dt))
    stride=max(1,round(.01/a.dt))
    aborted=None
    for i in range(1,n+1):
        a.ctrl(a.home,.04)
        mj.mj_step(m,d)
        if not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
            aborted="NONFINITE";break
        if i%stride and i!=n:continue
        if profile=="v111_reference":
            # Original V111 mutates the live data by forwarding it to observe.
            mj.mj_forward(m,d)
            obs=d
        else:
            # Observe a copy of full integration state; no live extra forward.
            mj.mj_getState(m,d,state,a.spec)
            mj.mj_setState(m,scratch,state,a.spec)
            mj.mj_forward(m,scratch)
            obs=scratch
        x=inspect(a,obs)
        samples.append(x)
        if x["robot_target_or_table_contact"]:
            aborted="UNEXPECTED_ROBOT_CONTACT";break
    result=dict(scene=str(scene),profile=profile,model_file=str(folder/"model.json"),
                samples=len(samples),status=aborted or "COMPLETE")
    if len(samples)>=2:
        last=samples[-1]["time_s"]
        result["full"]=window_metrics(samples)
        result["last_2s"]=window_metrics([x for x in samples if x["time_s"]>=last-2.01])
        result["last_5s"]=window_metrics([x for x in samples if x["time_s"]>=last-5.01])
        result["start_position_m"]=samples[0]["position_m"]
        result["end_position_m"]=samples[-1]["position_m"]
        result["max_external_force_array"]=max(max(x["qfrc_applied_max"],x["xfrc_applied_max"]) for x in samples)
        result["strict_pass"]=bool(not aborted and result["last_2s"]["strict"] and result["last_5s"]["strict"])
        result["bounded_pass"]=bool(not aborted and result["last_2s"]["pose_bounded"] and result["last_5s"]["pose_bounded"])
    else:
        result.update(strict_pass=False,bounded_pass=False)
    dump(folder/"trace.json",dict(result=result,samples=samples))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenes",nargs="+",default=SCENES)
    p.add_argument("--profiles",nargs="+",choices=PROFILES,default=list(PROFILES))
    p.add_argument("--duration",type=float,default=10.)
    p.add_argument("--out",default="outputs/sr5_v112_physics")
    args=p.parse_args()
    if args.duration<5.1:p.error("duration must be >= 5.1 s")
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    def save():
        table={}
        for profile in args.profiles:
            rs=[r for r in rows if r["profile"]==profile]
            table[profile]=dict(requested=len(args.scenes),executed=len(rs),
                strict=sum(r.get("strict_pass",False) for r in rs),
                bounded=sum(r.get("bounded_pass",False) for r in rs),
                statuses=dict(Counter(r["status"] for r in rs)))
        dump(out/"summary.json",dict(protocol="passive_physics_calibration_not_policy",
            config=vars(args),profiles=table,trials=rows))
        return table
    for profile in args.profiles:
        for scene in map(Path,args.scenes):
            try:
                row=run(scene,profile,args,out/profile/scene.stem)
            except Exception as e:
                traceback.print_exc()
                row=dict(scene=str(scene),profile=profile,status="ERROR",error=str(e))
            rows.append(row)
            save()
            print("V112_TRIAL",json.dumps(row,default=serial),flush=True)
    print("V112_SUMMARY",json.dumps(save()),flush=True)
    return int(any(r["status"]=="ERROR" for r in rows))
if __name__=="__main__":
    raise SystemExit(main())
