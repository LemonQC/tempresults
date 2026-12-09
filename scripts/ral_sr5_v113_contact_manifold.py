#!/usr/bin/env python3
"""SR5 V11.3: isolate mesh-box contact manifold configuration.

Reuse the V11.2 passive test exactly (same duration, observer isolation,
geometry, friction, mass, actuator configuration, timestep and criteria).
Only explicitly named collision/constraint options change. Never change XML.
The condim and cone variants are diagnostic, not accepted physical calibration.
"""
import argparse
from pathlib import Path
from collections import Counter
import json
import traceback
import numpy as np
import mujoco as mj
import ral_sr5_v112_physics_calibration as base
from ral_sr5_v9_grasp_audit import dump, serial

PROFILES = (
    "observer_isolated",
    "multiccd",
    "nativeccd",
    "native_multiccd",
    "multiccd_elliptic",
    "multiccd_condim4",
    "native_multiccd_condim4",
)

def flag(m, suffix, enabled):
    """3.2.3 uses enable bits; later releases may use disable bits."""
    en = getattr(mj.mjtEnableBit, "mjENBL_"+suffix, None)
    dis = getattr(mj.mjtDisableBit, "mjDSBL_"+suffix, None)
    if en is not None:
        bit = int(en)
        m.opt.enableflags = (int(m.opt.enableflags)|bit) if enabled else (int(m.opt.enableflags)&~bit)
    elif dis is not None:
        bit = int(dis)
        m.opt.disableflags = (int(m.opt.disableflags)&~bit) if enabled else (int(m.opt.disableflags)|bit)
    else:
        raise RuntimeError("MuJoCo "+mj.__version__+" lacks flag "+suffix)

def configure(a, profile):
    if profile not in PROFILES:
        raise ValueError("unknown profile: "+profile)
    m=a.m
    flag(m,"MULTICCD","multiccd" in profile)
    flag(m,"NATIVECCD","native" in profile)
    if "elliptic" in profile:
        m.opt.cone=int(mj.mjtCone.mjCONE_ELLIPTIC)
    if "condim4" in profile:
        # Diagnostic only: activates torsional friction using existing values.
        # This may affect target-finger contacts too; never use for training
        # until material/contact parameters are separately validated.
        m.geom_condim[a.tg]=4
        m.geom_condim[a.table]=4
        for i in range(int(m.npair)):
            pair={int(m.pair_geom1[i]),int(m.pair_geom2[i])}
            if pair=={a.tg,a.table}:
                m.pair_dim[i]=4
    a.dt=float(m.opt.timestep)

def count_manifold(trace_path):
    samples=json.loads(trace_path.read_text())["samples"]
    counts=[]
    min_dist=[]
    normals=[]
    dims=Counter()
    for sample in samples:
        cs=[c for c in sample["target_contacts"] if
            set(c["geoms"])=={"tabletop","target_geom"} and c["dist_m"]<=.002]
        counts.append(len(cs))
        if cs: min_dist.append(min(c["dist_m"] for c in cs))
        for c in cs:
            normals.append(abs(c["normal"][2]))
            dims[str(c["dim"])]+=1
    return dict(table_contact_count_histogram=dict(Counter(counts)),
        mean_contact_count=float(np.mean(counts)) if counts else None,
        multi_contact_frame_fraction=float(np.mean(np.array(counts)>=2)) if counts else None,
        min_abs_normal_z=float(min(normals)) if normals else None,
        max_penetration_m=max(0.,-min(min_dist)) if min_dist else None,
        observed_contact_dims=dict(dims))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenes",nargs="+",default=base.SCENES)
    p.add_argument("--profiles",nargs="+",choices=PROFILES,default=list(PROFILES))
    p.add_argument("--duration",type=float,default=10.)
    p.add_argument("--out",default="outputs/sr5_v113_contact_manifold")
    args=p.parse_args()
    if args.duration<5.1:p.error("duration must be >=5.1 seconds")
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    # Only override the numerical profile; all rollout mechanics and
    # strict/pose-bounded stability tests are inherited unchanged.
    base.configure=configure
    rows=[]
    def save():
        stats={}
        for profile in args.profiles:
            rs=[r for r in rows if r["profile"]==profile]
            valid=[r for r in rs if r["status"]=="COMPLETE" and "full" in r]
            stats[profile]=dict(requested=len(args.scenes),completed=len(valid),
                strict=sum(r.get("strict_pass",False) for r in valid),
                bounded=sum(r.get("bounded_pass",False) for r in valid),
                statuses=dict(Counter(r["status"] for r in rs)),
                mean_net_drift_m=float(np.mean([r["full"]["net_displacement_m"] for r in valid])) if valid else None,
                max_net_drift_m=max((r["full"]["net_displacement_m"] for r in valid),default=None),
                mean_multi_contact_frame_fraction=float(np.mean([r["multi_contact_frame_fraction"] for r in valid])) if valid else None)
        dump(out/"summary.json",dict(protocol="passive_contact_manifold_calibration_not_policy",
            config=vars(args),profiles=stats,trials=rows))
        return stats
    for profile in args.profiles:
        for scene in map(Path,args.scenes):
            folder=out/profile/scene.stem
            try:
                row=base.run(scene,profile,args,folder)
                if (folder/"trace.json").exists():
                    row.update(count_manifold(folder/"trace.json"))
            except Exception as e:
                traceback.print_exc()
                row=dict(scene=str(scene),profile=profile,status="ERROR",error=str(e))
            rows.append(row)
            save()
            print("V113_TRIAL",json.dumps(row,default=serial),flush=True)
    print("V113_SUMMARY",json.dumps(save()),flush=True)
    return int(any(r["status"]=="ERROR" for r in rows))
if __name__=="__main__":
    raise SystemExit(main())
