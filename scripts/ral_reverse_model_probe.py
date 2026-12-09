#!/usr/bin/env python3
"""Diagnose reverse bank CPU/GPU model mismatch without modifying any bank.
Run with the same PYTHONPATH as ral_reverse_ppo.py.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import mujoco as mj
from ral_reverse_bank import GoalAudit, model_signature
from ral_upstream_env_v4 import JointEnv
from ral_sr5_v9_grasp_audit import dump

FIELDS=("body_mass","body_inertia","body_pos","body_quat","geom_pos","geom_quat",
        "geom_size","geom_type","geom_friction","geom_solref","geom_solimp",
        "geom_priority","geom_condim","jnt_range","mesh_vert","mesh_face",
        "dof_damping","dof_frictionloss","actuator_gainprm","actuator_biasprm",
        "actuator_forcerange")
OPT=("enableflags","disableflags","timestep","solver","cone","integrator")

def compare(a,b):
    rows=[]
    for k in FIELDS:
        x,y=np.asarray(getattr(a,k)),np.asarray(getattr(b,k))
        if x.shape!=y.shape or x.dtype!=y.dtype or x.tobytes()!=y.tobytes():
            row=dict(field=k,cpu_shape=list(x.shape),gpu_shape=list(y.shape),
                     cpu_dtype=str(x.dtype),gpu_dtype=str(y.dtype))
            if x.shape==y.shape and x.size:
                diff=np.abs(x.astype(np.float64)-y.astype(np.float64))
                row.update(max_abs_difference=float(diff.max()),
                           different_elements=int(np.count_nonzero(x!=y)))
            rows.append(row)
    for k in OPT:
        x,y=getattr(a.opt,k),getattr(b.opt,k)
        if x!=y: rows.append(dict(field="opt."+k,cpu=float(x),gpu=float(y)))
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("outputs/ral_reverse_model_probe.json"))
    p.add_argument("--device",default="cuda:0")
    a=p.parse_args()
    cfg=json.loads((a.bank.parent.parent/"config.json").read_text())
    with np.load(a.bank,allow_pickle=False) as f:z={k:f[k] for k in f.files}
    cfg.update(strict_settle_only=True,push_distance=.09,servo_profile="retuned")
    cpu=GoalAudit(Path(str(z["scene"].item())),SimpleNamespace(**cfg))
    gpu=JointEnv(SimpleNamespace(device=a.device,envs=1,servo_profile="retuned",
               collision_mode="interaction",deep_contact_m=.008,no_graph=True),z)
    old=str(z["signature"].item())
    cs,gs=model_signature(cpu.m),model_signature(gpu.m)
    diffs=compare(cpu.m,gpu.m)
    status=("EXISTING_BANK_MATCH" if old==cs==gs else
            "REBUILD_BANK_SAME_RUNTIME" if cs==gs else "CURRENT_CPU_GPU_DIFFER")
    report=dict(status=status,mujoco_version=mj.__version__,mujoco_file=mj.__file__,
                mjwarp_file=gpu.mjw.__file__,warp_version=gpu.wp.__version__,
                bank=str(a.bank),bank_signature=old,current_cpu_signature=cs,
                current_gpu_signature=gs,field_differences=diffs,
                bank_goal_count=len(z["goals"]),bank_reverse_count=len(z["reverse_pool"]))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    dump(a.out,report)
    print("REVERSE_MODEL_PROBE",json.dumps(report),flush=True)
    return 0 if cs==gs else 2

if __name__=="__main__":
    raise SystemExit(main())
