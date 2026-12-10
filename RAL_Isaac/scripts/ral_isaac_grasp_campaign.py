#!/usr/bin/env python3
"""Resumable M3 pilot: independent Isaac jobs, real grasp verification only."""
import argparse, json, subprocess, sys, time
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--out",type=Path,required=True)
p.add_argument("--num-envs",type=int,default=4)
p.add_argument("--objects",nargs="+",default=["gomp_seen_005","gomp_seen_007","gomp_seen_006","gomp_seen_003","gomp_seen_009","gomp_seen_010"])
p.add_argument("--rounds",type=int,default=3)
p.add_argument("--all-train",action="store_true")
p.add_argument("--manifest",type=Path,default=(Path(__file__).resolve().parent.parent/"assets"/"gomp_manifest.json"))
p.add_argument("--keep-rgbd",action="store_true")
p.add_argument("--skip-asset",nargs="*",default=[])
p.add_argument("--seed",type=int,default=73)
p.add_argument("--device",default="cuda:0")
p.add_argument("--robot-urdf",default="../RAL_MuJoCo/RobotSR5/source/assembled_portable.urdf")
p.add_argument("--graspnet-python",default=str(Path.home()/"miniconda3/envs/ral/bin/python"))
p.add_argument("--jaw-effort",type=float,default=35.)
p.add_argument("--retry-fatal",action="store_true")
a=p.parse_args()
if a.all_train:
    a.objects=[r["object_id"] for r in json.loads(a.manifest.read_text())["objects"] if r["split"]=="train" and r["object_id"] not in a.skip_asset]
if not a.objects or a.rounds<1:raise ValueError("Empty campaign")
a.out.mkdir(parents=True,exist_ok=True)
script=Path(__file__).with_name("ral_isaac_sr5_grasp.py").resolve()
def save(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    tmp.replace(path)
def aggregate():
    jobs=[];positives=[]
    for d in sorted(a.out.glob("job_*")):
        f=d/"summary.json"
        if not f.exists():
            jobs.append(dict(job=d.name,status="ERROR_OR_INCOMPLETE"));continue
        j=json.loads(f.read_text())
        jobs.append(dict(job=d.name,status=j["status"],worlds=j["worlds"],observed=j.get("observation_ready",0),attempted=j.get("attempted",0),physical_success=j.get("physical_success",0)))
        for r in j.get("records",[]):
            if r.get("physical_success"):
                env=r["env"];cloud=d/"clouds"/f"env_{env:06d}.npz"
                if not cloud.exists():continue
                positives.append(dict(**r,job=d.name,pointcloud=str(cloud.resolve()),provider=j["provider"],seed=j.get("seed"),drop_mode=j.get("drop_mode"),formal_ready=False))
    save(a.out/"pilot_positive_bank.json",dict(protocol="ral_m3_pilot_positive_bank_v1",formal_ready=False,positive_count=len(positives),records=positives))
    result=dict(jobs=jobs,planned_worlds=len(a.objects)*a.rounds*a.num_envs,train_objects=a.objects,observed=sum(x.get("observed",0) for x in jobs),attempted=sum(x.get("attempted",0) for x in jobs),physical_success=len(positives),formal_ready=False)
    save(a.out/"campaign_summary.json",result)
    print("RAL_M3_CAMPAIGN",json.dumps({k:v for k,v in result.items() if k!="jobs"}),flush=True)
    return result
consecutive=0
for round_id in range(a.rounds):
    mode="identity" if round_id==0 else "yaw" if round_id%3==1 else "so3"
    for i,oid in enumerate(a.objects):
        d=a.out/f"job_{round_id:02d}_{oid}"
        d.mkdir(exist_ok=True)
        if (d/"summary.json").exists():continue
        if (d/"fatal.json").exists() and not a.retry_fatal:continue
        if (d/"fatal.json").exists():(d/"fatal.json").unlink()
        seed=a.seed+1000*round_id+i
        cmd=[sys.executable,str(script),"--robot-urdf",a.robot_urdf,"--headless","--enable_cameras","--device",a.device,"--num-envs",str(a.num_envs),"--object-id",oid,"--seed",str(seed),"--drop-mode",mode,"--jaw-effort",str(a.jaw_effort),"--graspnet-python",a.graspnet_python,"--out",str(d),"--exit-on-complete"]
        if a.keep_rgbd:cmd.append("--keep-rgbd")
        save(d/"launch.json",dict(command=cmd))
        print("RAL_M3_JOB_START",d.name,flush=True)
        t=time.time()
        with (d/"run.log").open("w") as log:
            rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
        save(d/"process.json",dict(returncode=rc,wall_seconds=time.time()-t))
        aggregate()
        if not (d/"summary.json").exists():consecutive+=1
        else:consecutive=0
        if consecutive>=2:
            print("RAL_M3_CAMPAIGN_STOP: two consecutive incomplete jobs; inspect fatal.json and run.log",flush=True)
            sys.exit(2)
aggregate()
