#!/usr/bin/env python3
"""Resumable mixed-asset state collection campaign; one Isaac process per group.

Group membership is fixed. Increase --rounds on the same output to extend the
dataset without recollecting committed rounds. The root banks contain links
to the original RGB-D and point cloud files, never copies or pseudo-labels.
"""
import argparse,json,subprocess,sys,time
from pathlib import Path
from ral_isaac_manifest import read,write,sha
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--out",type=Path,required=True)
p.add_argument("--manifest",type=Path,default=(Path(__file__).resolve().parent.parent/"assets"/"gomp_manifest.json"))
p.add_argument("--contract",type=Path,default=Path("assets/sr5_contract.json"))
p.add_argument("--objects",nargs="+")
p.add_argument("--skip-asset",nargs="*",default=[])
p.add_argument("--group-size",type=int,default=8)
p.add_argument("--replicas",type=int,default=2)
p.add_argument("--rounds",type=int,default=20)
p.add_argument("--reverse-per-positive",type=int,default=2)
p.add_argument("--top-k",type=int,default=10)
p.add_argument("--settle-window-s",type=float,default=2.)
p.add_argument("--settle-timeout-s",type=float,default=12.)
p.add_argument("--settle-linear-mps",type=float,default=.01)
p.add_argument("--settle-angular-radps",type=float,default=.08)
p.add_argument("--settle-position-m",type=float,default=.002)
p.add_argument("--settle-angle-deg",type=float,default=2.)
p.add_argument("--min-hard-attempts",type=int,default=2)
p.add_argument("--infer-batch-size",type=int,default=2)
p.add_argument("--min-down",type=float,default=.25)
p.add_argument("--jaw-effort",type=float,default=35.)
p.add_argument("--width",type=int,default=640)
p.add_argument("--height",type=int,default=480)
p.add_argument("--seed",type=int,default=73)
p.add_argument("--device",default="cuda:0")
p.add_argument("--robot-urdf",default="../RAL_MuJoCo/RobotSR5/source/assembled_portable.urdf")
p.add_argument("--graspnet-python",default=str(Path.home()/"miniconda3/envs/ral/bin/python"))
p.add_argument("--asset-root",type=Path)
p.add_argument("--graspnet-root",type=Path)
p.add_argument("--graspnet-checkpoint",type=Path)
p.add_argument("--node-id")
p.add_argument("--points-only",action="store_true")
p.add_argument("--grasp-controller",choices=["legacy","fast","joint"],default="legacy")
p.add_argument("--candidate-policy",choices=["vertical","score"],default="score")
p.add_argument("--drop-mode",choices=["identity","so3","support"],default="identity")
p.add_argument("--archive-mode",choices=["key","full","labeled"],default="key")
p.add_argument("--robot-dynamics",choices=["original","gomp"],default="original")
p.add_argument("--graspnet-collision-thresh",type=float,default=.01)
p.add_argument("--retry-fatal",action="store_true")
a=p.parse_args()
if min(a.group_size,a.replicas,a.rounds,a.top_k,a.min_hard_attempts,a.infer_batch_size)<1 or a.group_size*a.replicas>32:raise ValueError("Invalid batch budget")
if not 1<=a.top_k<=10 or a.min_hard_attempts>a.top_k:raise ValueError("Use at most ten candidates")
if not (a.settle_timeout_s>=a.settle_window_s>=.5 and min(a.settle_linear_mps,a.settle_angular_radps,a.settle_position_m,a.settle_angle_deg)>0):raise ValueError("Invalid settling protocol")
manifest=read(a.manifest)
seen=[x["object_id"] for x in manifest["objects"] if x["split"]=="train"]
ids=a.objects or seen
if len(set(ids))!=len(ids) or not set(ids)<=set(seen):raise ValueError("Only distinct seen objects are allowed")
ids=[x for x in ids if x not in a.skip_asset]
if not ids:raise ValueError("No objects selected")
groups=[ids[i:i+a.group_size] for i in range(0,len(ids),a.group_size)]
a.out.mkdir(parents=True,exist_ok=True)
config=dict(protocol="ral_state_campaign_v1",manifest_sha256=sha(a.manifest),contract_sha256=sha(a.contract),objects=ids,
            skipped=a.skip_asset,groups=groups,replicas=a.replicas,seed=a.seed,top_k=a.top_k,min_hard_attempts=a.min_hard_attempts,
            reverse_per_positive=a.reverse_per_positive,infer_batch_size=a.infer_batch_size,min_down=a.min_down,jaw_effort=a.jaw_effort,
            width=a.width,height=a.height,keep_rgbd=not a.points_only,robot_urdf=str(Path(a.robot_urdf).resolve()),
            grasp_input="wrist_only_rgbd",candidate_policy=a.candidate_policy,grasp_controller=a.grasp_controller,drop_mode=a.drop_mode,archive_mode=a.archive_mode,robot_dynamics=a.robot_dynamics,graspnet_collision_thresh=a.graspnet_collision_thresh,settle_window_s=a.settle_window_s,settle_timeout_s=a.settle_timeout_s,
            settle_linear_mps=a.settle_linear_mps,settle_angular_radps=a.settle_angular_radps,settle_position_m=a.settle_position_m,settle_angle_deg=a.settle_angle_deg)
for key in ("asset_root","graspnet_root","graspnet_checkpoint","node_id"):
    v=getattr(a,key)
    if v is not None:config[key]=str(v.resolve()) if isinstance(v,Path) else v
if a.graspnet_checkpoint is not None:config["checkpoint_sha256"]=sha(a.graspnet_checkpoint)
cf=a.out/"campaign_config.json"
if cf.exists() and read(cf)!=config:raise RuntimeError("Campaign settings changed; use a new output directory")
write(cf,config)
def aggregate():
    report=dict(status="COLLECTING",formal_ready=False,planned_random_drops=len(ids)*a.replicas*a.rounds,
                objects=len(ids),requested_rounds_per_group=a.rounds,groups=[],object_counts={})
    banks={k:[] for k in ("positive_bank","hard_state_bank","unknown_bank","transition_bank")}
    for i,group in enumerate(groups):
        d=a.out/f"group_{i:02d}"
        sf=d/"summary.json"
        # Rebuild the global index from committed rounds, even if the per-group
        # periodic summary is behind due to an interrupted run.
        files=sorted((d/"rounds").glob("round_*.json"))
        counts={oid:dict(positive=0,hard=0,unknown=0,reverse=0) for oid in group}
        paired=0;states=0
        for f in files:
            rr=read(f)
            for rec in rr["states"]:
                rec=dict(rec);rec["dataset_group"]=d.name
                if rec.get("cloud"):rec["cloud"]=d.name+"/"+rec["cloud"]
                rec["views"]={k:d.name+"/"+v for k,v in rec.get("views",{}).items()}
                label=rec["label"];c=counts[rec["object_id"]]
                if label=="POSITIVE":key="positive_bank";c["positive"]+=1
                elif label=="HARD_BOUNDED":key="hard_state_bank";c["hard"]+=1;paired+=int(rec["source"]=="physical_reverse")
                else:key="unknown_bank";c["unknown"]+=1
                c["reverse"]+=int(rec["source"]=="physical_reverse")
                banks[key].append(rec);states+=1
            for tr in rr["transitions"]:
                tr=dict(tr);tr["trace"]=d.name+"/"+tr["trace"];tr["dataset_group"]=d.name
                banks["transition_bank"].append(tr)
        old=read(sf).get("object_counts",{}) if sf.exists() else {}
        for oid,c in counts.items():
            for key in ("unique_positive_bins","unique_hard_bins"):
                if key in old.get(oid,{}):c[key]=old[oid][key]
        report["object_counts"].update(counts)
        report["groups"].append(dict(group=d.name,objects=group,rounds_completed=len(files),states=states,paired_hard=paired,
            status="COMPLETE" if len(files)>=a.rounds else "ERROR_OR_INCOMPLETE" if (d/"fatal.json").exists() else "PENDING"))
    for k,records in banks.items():write(a.out/(k+".json"),dict(protocol="ral_state_bank_v1",formal_ready=False,records=records))
    report.update(positive=len(banks["positive_bank"]),hard=len(banks["hard_state_bank"]),unknown=len(banks["unknown_bank"]),
                  transitions=len(banks["transition_bank"]),paired_hard=sum(g["paired_hard"] for g in report["groups"]),
                  completed_random_drops=sum(len(g["objects"])*a.replicas*g["rounds_completed"] for g in report["groups"]))
    if all(g["status"]=="COMPLETE" for g in report["groups"]):report["status"]="COLLECTION_COMPLETE"
    report["objects_with_both_labels"]=[oid for oid,c in report["object_counts"].items() if c["positive"]>0 and c["hard"]>0]
    report["label_yield"]=(report["positive"]+report["hard"])/max(1,report["positive"]+report["hard"]+report["unknown"])
    write(a.out/"campaign_summary.json",report)
    print("RAL_STATE_CAMPAIGN",json.dumps({k:v for k,v in report.items() if k not in ("groups","object_counts")}),flush=True)
    return report
script=Path(__file__).with_name("ral_isaac_state_collect.py").resolve()
consecutive=0
aggregate()
for i,group in enumerate(groups):
    d=a.out/f"group_{i:02d}";d.mkdir(exist_ok=True)
    if len(list((d/"rounds").glob("round_*.json")))>=a.rounds:continue
    if (d/"fatal.json").exists():
        if not a.retry_fatal:
            print("RAL_GROUP_SKIPPED_FATAL",d.name,flush=True);continue
        (d/"fatal.json").unlink()
    cmd=[sys.executable,str(script),"--robot-urdf",a.robot_urdf,"--manifest",str(a.manifest),"--contract",str(a.contract),
         "--objects",*group,"--num-envs",str(len(group)*a.replicas),"--rounds",str(a.rounds),"--top-k",str(a.top_k),
         "--min-hard-attempts",str(a.min_hard_attempts),"--reverse-per-positive",str(a.reverse_per_positive),
         "--infer-batch-size",str(a.infer_batch_size),"--min-down",str(a.min_down),"--jaw-effort",str(a.jaw_effort),
         "--width",str(a.width),"--height",str(a.height),"--seed",str(a.seed+i*1000003),"--graspnet-python",a.graspnet_python,
         "--reference-camera","wrist","--candidate-policy",a.candidate_policy,"--grasp-controller",a.grasp_controller,"--robot-dynamics",a.robot_dynamics,"--graspnet-collision-thresh",str(a.graspnet_collision_thresh),"--drop-mode",a.drop_mode,"--archive-mode",a.archive_mode,"--settle-window-s",str(a.settle_window_s),"--settle-timeout-s",str(a.settle_timeout_s),
         "--settle-linear-mps",str(a.settle_linear_mps),"--settle-angular-radps",str(a.settle_angular_radps),"--settle-position-m",str(a.settle_position_m),"--settle-angle-deg",str(a.settle_angle_deg),
         "--headless","--enable_cameras","--device",a.device,"--out",str(d),"--exit-on-complete"]
    for key in ("asset_root","graspnet_root","graspnet_checkpoint"):
        v=getattr(a,key)
        if v is not None:cmd.extend(["--"+key.replace("_","-"),str(v.resolve())])
    if (d/"collection_config.json").exists():cmd.append("--resume")
    if a.points_only:cmd.append("--points-only")
    write(d/"launch.json",dict(command=cmd))
    print("RAL_GROUP_START",d.name,"objects",len(group),"worlds",len(group)*a.replicas,flush=True)
    start=time.time()
    with (d/"run.log").open("a") as log:rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
    write(d/"process.json",dict(returncode=rc,wall_seconds=time.time()-start))
    aggregate()
    if rc:consecutive+=1
    else:consecutive=0
    if consecutive>=2:
        print("RAL_CAMPAIGN_STOP_TWO_GROUP_FAILURES",flush=True);sys.exit(2)
report=aggregate()
sys.exit(0 if report["status"]=="COLLECTION_COMPLETE" else 2)
