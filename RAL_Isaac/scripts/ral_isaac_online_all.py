#!/usr/bin/env python3
"""All seen assets, round-robin online discovery and one shared teacher/student.

Run in the existing Isaac environment. One process per visit, a shared policy
checkpoint passed to the next visit. Group-specific banks and visual shards
remain on disk. Only committed rounds count. No unseen assets enter training.
"""
import argparse, json, os, sys, subprocess, time, shutil
from pathlib import Path
from ral_isaac_manifest import read,write,sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--manifest",type=Path,default=(Path(__file__).resolve().parent.parent/"assets"/"gomp_manifest.json"))
    p.add_argument("--contract",type=Path,default=Path("assets/sr5_contract.json"))
    p.add_argument("--robot-urdf",default="../RAL_MuJoCo/RobotSR5/source/assembled_portable.urdf")
    p.add_argument("--graspnet-python",default=str(Path.home()/"miniconda3/envs/ral/bin/python"))
    p.add_argument("--graspnet-root",default="../RAL_MuJoCo/third_party/graspnet-baseline")
    p.add_argument("--graspnet-checkpoint",default="../RAL_MuJoCo/third_party/graspnet-baseline/checkpoint-rs.tar")
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--group-size",type=int,default=8)
    p.add_argument("--replicas",type=int,default=2)
    p.add_argument("--rounds",type=int,default=120,help="Total discovery rounds per group")
    p.add_argument("--visit-rounds",type=int,default=12)
    p.add_argument("--top-k",type=int,default=10)
    p.add_argument("--reverse-per-positive",type=int,default=1)
    p.add_argument("--min-hard-attempts",type=int,default=2)
    p.add_argument("--min-positive",type=int,default=2)
    p.add_argument("--hard-separation-deg",type=float,default=15.)
    p.add_argument("--easy-screen-count",type=int,default=24)
    p.add_argument("--easy-recheck-every",type=int,default=10)
    p.add_argument("--case-envs",type=int,default=0,help="Number of audit-video worlds per selected batch")
    p.add_argument("--case-rounds",type=int,default=2,help="Record early discovery/perturbation rounds per group")
    p.add_argument("--case-ppo-rounds",type=int,default=2,help="Record first admitted PPO attempts per group")
    p.add_argument("--case-fps",type=int,default=15)
    p.add_argument("--grasp-controller",choices=["legacy","fast"],default="legacy",help="Fast sparse closed-loop trajectory controller; validate against legacy")
    p.add_argument("--grasp-control-stride",type=int,default=2,help="Physics ticks per IK update in fast grasp controller")
    p.add_argument("--archive-mode",choices=["key","full"],default="key")
    p.add_argument("--visual-archive",choices=["all","none"],default="none")
    p.add_argument("--settle-window-s",type=float,default=2.)
    p.add_argument("--settle-timeout-s",type=float,default=12.)
    p.add_argument("--min-down",type=float,default=0.)
    p.add_argument("--jaw-effort",type=float,default=35.)
    p.add_argument("--horizon",type=int,default=24)
    p.add_argument("--substeps",type=int,default=32)
    p.add_argument("--visual-points",type=int,default=512)
    p.add_argument("--infer-batch-size",type=int,default=2)
    p.add_argument("--policy-lr",type=float,default=3e-4)
    p.add_argument("--width",type=int,default=640)
    p.add_argument("--height",type=int,default=480)
    p.add_argument("--seed",type=int,default=73)
    p.add_argument("--online-perturb",choices=["reset","physical"],default="reset")
    p.add_argument("--max-visits",type=int,default=0,help="Optional cap for this invocation; zero runs all remaining visits")
    a=p.parse_args()
    if min(a.group_size,a.replicas,a.rounds,a.visit_rounds,a.top_k,a.min_positive,a.easy_recheck_every,a.infer_batch_size)<1 or a.group_size*a.replicas>32 or not 1<=a.min_hard_attempts<=a.top_k<=10:
        raise ValueError("Invalid collection budget; current camera backend supports at most 32 worlds")
    if a.rounds%a.visit_rounds:raise ValueError("--rounds must be a multiple of --visit-rounds (also when extending)")
    if min(a.case_envs,a.case_rounds,a.case_ppo_rounds)<0 or not 1<=a.case_fps<=80:raise ValueError("Invalid case recording budget")
    if not 1<=a.grasp_control_stride<=4:raise ValueError("Invalid grasp control stride")
    if a.case_envs and not shutil.which("ffmpeg"):raise RuntimeError("ffmpeg is required for case videos")
    m=read(a.manifest)
    seen=sorted([x for x in m["objects"] if x["split"]=="train"],key=lambda x:x["object_id"])
    unseen=[x for x in m["objects"] if x["split"]=="unseen"]
    if len(seen)!=66 or len(unseen)!=20 or len({x["object_id"] for x in seen+unseen})!=86:
        raise RuntimeError("Expected frozen GOMP 66 seen + 20 unseen asset manifest")
    if any(not x.get("source_sha256") or not Path(x["usd_path"]).is_file() for x in seen):
        raise RuntimeError("At least one training USD is missing; do not silently drop assets")
    # Spread YCB / GraspFactory / DGN across visits rather than training on a
    # long block of one asset family. All IDs remain in the schedule.
    families={}
    for x in seen:families.setdefault(x["usd_relpath"].split("/")[0],[]).append(x["object_id"])
    rng=__import__("random").Random(a.seed)
    for v in families.values():rng.shuffle(v)
    ids=[]
    while any(families.values()):
        for k in sorted(families):
            if families[k]:ids.append(families[k].pop())
    groups=[ids[i:i+a.group_size] for i in range(0,len(ids),a.group_size)]
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items() if k not in ("rounds","max_visits","out","case_envs","case_rounds","case_ppo_rounds","case_fps","archive_mode","visual_archive")}
    cfg.update(protocol="ral_online_all_seen_v1",manifest_sha256=sha(a.manifest),contract_sha256=sha(a.contract),
               graspnet_checkpoint_sha256=sha(Path(a.graspnet_checkpoint)),groups=groups,unseen=[x["object_id"] for x in unseen])
    cf=a.out/"campaign_config.json";lf=a.out/"schedule.json"
    if cf.exists() and read(cf)!=cfg:raise RuntimeError("Frozen settings differ; use a new output folder")
    write(cf,cfg)
    ledger=read(lf) if lf.exists() else dict(completed=[],active=None,shared_checkpoint=None)
    visits=ledger["completed"]
    if len(visits)>a.rounds//a.visit_rounds*len(groups):raise RuntimeError("Cannot shrink completed schedule")
    def summary():
        totals=dict(positive=0,hard_bounded=0,unknown=0,ppo_samples=0,visual_samples=0,archived_visual_samples=0,ppo_updates=0,random_requested=0)
        objects={oid:dict(positive=0,hard_bounded=0,unknown=0,stable_random=0,ppo_terminal_success=0) for oid in ids}
        gs=[];latest=ledger.get("shared_checkpoint")
        for i,g in enumerate(groups):
            d=a.out/f"group_{i:02d}";fs=sorted((d/"rounds").glob("round_*.json"))
            for f in fs:
                rr=read(f);totals["random_requested"]+=rr.get("random_requested",len(g)*a.replicas)
                u=rr.get("online_update") or {}
                count=int(u.get("ppo_samples",0));totals["ppo_samples"]+=count
                totals["ppo_updates"]+=int(count>0)
                totals["visual_samples"]+=int(u.get("visual_samples_this_update",0))
                totals["archived_visual_samples"]+=int(u.get("archived_visual_samples_this_update",0))
                for b in rr["states"]:
                    c=objects[b["object_id"]]
                    key="positive" if b["label"]=="POSITIVE" else "hard_bounded" if b["label"]=="HARD_BOUNDED" else "unknown"
                    totals[key]+=1;c[key]+=1
                    c["stable_random"]+=int(b["source"]=="random_drop")
                    c["ppo_terminal_success"]+=int(b["source"]=="ppo_terminal" and key=="positive")
            screen=d/"object_screening.json"
            if screen.exists() and fs:
                sc=read(screen)
                if sc["round"]<=int(fs[-1].stem.split("_")[-1]):
                    for oid,b in sc["objects"].items():objects[oid]["screening"]=b
            gs.append(dict(group=d.name,objects=g,rounds_completed=len(fs),target_rounds=a.rounds))
        report=dict(status="RUNNING",formal_ready=False,train_objects=66,unseen_objects=20,groups=gs,
                    visits_completed=len(visits),visits_total=a.rounds//a.visit_rounds*len(groups),active_visit=ledger.get("active"),
                    shared_checkpoint=latest,planned_random_drop_upper_bound=66*a.replicas*a.rounds,
                    observed_objects=sum(c["stable_random"]>0 for c in objects.values()),object_counts=objects,**totals)
        report["pose_sensitive_candidates"]=sum(c.get("screening",{}).get("status")=="POSE_SENSITIVE_CANDIDATE" for c in objects.values())
        report["easy_screened"]=sum(c.get("screening",{}).get("status")=="NO_HARD_OBSERVED" for c in objects.values())
        if len(visits)==report["visits_total"] and ledger["active"] is None:report["status"]="BUDGET_COMPLETE"
        write(a.out/"dataset_index.json",dict(protocol="ral_online_dataset_index_v1",groups=[dict(group=g["group"],objects=g["objects"],round_records=g["group"]+"/rounds",positive_bank=g["group"]+"/positive_bank.json",hard_bank=g["group"]+"/hard_state_bank.json",unknown_bank=g["group"]+"/unknown_bank.json",visual_shards=g["group"]+"/visual_shards") for g in gs if g["rounds_completed"]],paths_relative_to="campaign root; state record paths relative to their group",formal_ready=False))
        write(a.out/"campaign_summary.json",report)
        print("RAL_ALL_ONLINE",json.dumps({k:v for k,v in report.items() if k not in ("groups","object_counts")}),flush=True)
    script=Path(__file__).with_name("ral_isaac_state_collect.py").resolve()
    total=a.rounds//a.visit_rounds*len(groups)
    summary();invoked=0
    while len(visits)<total:
        if a.max_visits and invoked>=a.max_visits:break
        j=len(visits);i=j%len(groups);start=j//len(groups)*a.visit_rounds;end=start+a.visit_rounds
        g=groups[i];d=a.out/f"group_{i:02d}";d.mkdir(exist_ok=True)
        expected=dict(visit=j,group=i,start=start,end=end,incoming=ledger["shared_checkpoint"])
        if ledger["active"] is None:
            ledger["active"]=expected;write(lf,ledger)
        elif ledger["active"]!=expected:raise RuntimeError("Inconsistent visit ledger")
        incoming=expected["incoming"]
        if incoming and not (a.out/incoming).is_file():raise RuntimeError("Missing incoming shared checkpoint")
        cp=d/"online_checkpoints"/f"round_{end-1:07d}.pt"
        def finished():
            return cp.is_file() and all((d/"rounds"/f"round_{r:07d}.json").is_file() for r in range(end))
        if not finished():
            if shutil.disk_usage(a.out).free<5*1024**3:raise RuntimeError("Less than 5 GiB disk free")
            cmd=[sys.executable,str(script),"--robot-urdf",a.robot_urdf,"--manifest",str(a.manifest),"--contract",str(a.contract),
                 "--graspnet-python",a.graspnet_python,"--graspnet-root",a.graspnet_root,"--graspnet-checkpoint",a.graspnet_checkpoint,
                 "--objects",*g,"--num-envs",str(len(g)*a.replicas),"--rounds",str(end),
                 "--online","--online-perturb",a.online_perturb,"--online-init-round",str(start),
                 "--headless","--enable_cameras","--device",a.device,"--out",str(d),"--exit-on-complete",
                 "--seed",str(a.seed+i*1000003)]
            for flag in ("top_k","reverse_per_positive","min_hard_attempts","min_positive","hard_separation_deg","easy_screen_count","easy_recheck_every",
                         "settle_window_s","settle_timeout_s","min_down","jaw_effort","horizon","substeps","visual_points","infer_batch_size","policy_lr","width","height","case_envs","case_rounds","case_ppo_rounds","case_fps","archive_mode","visual_archive","grasp_controller","grasp_control_stride"):
                cmd.extend(["--"+flag.replace("_","-"),str(getattr(a,flag))])
            if incoming:cmd.extend(["--online-init",str(a.out/incoming)])
            if (d/"collection_config.json").exists():cmd.append("--resume")
            if (d/"fatal.json").exists():
                (d/"fatal.json").rename(d/f"fatal_visit_{j:06d}_{time.time_ns()}.json")
            write(d/f"visit_{j:06d}_launch.json",dict(command=cmd,visit=expected))
            print("RAL_ALL_VISIT_START",json.dumps(dict(**expected,objects=g,worlds=len(g)*a.replicas)),flush=True)
            with (d/"run.log").open("a",buffering=1) as log:
                rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT).returncode
            if rc or not finished():
                summary()
                print("RAL_ALL_VISIT_FAILED",j,"returncode",rc,"log",str(d/"run.log"),flush=True)
                return 2
        ledger["shared_checkpoint"]=str(cp.relative_to(a.out));visits.append(dict(**expected,checkpoint=ledger["shared_checkpoint"]))
        ledger["active"]=None;write(lf,ledger)
        # A pointer, not a second mutable checkpoint copy. The journal is the
        # authoritative source after a crash.
        write(a.out/"latest_checkpoint.json",dict(path=ledger["shared_checkpoint"],visit=j))
        invoked+=1;summary()
    return 0

if __name__=="__main__":raise SystemExit(main())
