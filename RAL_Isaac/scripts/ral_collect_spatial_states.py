#!/usr/bin/env python3
"""Balanced all-66 spatial state collection; no policy updates, no GraspNet."""
import argparse, collections, hashlib, json, os, random, shutil, signal, subprocess, sys, time
from pathlib import Path

def read(p):return json.loads(p.read_text())
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(x,indent=2));tmp.replace(p)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,default=Path("assets/gomp_manifest_local_train.json"))
    p.add_argument("--out",type=Path,default=Path("datasets/spatial_states_v1"))
    p.add_argument("--envs",type=int,default=24)
    p.add_argument("--states-per-object",type=int,default=200,help="Requested random releases per object, not guaranteed stable states")
    p.add_argument("--rounds-per-visit",type=int,default=16)
    p.add_argument("--candidates",type=int,default=3000)
    p.add_argument("--surface-points",type=int,default=12000)
    p.add_argument("--preflight",type=int,default=12)
    p.add_argument("--attempts",type=int,default=5)
    p.add_argument("--hours",type=float,default=10.)
    p.add_argument("--seed",type=int,default=73)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.envs<=32 or min(a.states_per_object,a.rounds_per_visit)<1 or not 1<=a.attempts<=min(a.preflight,10) or not a.preflight<=32 or not 64<=a.candidates<=10000 or not 1000<=a.surface_points<=30000 or a.hours<=0:raise ValueError("Invalid collection budget")
    a.out=a.out.resolve();a.manifest=a.manifest.resolve()
    m=read(a.manifest);rows=m["objects"]
    if m.get("localization_split")!="train" or len(rows)!=66 or any(x["split"]!="train" for x in rows):raise ValueError("Require 66 seen assets")
    ids=sorted(x["object_id"] for x in rows)
    cfg=dict(protocol="ral_spatial_state_campaign_v1",objects=ids,manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),envs=a.envs,rounds_per_visit=a.rounds_per_visit,seed=a.seed,candidates=a.candidates,surface_points=a.surface_points,preflight=a.preflight,attempts=a.attempts,training=False,graspnet_calls=0)
    a.out.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(a.out/"collector.lock").open("a+");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cf=a.out/"campaign_config.json"
    if cf.exists():
        if not a.resume or read(cf)!=cfg:raise ValueError("Existing collection: use --resume with same configuration")
    elif a.resume:raise ValueError("No campaign to resume")
    else:write(cf,cfg)
    stop=a.out/"STOP"
    if stop.exists():raise ValueError("Remove STOP before resume")
    start=time.time();hard=start+a.hours*3600;deadline=hard-min(120.,a.hours*3600*.05)
    counts={oid:collections.Counter() for oid in ids};seen=set();status="RUNNING";history=[]
    index=a.out/"state_index.jsonl";tmp=index.with_suffix(".tmp");tmp.write_text("")
    def scan():
        for path in sorted(a.out.glob("visit_*/rounds/round_*.json")):
            key=str(path.relative_to(a.out))
            if key in seen:continue
            d=read(path);visit=path.parent.parent;meta=read(visit/"visit_meta.json")
            for oid in meta["objects"]:counts[oid]["requested"]+=1
            cround=collections.Counter(requested=len(meta["objects"]),stable=d["stable_random"])
            with tmp.open("a") as stream:
                for b in d["states"]:
                    oid=b["object_id"];c=counts[oid];g=b["geometry"];label=b["label"]
                    c["stable"]+=1;c[label]+=1;cround[label]+=1
                    anchored=int(b.get("reference_positive_state_id") is not None);c["anchor_resets"]+=anchored;cround["anchor_resets"]+=anchored
                    vv=all(b["visual_valid"].get(name,False) for name in ("external","wrist"))
                    c["visual_valid"]+=int(vv);cround["visual_valid"]+=int(vv)
                    for k in ("geometry_count","top","side","oblique","upward","endpoint_checked","endpoint_passed"):
                        c[k]+=g[k];cround[k]+=g[k]
                    c["physical_attempts"]+=len(b["trials"]);cround["physical_attempts"]+=len(b["trials"])
                    for trial in b["trials"]:c["trial_"+trial["status"]]+=1
                    stream.write(json.dumps(dict(visit=visit.name,round=d["round"],state_id=b["state_id"],object_id=oid,label=label,source=b["source"],pose_local=b["pose_local"],release_pose_local=b.get("release_pose_local"),geometry=g,views=b["views"],visual_valid=b["visual_valid"],geometry_file=b["geometry_file"],successful_grasp=b["successful_grasp"],reference_positive_state_id=b["reference_positive_state_id"],record=key))+"\n")
            history.append(dict(visit=visit.name,round=d["round"]+1,wall_seconds=d["wall_seconds"],**dict(cround)));seen.add(key)
    def publish():
        shutil.copyfile(tmp,index.with_suffix(".new"));index.with_suffix(".new").replace(index)
        total=collections.Counter()
        for c in counts.values():total.update(c)
        visits=[read(f) for f in sorted(a.out.glob("visit_*/visit_result.json"))]
        s=dict(protocol=cfg["protocol"],status=status,training=False,graspnet_calls=0,ppo_updates=0,interaction_attempts=0,rounds_completed=len(seen),elapsed_this_launch_s=time.time()-start,states_per_object_target=a.states_per_object,objects=66,objects_with_positive=sum(c["GRASPABLE"]>0 for c in counts.values()),objects_with_geometry_blocked=sum(c["SAMPLED_GEOMETRY_BLOCKED"]>0 for c in counts.values()),objects_with_stable=sum(c["stable"]>0 for c in counts.values()),totals=dict(total),by_object={oid:dict(c) for oid,c in counts.items()},history=history,visits=visits,free_gib=shutil.disk_usage(a.out).free/1024**3,formal_ready=False,note="Sampled geometry blocked is bounded approximate evidence, not exhaustive proof. Physical success only positive; execution and coverage unresolved separate. Random stable resets are not physical interactions.")
        write(a.out/"campaign_summary.json",s)
        print("RAL_SPATIAL_CAMPAIGN",json.dumps({k:v for k,v in s.items() if k not in ("history","by_object","visits")}),flush=True)
    scan();publish()
    byroot=collections.defaultdict(list)
    for r in rows:byroot[r["rigid_root_suffix"]].append(r["object_id"])
    nums=[int(x.name.split("_")[-1]) for x in a.out.glob("visit_*") if x.is_dir() and x.name.split("_")[-1].isdigit()]
    i=max(nums,default=-1)+1;failures=0
    def request_stop(*_):stop.touch(exist_ok=True)
    signal.signal(signal.SIGINT,request_stop);signal.signal(signal.SIGTERM,request_stop)
    while time.time()<deadline and not stop.exists():
        if shutil.disk_usage(a.out).free<5*1024**3:status="DISK_RESERVE";break
        rng=random.Random(a.seed+i*1000003);candidates=[]
        for suffix,oo in sorted(byroot.items()):
            order=[x for x in oo if counts[x]["requested"]<a.states_per_object]
            if not order:continue
            rng.shuffle(order);order.sort(key=lambda x:counts[x]["requested"])
            size=(len(order)+(len(order)+a.envs-1)//a.envs-1)//((len(order)+a.envs-1)//a.envs)
            group=order[:size];candidates.append((sum(counts[x]["requested"] for x in group)/len(group),suffix,group))
        if not candidates:status="TARGET_REACHED";break
        _,_,group=min(candidates,key=lambda x:(x[0],x[1]))
        rounds=min(a.rounds_per_visit,min(a.states_per_object-counts[x]["requested"] for x in group))
        folder=a.out/f"visit_{i:05d}";folder.mkdir()
        seed=(a.seed+1000003*i)%2147483647
        meta=dict(visit=i,objects=group,seed=seed,rounds=rounds);write(folder/"visit_meta.json",meta)
        env=os.environ.copy();env.update(RAL_COLLECT_DEADLINE=str(deadline),RAL_COLLECT_STOP_FILE=str(stop),RAL_SPATIAL_LIBRARY=str(a.out/"candidate_library"),RAL_SPATIAL_ANCHORS=str(a.out/"positive_anchors.json"))
        cmd=[sys.executable,"-u","scripts/ral_isaac_state_collect.py","--spatial-state-collect","--robot-urdf","../RAL_MuJoCo/RobotSR5/source/assembled_portable.urdf","--manifest",str(a.manifest),"--objects",*group,"--num-envs",str(len(group)),"--rounds",str(rounds),"--seed",str(seed),"--drop-mode","support","--reverse-per-positive","0","--tensor-executor","--cartesian-plan","--grasp-controller","joint","--robot-dynamics","gomp","--archive-mode","key","--top-k",str(a.attempts),"--min-hard-attempts","1","--spatial-candidates",str(a.candidates),"--spatial-points",str(a.surface_points),"--spatial-preflight",str(a.preflight),"--case-envs","1" if i==0 else "0","--case-rounds","1","--headless","--enable_cameras","--device",a.device,"--exit-on-complete","--out",str(folder)]
        print("RAL_SPATIAL_VISIT",i,len(group),rounds,flush=True)
        with (folder/"run.log").open("a") as log:
            proc=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            launched=time.time();worker_stop=None
            while proc.poll() is None:
                time.sleep(5);old=len(seen);scan()
                if len(seen)!=old:publish()
                activity=max([launched]+[q.stat().st_mtime for q in (folder/"run.log",folder/"live_progress.json") if q.is_file()])
                if time.time()>=hard or time.time()-activity>1200:
                    worker_stop="HARD_TIME_LIMIT" if time.time()>=hard else "NO_PROGRESS_1200S"
                    try:os.killpg(proc.pid,signal.SIGTERM)
                    except ProcessLookupError:pass
                    try:proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        try:os.killpg(proc.pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                        proc.wait()
                    break
        scan();sp=folder/"summary.json";s=read(sp) if sp.is_file() else {}
        rc=proc.returncode
        write(folder/"visit_result.json",dict(**meta,status=s.get("status","NO_SUMMARY"),returncode=rc,stop_reason=worker_stop,committed_rounds=len(list((folder/"rounds").glob("round_*.json")))))
        if s.get("status")=="DISK_RESERVE":status="DISK_RESERVE";publish();break
        failures=failures+1 if rc!=0 else 0
        if failures>=3:status="THREE_CONSECUTIVE_WORKER_FAILURES";publish();break
        publish();i+=1
    if status=="RUNNING":status="USER_STOP" if stop.exists() else "TIME_BUDGET_REACHED"
    scan();publish();tmp.unlink(missing_ok=True)
    return 2 if status=="THREE_CONSECUTIVE_WORKER_FAILURES" else 0
if __name__=="__main__":raise SystemExit(main())
