#!/usr/bin/env python3
"""Time-budgeted random interaction collection, no PPO, all 66 seen assets.
Only committed rounds enter the dataset index. Resume starts fresh visits
with unique seeds; completed data survives worker failure and interruption.
"""
import argparse, collections, hashlib, json, os, random, shutil, signal, subprocess, sys, time
from pathlib import Path

def read(p):return json.loads(p.read_text())
def write(p,j):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(j,indent=2));tmp.replace(p)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,default=Path("assets/gomp_manifest_local_train.json"))
    p.add_argument("--out",type=Path,default=Path("datasets/gomp_interaction_10h_v2"))
    p.add_argument("--hours",type=float,default=10.)
    p.add_argument("--envs",type=int,default=24)
    p.add_argument("--rounds-per-visit",type=int,default=8)
    p.add_argument("--min-free-gib",type=float,default=20.)
    p.add_argument("--seed",type=int,default=73)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.envs<=32 or a.rounds_per_visit<1 or a.hours<=0 or a.min_free_gib<5:raise ValueError("Invalid collection budget")
    a.out=a.out.resolve();a.manifest=a.manifest.resolve()
    m=read(a.manifest);rows=m["objects"]
    if m.get("localization_split")!="train" or len(rows)!=66 or any(x["split"]!="train" for x in rows):raise ValueError("Require exact 66 seen assets")
    ids=sorted(x["object_id"] for x in rows)
    config=dict(protocol="gomp_time_budget_random_interaction_v2",manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),objects=ids,envs=a.envs,rounds_per_visit=a.rounds_per_visit,seed=a.seed,training=False,grasp="V5",horizon=3,grasp_attempts=3,proposals=3)
    a.out.mkdir(parents=True,exist_ok=True)
    cf=a.out/"campaign_config.json"
    if cf.exists():
        if not a.resume or read(cf)!=config:raise ValueError("Existing collection: use --resume with same configuration")
    elif a.resume:raise ValueError("No collection to resume")
    else:write(cf,config)
    # OS lock prevents two supervisors from writing the same output.
    import fcntl
    lock=(a.out/"collector.lock").open("a+")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    stop=a.out/"STOP"
    if stop.exists():raise ValueError("Remove STOP before restarting")
    start=time.time();hard_deadline=start+a.hours*3600
    deadline=hard_deadline-min(120.,a.hours*3600*.05)
    seen=set();archives=collections.Counter();totals=collections.Counter()
    objects={oid:collections.Counter() for oid in ids}
    index=a.out/"dataset_index.jsonl"
    # Rebuild the index from committed rounds every launch, not from partial shards.
    tmpindex=index.with_suffix(".tmp")
    tmpindex.write_text("")
    status="RUNNING"
    def scan():
        for commit in sorted(a.out.glob("visit_*/rounds/round_*.json")):
            key=str(commit.relative_to(a.out))
            if key in seen:continue
            d=read(commit);r=int(d["round"]);visit=commit.parent.parent
            meta=read(visit/"visit_meta.json")
            folder=visit/"batches"/f"r{r:07d}_random_interaction"
            totals["rounds"]+=1;totals["initial_requested"]+=int(d.get("random_requested",len(meta["objects"])))
            totals["stable_initial"]+=int(d.get("stable_random",0))
            for oid in meta["objects"]:objects[oid]["initial_requested"]+=1
            for b in d.get("states",[]):
                if b.get("source")=="random_drop":
                    c=objects[b["object_id"]];c["stable_initial"]+=1
            ep=folder/"episode_outcomes.json";ap=folder/"interaction_archive_summary.json";data=folder/"interaction_transitions.npz"
            if ep.is_file():
                e=read(ep)
                for i,oid in enumerate(e["object_ids"]):
                    c=objects[oid]
                    if not e["ready"][i]:continue
                    c["matched"]+=1;totals["matched"]+=1
                    direct=bool(e["direct_baseline_success"][i]);post=bool(e["ppo_success"][i])
                    dk=bool(e["direct_baseline_known"][i]);tk=bool(e["terminal_known"][i])
                    inter=e["interaction_count"][i]>0
                    for k,v in dict(direct_success=direct,interaction_episode=inter,post_success=post,interaction_success=inter and post,strict_pair=dk and tk,strict_rescue=dk and tk and not direct and post and inter,strict_regression=dk and tk and direct and not post,observed_rescue=not direct and post and inter,control_failure=e["control_failure"][i],terminal_unknown=not tk,lost=e["lost"][i]).items():
                        c[k]+=int(v);totals[k]+=int(v)
            if ap.is_file() and data.is_file():
                ar=read(ap)
                for k,v in ar.items():
                    if isinstance(v,int) and not isinstance(v,bool):archives[k]+=v
                # Per-object valid transition counts from the actual saved arrays.
                import numpy as np
                with np.load(data,allow_pickle=False) as z:
                    valid=z["valid_transition"];oid=z["object_id"];meaning=z["meaningful_motion"];label=z["usable_terminal_label"];strict=z["strict_paired_label"]
                    assert len(valid)==ar["transitions"]
                    for name in np.unique(oid):
                        mask=oid==name;c=objects[str(name)]
                        c["attempted_transitions"]+=int(mask.sum())
                        c["valid_transitions"]+=int((mask&valid).sum())
                        c["meaningful_motion"]+=int((mask&meaning).sum())
                        c["valid_terminal_labeled"]+=int((mask&valid&label).sum())
                        c["valid_strict_paired"]+=int((mask&valid&strict).sum())
                with tmpindex.open("a") as fp:fp.write(json.dumps(dict(visit=visit.name,round=r,archive=str(data.relative_to(a.out)),summary=ar,episode_outcomes=str(ep.relative_to(a.out))))+"\n")
            elif ap.is_file() or data.is_file():totals["incomplete_archives"]+=1
            seen.add(key)
    def publish():
        # Keep index atomically replaceable while maintaining append-only temp.
        shutil.copyfile(tmpindex,index.with_suffix(".new"));index.with_suffix(".new").replace(index)
        visits=[read(x) for x in sorted(a.out.glob("visit_*/visit_result.json"))]
        report=dict(protocol=config["protocol"],status=status,training=False,ppo_updates=0,elapsed_this_launch_s=round(time.time()-start,1),hours_budget=a.hours,totals=dict(totals),interaction_archives=dict(archives),objects_with_valid_data=sum(c["valid_transitions"]>0 for c in objects.values()),objects_with_success=sum(c["interaction_success"]>0 for c in objects.values()),objects_with_strict_rescue=sum(c["strict_rescue"]>0 for c in objects.values()),by_object={k:dict(v) for k,v in objects.items()},visits=visits,free_gib=round(shutil.disk_usage(a.out).free/1024**3,2),note="Strict rescue requires both actual grasp outcomes known. Observed rescue includes direct execution failures. No forced labels; unknowns and unsuccessful actions retained.")
        write(a.out/"campaign_summary.json",report)
        print("RAL_LONG_COLLECT",json.dumps({k:v for k,v in report.items() if k not in ("by_object","visits","note")}),flush=True)
    scan();publish()
    byroot=collections.defaultdict(list)
    for x in rows:byroot[x["rigid_root_suffix"]].append(x["object_id"])
    visits=[int(x.name.split("_")[-1]) for x in a.out.glob("visit_*") if x.is_dir() and x.name.split("_")[-1].isdigit()]
    i=max(visits,default=-1)+1
    consecutive_failures=0
    def request_stop(signum,frame):
        stop.touch(exist_ok=True)
    signal.signal(signal.SIGINT,request_stop);signal.signal(signal.SIGTERM,request_stop)
    while time.time()<deadline and not stop.exists():
        if shutil.disk_usage(a.out).free<a.min_free_gib*1024**3:
            status="DISK_RESERVE";break
        # Prioritize less sampled objects, with deterministic tie breaking.
        rng=random.Random(a.seed+1000003*i)
        candidates=[]
        for suffix,oo in sorted(byroot.items()):
            order=sorted(oo);rng.shuffle(order)
            order.sort(key=lambda oid:objects[oid]["initial_requested"])
            # Balanced number per group, avoid tiny tail GPU groups.
            count=(len(order)+a.envs-1)//a.envs
            size=(len(order)+count-1)//count
            group=order[:size]
            candidates.append((sum(objects[x]["initial_requested"] for x in group)/len(group),suffix,group))
        _,suffix,group=min(candidates,key=lambda x:(x[0],x[1]))
        folder=a.out/f"visit_{i:05d}";folder.mkdir()
        seed=(a.seed+1000003*i)%2147483647
        meta=dict(visit=i,objects=group,seed=seed,rounds=a.rounds_per_visit)
        write(folder/"visit_meta.json",meta)
        env=os.environ.copy()
        env.update(OUT=str(folder),MANIFEST=str(a.manifest),ENVS=str(len(group)),ROUNDS=str(a.rounds_per_visit),DEVICE=a.device,GRASP_ATTEMPTS="3",PROPOSALS="3",RAL_COLLECT_DEADLINE=str(deadline),RAL_COLLECT_STOP_FILE=str(stop),RAL_COLLECT_MIN_FREE_GIB=str(a.min_free_gib))
        cmd=["bash","scripts/ral_run_success_ppo.sh","--grasp-local-v5","--interaction-collect-only","--objects",*group,"--seed",str(seed),"--visual-archive","all","--case-envs","1" if i==0 else "0","--case-rounds","1","--case-ppo-rounds","1","--random-baseline-every","0"]
        print("RAL_LONG_VISIT",i,"objects",len(group),"seed",seed,flush=True)
        proc=subprocess.Popen(cmd,env=env,start_new_session=True)
        launched=time.time();worker_stop_reason=None
        while proc.poll() is None:
            time.sleep(5)
            old=len(seen);scan()
            if len(seen)!=old:publish()
            last_activity=max([launched]+[p.stat().st_mtime for p in (folder/"run.log",folder/"live_progress.json") if p.exists()])
            if time.time()>=hard_deadline or time.time()-last_activity>900:
                worker_stop_reason="HARD_TIME_LIMIT" if time.time()>=hard_deadline else "NO_PROGRESS_900S"
                print("RAL_LONG_WORKER_STOP",i,worker_stop_reason,flush=True)
                try:os.killpg(proc.pid,signal.SIGTERM)
                except ProcessLookupError:pass
                try:proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    try:os.killpg(proc.pid,signal.SIGKILL)
                    except ProcessLookupError:pass
                    proc.wait()
                break
        scan()
        sp=folder/"summary.json"
        reason=read(sp).get("status") if sp.is_file() else "NO_SUMMARY"
        rc=proc.returncode
        write(folder/"visit_result.json",dict(**meta,returncode=rc,status=reason,worker_stop_reason=worker_stop_reason,committed_rounds=len(list((folder/"rounds").glob("round_*.json")))))
        if rc!=0:consecutive_failures+=1
        else:consecutive_failures=0
        if consecutive_failures>=3:
            status="THREE_CONSECUTIVE_WORKER_FAILURES";publish();break
        if reason=="COLLECTION_PAUSED" and sp.is_file() and read(sp).get("stop_reason")=="DISK_RESERVE":
            status="DISK_RESERVE";publish();break
        publish();i+=1
    if status=="RUNNING":status="USER_STOP" if stop.exists() else "TIME_BUDGET_REACHED"
    scan();publish()
    tmpindex.unlink(missing_ok=True)
    if status=="THREE_CONSECUTIVE_WORKER_FAILURES":raise SystemExit(2)
if __name__=="__main__":main()
