#!/usr/bin/env python3
"""One shared PPO policy across all 66 GOMP seen assets, in bounded GPU groups.
Training begins immediately. Direct and periodic random controls are measured
on matched starts; no preselected hard/positive pairs and no offline gate.
"""
import argparse, collections, json, os, random, shutil, subprocess, sys, time
from pathlib import Path
def write(p,j):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(j,indent=2));tmp.replace(p)
def read(p):return json.loads(p.read_text())
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,default=Path("assets/gomp_manifest_local_train.json"))
    p.add_argument("--out",type=Path,default=Path("datasets/gomp_ppo_v6"))
    p.add_argument("--envs",type=int,default=24)
    p.add_argument("--rounds",type=int,default=8,help="PPO rounds per group visit")
    p.add_argument("--cycles",type=int,default=2,help="Full visits across all seen objects")
    p.add_argument("--seed",type=int,default=73)
    p.add_argument("--random-every",type=int,default=4)
    p.add_argument("--collect-only",action="store_true",help="Collect paired random interaction data without PPO training")
    p.add_argument("--init",type=Path,help="Continue from a prior V6 checkpoint")
    p.add_argument("--device",default="cuda:0")
    a=p.parse_args()
    if not 1<=a.envs<=32 or min(a.rounds,a.cycles)<1 or a.random_every<0:raise ValueError("Invalid training size")
    manifest=read(a.manifest)
    rows=manifest["objects"]
    if manifest.get("localization_split")!="train" or len(rows)!=66 or any(r["split"]!="train" for r in rows):
        raise ValueError("Use the verified 66-object training manifest; no unseen assets")
    if a.collect_only and a.init:raise ValueError("Collection does not load a PPO checkpoint")
    if a.init and not a.init.is_file():raise FileNotFoundError(a.init)
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/"campaign_plan.json").exists():raise ValueError("Choose a fresh OUT; use --init to continue from latest_policy.pt")
    byroot=collections.defaultdict(list)
    for row in rows:byroot[row["rigid_root_suffix"]].append(row["object_id"])
    visits=[]
    for cycle in range(a.cycles):
        rng=random.Random(a.seed+cycle*1009)
        for suffix,ids in sorted(byroot.items()):
            ids=sorted(ids);rng.shuffle(ids)
            # Balance groups so no tiny tail group wastes a GPU session.
            count=(len(ids)+a.envs-1)//a.envs
            for j in range(count):
                group=ids[j::count]
                visits.append(dict(cycle=cycle,objects=group,envs=len(group),suffix=suffix))
    plan=dict(protocol="gomp_random_interaction_collection_v1" if a.collect_only else "gomp_shared_success_ppo_v6",objects=66,visits=visits,rounds=a.rounds,cycles=a.cycles,
        random_every=a.random_every,seed=a.seed,training=not a.collect_only,manifest=str(a.manifest.resolve()),initial_checkpoint=str(a.init.resolve()) if a.init else None,
        objective="terminal physical grasp success; no forced pose targets",formal_ready=False)
    write(a.out/"campaign_plan.json",plan)
    incoming=a.init.resolve() if a.init else None
    start=time.monotonic();visits_done=[]
    def summarize():
        totals=collections.Counter();random_totals=collections.Counter();triple=collections.Counter();archives=collections.Counter()
        by_object=collections.defaultdict(collections.Counter)
        for v in visits_done:
            folder=a.out/v["folder"]
            pattern="*_random_interaction/ppo_update.json" if a.collect_only else "*_ppo/ppo_update.json"
            for pth in sorted((folder/"batches").glob(pattern)):
                d=read(pth)
                for k in ("requested_rollouts","valid_rollouts","ppo_samples","physical_success","interaction_success","interaction_rescued","interaction_trials","interaction_attempts","control_failures","terminal_unknown","paired_end_to_end","paired_end_to_end_direct","paired_end_to_end_policy","paired_observed","paired_observed_direct","paired_observed_policy","paired_known","paired_direct_success","paired_ppo_success","rescued","regressed","object_lost"):
                    totals[k]+=d.get(k,0)
                totals["rounds"]+=1
                if a.collect_only:
                    ap=pth.parent/"interaction_archive_summary.json"
                    if ap.is_file():
                        for k,val in read(ap).items():
                            if k in ("transitions","motion_ready","next_visible","lost","terminal_success_transitions"):archives[k]+=val
                ep=read(pth.parent/"episode_outcomes.json")
                for i,oid in enumerate(ep["object_ids"]):
                    c=by_object[oid];c["requested"]+=int(ep["requested"][i]);c["ready"]+=int(ep["ready"][i])
                    if ep["ready"][i]:
                        c["direct_success"]+=int(ep["direct_baseline_success"][i]);c["random_success" if a.collect_only else "ppo_success"]+=int(ep["ppo_success"][i])
                        c["direct_known"]+=int(ep["direct_baseline_known"][i]);c["terminal_known"]+=int(ep["terminal_known"][i])
                        c["paired_known"]+=int(ep["direct_baseline_known"][i] and ep["terminal_known"][i])
                        c["interaction_rescued"]+=int(ep["direct_baseline_known"][i] and not ep["direct_baseline_success"][i] and ep["ppo_success"][i] and ep["interaction_count"][i]>0)
                        c["interacted"]+=int(ep["interaction_count"][i]>0)
                        c["interaction_success"]+=int(ep["interaction_count"][i]>0 and ep["ppo_success"][i])
                rp=pth.parent.with_name(pth.parent.name.removesuffix("_ppo")+"_random_interaction")/"ppo_update.json"
                if not a.collect_only and rp.is_file():
                    rd=read(rp);re=read(rp.parent/"episode_outcomes.json")
                    for k in ("valid_rollouts","physical_success","interaction_success","interaction_trials","control_failures","paired_end_to_end","paired_end_to_end_direct","paired_end_to_end_policy"):
                        random_totals[k]+=rd.get(k,0)
                    random_totals["rounds"]+=1
                    assert ep["initial_state_ids"]==re["initial_state_ids"]
                    for i in range(len(ep["env_ids"])):
                        if ep["ready"][i] and re["ready"][i]:
                            triple["total"]+=1
                            triple["direct_success"]+=int(ep["direct_baseline_success"][i])
                            triple["random_success"]+=int(re["ppo_success"][i])
                            triple["ppo_success"]+=int(ep["ppo_success"][i])
                            triple["random_interaction_rescued"]+=int(not ep["direct_baseline_success"][i] and re["ppo_success"][i] and re["interaction_count"][i]>0)
                            triple["ppo_interaction_rescued"]+=int(not ep["direct_baseline_success"][i] and ep["ppo_success"][i] and ep["interaction_count"][i]>0)
        report=dict(protocol=plan["protocol"],training=not a.collect_only,formal_ready=False,visits_completed=sum(v["status"]=="COMPLETE" for v in visits_done),visits_planned=len(visits),visits=visits_done,
            distinct_objects_completed=len({oid for v in visits_done if v["status"]=="COMPLETE" for oid in v["objects"]}),
            totals=dict(totals),interaction_archives=dict(archives),random_control=dict(random_totals),triple_matched=dict(triple),by_object=dict(by_object),elapsed_seconds=time.monotonic()-start,
            latest_checkpoint=str(incoming) if incoming else None,
            note=("Random collection only; legacy physical_success and paired_end_to_end_policy fields refer to random interaction. No PPO updates." if a.collect_only else "Training rollouts, not frozen-policy test results. All matched end-to-end denominators include execution failures."))
        write(a.out/"campaign_summary.json",report)
        print("RAL_GOMP_PPO_CAMPAIGN",json.dumps({k:v for k,v in report.items() if k not in ("visits","by_object")}),flush=True)
    for i,b in enumerate(visits):
        folder=a.out/f"visit_{i:03d}"
        env=os.environ.copy()
        env.update(OUT=str(folder.resolve()),MANIFEST=str(a.manifest.resolve()),ENVS=str(b["envs"]),ROUNDS=str(a.rounds),DEVICE=a.device)
        cmd=["bash","scripts/ral_run_success_ppo.sh","--grasp-local-v5","--objects",*b["objects"],
            "--seed",str(a.seed+10007*i),"--random-baseline-every",str(a.random_every),
            "--visual-archive","all","--case-envs","1" if i==0 else "0","--case-rounds","1","--case-ppo-rounds","1"]
        if a.collect_only:cmd+=["--interaction-collect-only","--random-baseline-every","0"]
        if incoming is not None:cmd+=["--online-init",str(incoming)]
        print("RAL_GOMP_PPO_VISIT",i,"cycle",b["cycle"],"objects",len(b["objects"]),flush=True)
        rc=subprocess.run(cmd,env=env).returncode
        cp=folder/"online_checkpoints"/f"round_{a.rounds-1:07d}.pt"
        sp=folder/"summary.json"
        ok=rc==0 and (sp.is_file() and read(sp).get("status")=="COLLECTION_COMPLETE" and read(sp).get("rounds_completed")==a.rounds if a.collect_only else cp.is_file())
        if ok and not a.collect_only:
            latest=a.out/"latest_policy.pt";tmp=latest.with_suffix(".tmp")
            shutil.copy2(cp,tmp);tmp.replace(latest);incoming=latest.resolve()
        visits_done.append(dict(visit=i,cycle=b["cycle"],objects=b["objects"],folder=folder.name,status="COMPLETE" if ok else "FAILED",returncode=rc))
        summarize()
        if not ok:raise SystemExit(rc or 2)
if __name__=="__main__":main()
