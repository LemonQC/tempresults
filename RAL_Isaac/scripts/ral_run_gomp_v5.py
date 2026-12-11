#!/usr/bin/env python3
"""Run the original GOMP seen split in sequential, bounded GPU groups.
Each group is a matched V4/V5 no-training audit. No unseen leakage.
"""
import argparse, collections, json, os, subprocess, time
from pathlib import Path
def write(p,j):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(j,indent=2));tmp.replace(p)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,default=Path("assets/gomp_manifest_local_train.json"))
    p.add_argument("--out",type=Path,default=Path("datasets/gomp_v5_train"))
    p.add_argument("--envs",type=int,default=24)
    p.add_argument("--rounds",type=int,default=4)
    p.add_argument("--seed",type=int,default=73)
    p.add_argument("--allow-partial-assets",action="store_true")
    p.add_argument("--max-groups",type=int,default=0,help="Engineering smoke only; zero covers all groups")
    a=p.parse_args()
    if not 1<=a.envs<=32 or a.rounds<1 or a.max_groups<0:raise ValueError("Invalid campaign bounds")
    m=json.loads(a.manifest.read_text())
    if m.get("localization_split")!="train" or m.get("localization_expected")!=66:raise ValueError("Need localized official 66-object training manifest")
    rows=m["objects"]
    if any(r["split"]!="train" for r in rows):raise ValueError("Unseen assets forbidden in development")
    if len(rows)!=66 and not a.allow_partial_assets:raise ValueError("Incomplete assets: inspect localization_train_report.json; explicitly opt in to partial smoke")
    if not rows:raise ValueError("No verified training assets")
    # A shared PhysX view requires consistent rigid root suffixes. Never
    # assume heterogeneous GOMP assets share a hierarchy.
    groups=collections.defaultdict(list)
    for r in rows:groups[r["rigid_root_suffix"]].append(r["object_id"])
    batches=[]
    for suffix,ids in sorted(groups.items()):
        ids=sorted(ids)
        for i in range(0,len(ids),a.envs):
            chunk=ids[i:i+a.envs]
            batches.append(dict(suffix=suffix,objects=chunk,envs=len(chunk)))
    a.out.mkdir(parents=True,exist_ok=True)
    if (a.out/"campaign_plan.json").exists():raise ValueError("Choose new output directory")
    plan=dict(protocol="gomp_seen_matched_v4_v5_v1",expected=66,verified=len(rows),excluded=m.get("localization_failed",{}),rounds=a.rounds,seed=a.seed,groups=batches,planned_objects=sum(len(x["objects"]) for x in batches),training=False,formal_ready=False)
    write(a.out/"campaign_plan.json",plan)
    results=[];t0=time.monotonic()
    def summarize():
        total=collections.Counter();known=collections.Counter();per={};failed=[];completed=[]
        for r in results:
            if r["status"]!="COMPLETE":failed.append(r);continue
            j=r["summary"];total.update(j["matched"]);known.update(j["both_known"])
            for oid,v in j["by_object"].items():per[oid]=v
            completed.extend(r["objects"])
        report=dict(protocol=plan["protocol"],baseline="v4",variant="v5",legacy_metric_keys={"v3":"v4","v4":"v5"},
            expected=66,verified=len(rows),completed_objects=completed,completed_object_count=len(completed),
            matched=dict(total),both_known=dict(known),by_object=per,groups=results,failed_groups=failed,
            elapsed_seconds=time.monotonic()-t0,full_coverage=len(completed)==66,training=False,formal_ready=False)
        write(a.out/"campaign_summary.json",report);print("RAL_GOMP_CAMPAIGN",json.dumps({k:v for k,v in report.items() if k not in ("groups","by_object","completed_objects")}),flush=True)
    for i,b in enumerate(batches):
        if a.max_groups and i>=a.max_groups:break
        folder=a.out/f"group_{i:03d}"
        env=os.environ.copy()
        env.update(OUT=str(folder.resolve()),MANIFEST=str(a.manifest.resolve()),ENVS=str(b["envs"]),ROUNDS=str(a.rounds),SEED=str(a.seed+1009*i),CASE_ENVS="0")
        # CLI last occurrence overrides the six-object default in old launcher.
        cmd=["bash","scripts/ral_run_grasp_reliability.sh","--grasp-local-v5","--objects",*b["objects"]]
        print("RAL_GOMP_GROUP",i,len(b["objects"]),b["suffix"],flush=True)
        rc=subprocess.run(cmd,env=env).returncode
        sp=folder/"grasp_reliability_summary.json"
        if rc==0 and sp.is_file():
            j=json.loads(sp.read_text())
            ok=j.get("protocol")=="matched_v4_vs_local_geometry_v5" and j.get("rounds_completed")==a.rounds
        else:ok=False;j=None
        results.append(dict(group=i,objects=b["objects"],status="COMPLETE" if ok else "FAILED",returncode=rc,summary=j))
        summarize()
    if any(r["status"]!="COMPLETE" for r in results):raise SystemExit(2)
if __name__=="__main__":main()
