#!/usr/bin/env python3
"""Run every native asset through isolated Isaac GPU audit batches.
No asset is silently omitted. Failed batch launches are split into individual
jobs; already committed PASS rows are re-used only with identical manifest hash.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from ral_isaac_manifest import read,write,sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--steps",type=int,default=240)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--timeout",type=int,default=600)
    p.add_argument("--ids",nargs="+",help="Diagnostic subset only; full corpus gate still requires every entry")
    a=p.parse_args()
    if min(a.batch_size,a.steps,a.timeout)<1:p.error("Positive budgets required")
    m=read(a.manifest);all_ids=[x["object_id"] for x in m["objects"]]
    if len(set(all_ids))!=len(all_ids):raise RuntimeError("Duplicate manifest IDs")
    wanted=all_ids if not a.ids else [x for x in all_ids if x in set(a.ids)]
    if a.ids and set(wanted)!=set(a.ids):raise RuntimeError("Unknown requested IDs")
    a.out.mkdir(parents=True,exist_ok=True)
    meta=dict(manifest_sha256=sha(a.manifest),steps=a.steps,device=a.device)
    cp=a.out/"audit_config.json"
    if cp.exists() and read(cp)!=meta:raise RuntimeError("Audit protocol differs; use new output")
    write(cp,meta)
    rp=a.out/"results.json"
    results=read(rp) if rp.exists() else {}
    def save():
        write(rp,results)
        counts={s:sum(v.get("status")==s for v in results.values()) for s in sorted({v.get("status","UNKNOWN") for v in results.values()})}
        n=sum(results.get(i,{}).get("status")=="PHYSICS_PASS" for i in all_ids)
        write(a.out/"summary.json",dict(expected=len(all_ids),passed=n,complete=n==len(all_ids),
                formal_ready=n==len(all_ids) and m["counts"]["train"]>=100 and m["counts"]["unseen"]>=39,
                counts=counts,failed_or_pending=[i for i in all_ids if results.get(i,{}).get("status")!="PHYSICS_PASS"],
                manifest_sha256=meta["manifest_sha256"]))
    worker=Path(__file__).with_name("ral_isaac_native_probe.py")
    def run(ids):
        folder=a.out/"batches"/f"{ids[0]}_{len(ids)}_{time.time_ns()}"
        folder.mkdir(parents=True)
        cmd=[sys.executable,"-u",str(worker),"--mode","assets","--manifest",str(a.manifest),
             "--out",str(folder),"--num-envs",str(len(ids)),"--steps",str(a.steps),
             "--device",a.device,"--headless","--ids",*ids]
        print("RAL_ISAAC_BATCH",json.dumps(dict(ids=ids,folder=str(folder))),flush=True)
        with (folder/"worker.log").open("w") as log:
            try:r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=a.timeout);rc=r.returncode
            except subprocess.TimeoutExpired:rc="TIMEOUT"
        summary=folder/"summary.json";complete=False
        if summary.is_file():
            rows=read(summary)["objects"]
            if {x["object_id"] for x in rows}==set(ids):
                complete=True
                for row in rows:results[row["object_id"]]=dict(row,log=str(folder/"worker.log"),returncode=rc)
                save()
        if complete:return
        if len(ids)>1:
            mid=len(ids)//2
            run(ids[:mid]);run(ids[mid:])
        else:
            i=ids[0]
            evidence={}
            for name in ("startup.json","fatal.json","asset_audit.json"):
                f=folder/name
                if f.exists():evidence[name]=read(f)
            results[i]=dict(object_id=i,status="WORKER_FAILED",returncode=rc,
                            log=str(folder/"worker.log"),evidence=evidence)
            save()
    pending=[i for i in wanted if results.get(i,{}).get("status")!="PHYSICS_PASS"]
    for k in range(0,len(pending),a.batch_size):run(pending[k:k+a.batch_size])
    save();rep=read(a.out/"summary.json")
    print("RAL_ISAAC_FULL_AUDIT",json.dumps(rep),flush=True)
    return 0 if all(results.get(i,{}).get("status")=="PHYSICS_PASS" for i in wanted) else 2
if __name__=="__main__":raise SystemExit(main())
