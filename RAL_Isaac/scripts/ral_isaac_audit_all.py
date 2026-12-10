#!/usr/bin/env python3
"""Run every native asset through isolated Isaac GPU audit batches.
No asset is silently omitted. Failed batch launches are split into individual
jobs; already committed PASS rows are re-used only with identical manifest hash.
"""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import os
import signal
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
    p.add_argument("--heartbeat",type=float,default=10.,help="Print worker progress every N seconds even when Isaac is silent")
    p.add_argument("--exit-grace",type=float,default=8.,help="Seconds to allow Kit to exit after complete atomic summary")
    p.add_argument("--drop-quat",nargs=4,type=float,default=[1.,0.,0.,0.])
    p.add_argument("--settle-window",type=float,default=0.)
    p.add_argument("--recover-completed",action="store_true",help="Import complete summaries from earlier workers in this same audit directory")
    p.add_argument("--ids",nargs="+",help="Diagnostic subset only; full corpus gate still requires every entry")
    a=p.parse_args()
    if min(a.batch_size,a.steps,a.timeout,a.heartbeat,a.exit_grace)<=0:p.error("Positive budgets required")
    m=read(a.manifest);all_ids=[x["object_id"] for x in m["objects"]]
    if len(set(all_ids))!=len(all_ids):raise RuntimeError("Duplicate manifest IDs")
    wanted=all_ids if not a.ids else [x for x in all_ids if x in set(a.ids)]
    if a.ids and set(wanted)!=set(a.ids):raise RuntimeError("Unknown requested IDs")
    a.out.mkdir(parents=True,exist_ok=True)
    lock=(a.out/".audit.lock").open("a+")
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError("Another audit supervisor owns this output directory")
    meta=dict(manifest_sha256=sha(a.manifest),steps=a.steps,device=a.device)
    if a.drop_quat!=[1.,0.,0.,0.] or a.settle_window!=0.:
        meta.update(drop_quat=a.drop_quat,settle_window_s=a.settle_window)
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
    terminal={"PHYSICS_PASS","PHYSICS_FAILED","PHYSICS_NOT_SETTLED_OR_FALL","SPAWN_FAILED"}
    by_id={x["object_id"]:x for x in m["objects"]}
    def completed(folder,ids=None):
        p=folder/"summary.json"
        if not p.is_file():return None
        try:
            report=read(p);rows=report["objects"]
            names=[x["object_id"] for x in rows]
            if report.get("mode")!="assets" or not names or len(names)!=len(set(names)):return None
            if any(i not in by_id for i in names):return None
            if ids is not None and set(names)!=set(ids):return None
            if any(x.get("source")!=by_id[x["object_id"]]["source"] or x.get("status") not in terminal for x in rows):return None
            n=sum(x["status"]=="PHYSICS_PASS" for x in rows)
            if report.get("expected")!=len(rows) or report.get("passed")!=n or report.get("failed")!=len(rows)-n:return None
            return rows
        except (OSError,ValueError,KeyError,TypeError):return None
    def ingest(rows,folder,rc):
        for row in rows:
            oid=row["object_id"]
            if results.get(oid,{}).get("status")=="PHYSICS_PASS" and row["status"]!="PHYSICS_PASS":continue
            results[oid]=dict(row,log=str(folder/"worker.log"),returncode=rc)
        save()
        print("RAL_ISAAC_BATCH_COMMITTED",json.dumps(dict(total=len(rows),passed=sum(x["status"]=="PHYSICS_PASS" for x in rows),
              failed=[dict(object_id=x["object_id"],status=x["status"],error=x.get("error")) for x in rows if x["status"]!="PHYSICS_PASS"],
              cumulative_passed=sum(x.get("status")=="PHYSICS_PASS" for x in results.values()))),flush=True)
    if a.recover_completed:
        # Existing audit_config.json above is the run-level protocol gate.
        # Older workers have no per-batch manifest hash; recovery is explicit,
        # limited to summaries under this run and checks terminal rows/counts.
        for p in sorted((a.out/"batches").glob("*/summary.json"),key=lambda p:p.stat().st_mtime):
            rows=completed(p.parent)
            if rows is not None and all(by_id[x["object_id"]]["source_sha256"]==sha(by_id[x["object_id"]]["usd_path"]) for x in rows):
                ingest(rows,p.parent,"RECOVERED_SUMMARY")
    worker=Path(__file__).with_name("ral_isaac_native_probe.py")
    def run(ids):
        folder=a.out/"batches"/f"{ids[0]}_{len(ids)}_{time.time_ns()}"
        folder.mkdir(parents=True)
        cmd=[sys.executable,"-u",str(worker),"--mode","assets","--manifest",str(a.manifest),
             "--out",str(folder),"--num-envs",str(len(ids)),"--steps",str(a.steps),
             "--device",a.device,"--headless","--drop-quat",*map(str,a.drop_quat),"--settle-window",str(a.settle_window),"--ids",*ids]
        print("RAL_ISAAC_BATCH",json.dumps(dict(ids=ids,folder=str(folder))),flush=True)
        logpath=folder/"worker.log"
        started=time.monotonic()
        def stop(proc):
            if proc.poll() is not None:return
            try:os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError:return
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                proc.wait()
        committed=False;done_at=None
        with logpath.open("wb") as log, logpath.open("rb") as reader:
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            print("RAL_ISAAC_WORKER_STARTED",json.dumps(dict(pid=proc.pid,log=str(logpath))),flush=True)
            last_print=started;last_line="";last_output=started
            def drain():
                nonlocal last_line,last_output
                for line in reader.readlines():
                    line=line.decode("utf-8",errors="replace").rstrip()
                    if not line:continue
                    last_line=line[-400:];last_output=time.monotonic()
                    if line.startswith("RAL_ISAAC_"):
                        print(line,flush=True)
            try:
                while proc.poll() is None:
                    drain();now=time.monotonic()
                    if not committed:
                        rows=completed(folder,ids)
                        if rows is not None:
                            ingest(rows,folder,"SUMMARY_COMPLETE")
                            committed=True;done_at=now
                    if committed and now-done_at>=a.exit_grace:
                        print("RAL_ISAAC_EXIT_GRACE_EXPIRED",json.dumps(dict(pid=proc.pid,summary_committed=True)),flush=True)
                        stop(proc);rc="TERMINATED_AFTER_COMPLETE";break
                    if now-last_print>=a.heartbeat:
                        startup=folder/"startup.json"
                        phase="STARTING"
                        if startup.is_file():
                            try:phase=read(startup).get("status",phase)
                            except (OSError,ValueError):pass
                        progress=folder/"asset_audit.json";spawned=0;failed=0
                        if progress.is_file():
                            try:
                                rows=read(progress)
                                spawned=sum(x.get("status") in ("SPAWNED","PHYSICS_PASS") for x in rows)
                                failed=sum(x.get("status","").endswith("FAILED") for x in rows)
                            except (OSError,ValueError):pass
                        print("RAL_ISAAC_HEARTBEAT",json.dumps(dict(pid=proc.pid,elapsed_s=round(now-started,1),
                            silent_s=round(now-last_output,1),phase=phase,spawned=spawned,failed=failed,total=len(ids),
                            last_log_line=last_line),ensure_ascii=False),flush=True)
                        last_print=now
                    if now-started>=a.timeout:
                        stop(proc);rc="TIMEOUT";break
                    time.sleep(.5)
                else:rc=proc.returncode
                drain()
            except BaseException:
                stop(proc);raise
        print("RAL_ISAAC_WORKER_EXIT",json.dumps(dict(returncode=rc,elapsed_s=round(time.monotonic()-started,1),log=str(logpath))),flush=True)
        rows=completed(folder,ids)
        if rows is not None:
            ingest(rows,folder,rc)
            return
        # A failure before the simulation app is ready is not attributable to
        # an object. Avoid recursively launching 31 workers for a broken runtime.
        startup=folder/"startup.json"
        phase=read(startup).get("status") if startup.is_file() else None
        if phase!="APP_READY":
            save()
            raise RuntimeError("Isaac worker did not reach APP_READY; inspect "+str(logpath))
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
