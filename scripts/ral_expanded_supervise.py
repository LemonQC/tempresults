#!/usr/bin/env python3
"""Run expanded collection in fresh processes, resume atomic journal after SIGSEGV.

No change to sampling, labels, physical evaluator or collected datasets.
Run from project root. Stops on repeated same-state native crashes or ordinary
Python/config errors. Do not run a second collector on the same output.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import time
import numpy as np


def progress(root, drops, eval_drops):
    p=root/"atomic_collection.npz"
    if not p.exists():
        if (root/"dataset.npz").exists() or (root/"samples.json").exists():
            raise RuntimeError("Missing authoritative collection journal")
        return 0,False,("train",0)
    with np.load(p,allow_pickle=False) as f:
        rows=json.loads(str(f["records"].item()))
        complete=bool(f["discovery_done"].item())
        qlen=len(f["qpos"]);slen=len(f["states"])
    ids=[r["state_index"] for r in rows if r["state_index"] is not None]
    if ids!=list(range(qlen)) or qlen!=slen:
        raise RuntimeError("Journal is inconsistent")
    expected=[("train",i) for i in range(drops)]+[("test",i) for i in range(eval_drops)]
    actual=[(r["split"],r["attempt"]) for r in rows]
    if actual!=expected[:len(actual)] or len(actual)>len(expected):
        raise RuntimeError("Journal does not match the requested sampling sequence")
    if complete and len(actual)!=len(expected):
        raise RuntimeError("Journal marked complete before requested budget")
    return len(actual),complete,expected[len(actual)] if len(actual)<len(expected) else None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene",default="scenes/m3_seen_011.xml")
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--seed",type=int,default=173031)
    p.add_argument("--drops",type=int,default=1000)
    p.add_argument("--eval-drops",type=int,default=200)
    p.add_argument("--batch-size",type=int,default=25)
    p.add_argument("--max-stalls",type=int,default=3)
    p.add_argument("--source-config",default="outputs/ral_graspnet_dataset/config.json")
    p.add_argument("--graspnet-root",default="third_party/graspnet-baseline")
    p.add_argument("--graspnet-checkpoint",default="third_party/graspnet-baseline/checkpoint-rs.tar")
    a=p.parse_args()
    if min(a.drops,a.eval_drops,a.batch_size,a.max_stalls)<1:p.error("positive counts required")
    a.out.mkdir(parents=True,exist_ok=True)
    lock=(a.out/".collector_supervisor.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cp=a.out/"config.json"
    if cp.exists():
        cfg=json.loads(cp.read_text())
        if any(cfg.get(k)!=v for k,v in dict(scenes=[a.scene],seed=a.seed,drops=a.drops,eval_drops=a.eval_drops).items()):
            raise RuntimeError("Existing collection configuration differs")
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    root=a.out/Path(a.scene).stem
    worker=Path(__file__).with_name("ral_expanded_collect.py")
    cmd=[sys.executable,"-X","faulthandler","-u",str(worker),
         "--scene",a.scene,"--out",str(a.out),"--seed",str(a.seed),
         "--drops",str(a.drops),"--eval-drops",str(a.eval_drops),
         "--source-config",a.source_config,"--graspnet-root",a.graspnet_root,
         "--graspnet-checkpoint",a.graspnet_checkpoint,"--limit",str(a.batch_size)]
    stalls=0
    while True:
        before,complete,next_state=progress(root,a.drops,a.eval_drops)
        if complete:
            print("RAL_SUPERVISOR_COMPLETE",before,flush=True)
            return 0
        if next_state is not None:
            split,i=next_state
            partial=root/"details"/"discover"/split/f"drop_{i:04d}"
            if partial.exists():
                archive=root/"interrupted_attempts"/split
                archive.mkdir(parents=True,exist_ok=True)
                dest=archive/f"drop_{i:04d}_{time.time_ns()}"
                os.replace(partial,dest)
                print("RAL_SUPERVISOR_ARCHIVE",str(dest),flush=True)
        print("RAL_SUPERVISOR_START",json.dumps(dict(committed=before,next_state=next_state,batch=a.batch_size)),flush=True)
        result=subprocess.run(cmd)
        after,complete,next_state=progress(root,a.drops,a.eval_drops)
        print("RAL_SUPERVISOR_EXIT",json.dumps(dict(returncode=result.returncode,before=before,after=after,next_state=next_state)),flush=True)
        if result.returncode not in (0,-signal.SIGSEGV,-signal.SIGABRT):
            raise RuntimeError("Worker failed with ordinary error; inspect log before restart")
        if complete and result.returncode==0:
            print("RAL_SUPERVISOR_COMPLETE",after,flush=True)
            return 0
        # If the worker crashed after writing the final journal, run once
        # more to regenerate derived exports before declaring completion.
        if complete:
            retry=subprocess.run(cmd)
            if retry.returncode:raise RuntimeError("Final export regeneration failed")
            print("RAL_SUPERVISOR_COMPLETE",after,flush=True)
            return 0
        stalls=stalls+1 if after==before else 0
        if stalls>=a.max_stalls:
            raise RuntimeError(f"Repeated no-progress crash at {next_state}; no sample skipped or mislabeled")
        if result.returncode==0 and after==before:
            raise RuntimeError("Worker exited normally without advancing journal")


if __name__=="__main__":
    raise SystemExit(main())
