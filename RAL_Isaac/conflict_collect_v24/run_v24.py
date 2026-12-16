#!/usr/bin/env python3
"""Run V24.2 homogeneous GPU batches with execution-path preflight."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from collections import Counter
from cache_tools import read,write,sha,resolve_manifest
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
IDS=["gomp_seen_001","gomp_seen_002","gomp_seen_005"]
def shared_repo(name):
    candidates=(ROOT.parent/name,ROOT.parent.parent/name)
    return next((p for p in candidates if p.is_dir()),candidates[0])
def cache_ready(path,ids):
    path=Path(path)
    if not (path/"run_config.json").is_file():return False
    return all((path/oid/"cache.npz").is_file() and (path/oid/"meta.json").is_file() for oid in ids)
def resolve_cache_path(requested,ids):
    requested=Path(requested).expanduser().resolve()
    if cache_ready(requested,ids):return requested
    # The working checkout is often tempresults/RAL_Isaac, while the frozen
    # V21 cache remains in the sibling canonical RAL_Isaac checkout.
    canonical=ROOT.parent.parent/"RAL_Isaac"/"outputs"/"conflict_protocol_v21"
    if requested==(ROOT/"outputs"/"conflict_protocol_v21").resolve() and cache_ready(canonical,ids):
        print("V24_CACHE_AUTO_RESOLVED",str(canonical.resolve()),flush=True)
        return canonical.resolve()
    missing=[]
    if not (requested/"run_config.json").is_file():missing.append(str(requested/"run_config.json"))
    for oid in ids:
        for name in ("cache.npz","meta.json"):
            if not (requested/oid/name).is_file():missing.append(str(requested/oid/name))
    raise FileNotFoundError(
        "Frozen V21 cache is missing or incomplete. Expected files:\n  "+
        "\n  ".join(missing[:12])+
        "\nFind the existing cache with: find ~/cipan/lemon -path '*/conflict_protocol_v21/run_config.json' -print"+
        "\nThen pass --cache /absolute/path/to/conflict_protocol_v21. Do not create an empty cache or regenerate it for this replay."
    )
def git_info():
    try:
        sha=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
        branch=subprocess.check_output(["git","branch","--show-current"],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
        dirty=bool(subprocess.check_output(["git","status","--porcelain"],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip())
        return dict(sha=sha,branch=branch,dirty=dirty)
    except Exception:
        return dict(sha="unknown",branch="unknown",dirty=None)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    ral_mujoco=shared_repo("RAL_MuJoCo")
    p.add_argument("--ids",nargs="+",default=IDS);p.add_argument("--envs",type=int,default=8)
    p.add_argument("--rounds",type=int,default=2);p.add_argument("--top-k",type=int,default=10);p.add_argument("--search",type=int,default=64)
    p.add_argument("--seed",type=int,default=73024);p.add_argument("--device",default="cuda:0");p.add_argument("--drop",choices=["so3","support"],default="so3")
    p.add_argument("--out",type=Path,default=ROOT/"outputs/conflict_collect_v24_2")
    p.add_argument("--cache",type=Path,default=ROOT/"outputs/conflict_protocol_v21")
    p.add_argument("--manifest",type=Path,default=ROOT/"assets/gomp_manifest.json")
    p.add_argument("--local-manifest",type=Path,default=ROOT/"assets/gomp_manifest_local_ycb.json")
    p.add_argument("--asset-root",type=Path,default=ral_mujoco/"data/GOMP_USD")
    p.add_argument("--contract",type=Path,default=ROOT/"assets/sr5_contract.json")
    p.add_argument("--robot-urdf",type=Path,default=ral_mujoco/"RobotSR5/source/assembled_portable.urdf")
    p.add_argument("--clearance",type=float,default=.003);p.add_argument("--settle-timeout-s",type=float,default=24.0);p.add_argument("--prepare-only",action="store_true");p.add_argument("--run-prepared",action="store_true");p.add_argument("--selftest",action="store_true")
    a=p.parse_args()
    if a.selftest:
        from cache_tools import selftest
        selftest()
        import py_compile
        for f in ("ral_isaac_state_collect.py","ral_isaac_state_bank.py","ral_v24_collect.py"):py_compile.compile(str(HERE/f),doraise=True)
        py_compile.compile(str(ROOT/"scripts"/"ral_isaac_tensor_executor.py"),doraise=True)
        print("V24.2 OFFLINE SELFTEST PASS");return
    if not 1<=a.envs<=32 or a.top_k not in (1,3,10,30) or not a.top_k<=a.search<=256 or a.rounds<1 or a.clearance<0 or a.settle_timeout_s<=0 or len(set(a.ids))!=len(a.ids):raise ValueError("Invalid V24 budget")
    a.out=a.out.resolve();a.cache=a.cache.resolve();a.out.mkdir(parents=True,exist_ok=True)
    planfile=a.out/"plan.json"
    if a.run_prepared:
        if not planfile.is_file():
            raise FileNotFoundError(
                f"No prepared V24.2 plan found: {planfile}\n"
                "Run this command first (using the SAME --out directory):\n"
                f"  {sys.executable} -u {HERE.relative_to(ROOT)}/run_v24.py "
                f"--envs {a.envs} --rounds {a.rounds} --top-k {a.top_k} "
                f"--search {a.search} --drop {a.drop} "
                f"--settle-timeout-s {a.settle_timeout_s} "
                f"--out {a.out} --prepare-only"
            )
        plan=read(planfile)
        current_code=git_info()
        if plan.get("code_commit_sha") not in (None,"unknown") and current_code["sha"]!=plan["code_commit_sha"]:
            raise RuntimeError("Code commit changed after prepare; prepare a new output directory")
        if plan.get("code_branch") not in (None,"unknown") and current_code["branch"]!=plan["code_branch"]:
            raise RuntimeError("Code branch changed after prepare; prepare a new output directory")
    else:
        if planfile.exists():raise RuntimeError("Existing plan: use --run-prepared or new --out")
        a.cache=resolve_cache_path(a.cache,a.ids)
        manifest,assets=resolve_manifest(a,a.cache,a.ids,a.out)
        if set(assets)!=set(a.ids):raise ValueError("Missing selected manifest objects")
        for oid in a.ids:
            if not (a.cache/oid/"cache.npz").is_file():raise FileNotFoundError(a.cache/oid/"cache.npz")
        code=git_info()
        plan=dict(protocol="ral_v24_2_plan",code_commit_sha=code["sha"],code_branch=code["branch"],code_worktree_dirty=code["dirty"],ids=a.ids,envs=a.envs,rounds=a.rounds,top_k=a.top_k,search=a.search,seed=a.seed,device=a.device,drop=a.drop,clearance=a.clearance,settle_timeout_s=a.settle_timeout_s,cache=str(a.cache),manifest=str(manifest),manifest_sha256=sha(manifest),contract=str(a.contract.resolve()),contract_sha256=sha(a.contract),robot_urdf=str(a.robot_urdf.resolve()),robot_urdf_sha256=sha(a.robot_urdf),cache_hashes={oid:{f:sha(a.cache/oid/f) for f in ("cache.npz","meta.json")} for oid in a.ids},cache_config_sha256=sha(a.cache/"run_config.json"))
        write(planfile,plan)
    print("V24_PLAN",json.dumps(plan),flush=True)
    if a.prepare_only:return
    if sha(plan["manifest"])!=plan["manifest_sha256"] or sha(plan["contract"])!=plan["contract_sha256"] or sha(plan["robot_urdf"])!=plan["robot_urdf_sha256"]:raise RuntimeError("Prepared asset/controller input changed")
    cache=Path(plan["cache"])
    if sha(cache/"run_config.json")!=plan["cache_config_sha256"]:raise RuntimeError("Cache configuration changed")
    for oid,fs in plan["cache_hashes"].items():
        for f,h in fs.items():
            if sha(cache/oid/f)!=h:raise RuntimeError("Cache changed: "+oid+"/"+f)
    env=os.environ.copy();bad=(Path.home()/".cache/ral_usd_core").resolve()
    env["PYTHONPATH"]=os.pathsep.join(x for x in env.get("PYTHONPATH","").split(os.pathsep) if x and Path(x).resolve()!=bad)
    env.update(RAL_V24_CACHE=plan["cache"],RAL_V24_CLEARANCE=str(plan["clearance"]),RAL_V24_SEARCH=str(plan["search"]),
        RAL_V24_CODE_SHA=str(plan.get("code_commit_sha","unknown")),RAL_V24_CODE_BRANCH=str(plan.get("code_branch","unknown")),
        RAL_V24_CODE_DIRTY=str(plan.get("code_worktree_dirty","unknown")))
    summaries=[];failures=[]
    for j,oid in enumerate(plan["ids"]):
        dst=a.out/oid;report=dst/"v24_summary.json"
        if report.is_file() and read(report).get("status")=="COMPLETE":
            summaries.append(read(report));continue
        if dst.exists():
            k=1
            while dst.with_name(dst.name+"_partial_"+str(k)).exists():k+=1
            dst.rename(dst.with_name(dst.name+"_partial_"+str(k)))
        dst.mkdir()
        cmd=[sys.executable,"-u",str(HERE/"ral_isaac_state_collect.py"),"--manifest",plan["manifest"],"--contract",plan["contract"],"--robot-urdf",plan["robot_urdf"],"--object-id",oid,"--num-envs",str(plan["envs"]),"--rounds",str(plan["rounds"]),"--seed",str(plan["seed"]+j*100003),"--drop-mode",plan["drop"],"--spatial-state-collect","--spatial-preflight",str(max(12,plan["top_k"])),"--top-k",str(plan["top_k"]),"--min-hard-attempts","1","--reverse-per-positive","0","--tensor-executor","--cartesian-plan","--grasp-controller","joint","--robot-dynamics","gomp","--settle-timeout-s",str(plan["settle_timeout_s"]),"--archive-mode","key","--width","320","--height","240","--headless","--enable_cameras","--exit-on-complete","--out",str(dst)]
        write(dst/"command.json",cmd)
        with (dst/"console.log").open("w") as f:
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace",bufsize=1)
            for line in proc.stdout:
                f.write(line);f.flush()
                if line.startswith(("V24_","RAL_LIVE","RAL_BANK_BATCH","RAL_SR5_FATAL","Traceback")):print(line,end="",flush=True)
            rc=proc.wait()
        if report.is_file():summaries.append(read(report))
        if rc or not report.is_file() or read(report).get("status")!="COMPLETE":failures.append(dict(object_id=oid,returncode=rc));break
    totals=Counter();statuses=Counter();budgets={}
    for s in summaries:
        totals.update(s["totals"]);statuses.update(s["trial_statuses"])
        for k,v in s["budget"].items():budgets.setdefault(k,Counter()).update(v)
    result=dict(protocol="ral_v24_2_campaign",code_commit_sha=plan.get("code_commit_sha"),code_branch=plan.get("code_branch"),code_worktree_dirty=plan.get("code_worktree_dirty"),completed=not failures and len(summaries)==len(plan["ids"]),failures=failures,totals=dict(totals),trial_statuses=dict(statuses),budget={k:dict(v) for k,v in budgets.items()},objects=summaries,warning="Finite fixed-cache trials with privileged poses. Shared pregrasp/approach/lift table-clearance path preflight; full-arm mesh collision is not proven. No ungraspability, no interaction, no learning.")
    write(a.out/"summary.json",result);print("V24_SUMMARY",json.dumps(result),flush=True)
    if not result["completed"]:sys.exit(2)
if __name__=="__main__":main()
