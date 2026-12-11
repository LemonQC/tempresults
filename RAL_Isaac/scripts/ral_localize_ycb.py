#!/usr/bin/env python3
"""Localize the exact USD dependencies of six YCB PPO assets without editing
the original GOMP wrappers or manifest. Downloads use curl (shell proxy).
Run from RAL_Isaac with the existing Isaac Python/pxr environment.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from urllib.parse import urljoin, urlsplit

# Capture the user's shell proxy and certificate environment before Kit startup.
_CURL_ENV = os.environ.copy()

# In an IsaacLab conda environment pxr is exposed after Kit starts.
# Prefer an already available OpenUSD installation; never pip-install into Isaac.
_app = None
try:
    from pxr import Sdf, Usd, UsdPhysics, UsdUtils
except ModuleNotFoundError as exc:
    if exc.name != "pxr":
        raise
    from isaaclab.app import AppLauncher
    _launcher = AppLauncher(headless=True)
    _app = _launcher.app
    from pxr import Sdf, Usd, UsdPhysics, UsdUtils

IDS={"gomp_seen_001","gomp_seen_002","gomp_seen_004","gomp_seen_005","gomp_seen_006","gomp_seen_007"}
USD_EXT={".usd",".usdc",".usda"}
HOST="omniverse-content-production.s3-us-west-2.amazonaws.com"
# NVIDIA Kit built-in MDL modules are not relative to the USD layer.
BUILTIN_MDL={"OmniPBR.mdl","OmniPBR_ClearCoat.mdl","OmniSurface.mdl","OmniSurfaceLite.mdl","OmniGlass.mdl","OmniUE4Base.mdl","nvidia/aux_definitions.mdl","nvidia/core_definitions.mdl"}

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,default=Path("assets/gomp_manifest.json"))
    p.add_argument("--cache",type=Path,default=Path("assets/local_ycb_cache"))
    p.add_argument("--out",type=Path,default=Path("assets/gomp_manifest_local_ycb.json"))
    p.add_argument("--split",choices=["pilot","train","unseen","all"],default="pilot")
    p.add_argument("--asset-root",type=Path,help="Override original GOMP_USD root; verify original SHA256")
    p.add_argument("--continue-on-error",action="store_true",help="Record every unavailable asset; output contains verified assets only")
    a=p.parse_args()
    a.cache=a.cache.resolve()
    src=json.loads(a.manifest.read_text())
    dst=copy.deepcopy(src)
    selected=[r for r in dst["objects"] if (r["object_id"] in IDS if a.split=="pilot" else a.split=="all" or r["split"]==a.split)]
    expected={r["object_id"] for r in selected}
    if not expected:raise RuntimeError("Empty selected asset split")
    failures={};ready=[]
    raw=a.cache/"raw"; localized=a.cache/"localized"
    raw.mkdir(parents=True,exist_ok=True); localized.mkdir(parents=True,exist_ok=True)
    memo={}; downloads={}; layers={}; builtin_mdl=set()
    def remote(s):
        return urlsplit(s).scheme in ("http","https")
    def get_raw(origin):
        if not remote(origin):
            f=Path(origin)
            if not f.is_file():raise FileNotFoundError(origin)
            return f
        u=urlsplit(origin)
        if u.scheme!="https" or u.hostname!=HOST:raise RuntimeError("Unsupported remote asset: "+origin)
        f=raw/hashlib.sha256(origin.encode()).hexdigest()/Path(u.path).name
        f.parent.mkdir(parents=True,exist_ok=True)
        if not f.is_file():
            tmp=f.with_name(f.name+".part")
            print("DOWNLOAD",origin,flush=True)
            tmp.unlink(missing_ok=True)
            # Older Ubuntu curl does not support --retry-all-errors.
            # Retry every failed transfer in Python instead.
            cmd=["curl","--fail","--location","--http1.1","--connect-timeout","15",
                 "--max-time","120","--silent","--show-error","--output",str(tmp),origin]
            import time
            for attempt in range(5):
                tmp.unlink(missing_ok=True)
                rc=subprocess.run(cmd,env=_CURL_ENV).returncode
                if rc==0 and tmp.is_file() and tmp.stat().st_size:
                    break
                tmp.unlink(missing_ok=True)
                if attempt==4:
                    raise RuntimeError(f"curl exit {rc}; failed to download {origin}. "
                                       f"Download in your shell into {f} and rerun.")
                print(f"DOWNLOAD_RETRY {attempt+1}/4 curl_exit={rc}",flush=True)
                time.sleep(2)
            if not tmp.stat().st_size:raise RuntimeError("Empty remote asset: "+origin)
            tmp.replace(f)
        downloads[origin]=dict(path=str(f),sha256=digest(f))
        return f
    def resolve(origin,path):
        if remote(path):return path
        if urlsplit(path).scheme:raise RuntimeError("Unsupported asset URI: "+path)
        if remote(origin):return urljoin(origin,path)
        return str((Path(origin).parent/path).resolve())
    def localize(origin):
        if origin in memo:return memo[origin]
        f=get_raw(origin)
        if f.suffix.lower() not in USD_EXT:
            return str(f.resolve())
        dest=localized/hashlib.sha256(origin.encode()).hexdigest()/f.name
        dest.parent.mkdir(parents=True,exist_ok=True)
        memo[origin]=str(dest)
        layer=Sdf.Layer.OpenAsAnonymous(str(f))
        if not layer:raise RuntimeError("Cannot open USD layer "+origin)
        errors=[]
        def modify(path):
            if not path:return path
            if path in BUILTIN_MDL:
                builtin_mdl.add(path)
                print("KIT_BUILTIN_MDL",path,flush=True)
                return path
            try:
                if "<UDIM>" in path or "[" in path:raise RuntimeError("Pattern/package dependency needs explicit handling: "+path)
                return localize(resolve(origin,path))
            except Exception as e:
                errors.append(str(e))
                return path
        UsdUtils.ModifyAssetPaths(layer,modify)
        if errors:raise RuntimeError("Unresolved dependencies in "+origin+": "+"; ".join(errors))
        tmp=dest.with_name(dest.stem+".tmp"+dest.suffix)
        if not layer.Export(str(tmp)):raise RuntimeError("Cannot export "+str(dest))
        tmp.replace(dest)
        layers[origin]=dict(raw_sha256=digest(f),localized_path=str(dest),localized_sha256=digest(dest))
        return str(dest)
    converted=[]
    for row in selected:
        try:
            original=Path(row["usd_path"]).resolve()
            if a.asset_root is not None:
                rel=row.get("usd_relpath") or str(original).split("/GOMP_USD/",1)[-1]
                original=(a.asset_root/rel).resolve()
            if digest(original)!=row["source_sha256"]:raise RuntimeError("Original GOMP hash mismatch "+row["object_id"])
            target=Path(localize(str(original)))
            # Verify recursively resolved dependencies and actual composed physics.
            dep_layers,assets,unresolved=UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(target)))
            # USD dependency walking need not resolve Kit/RTX built-in MDL search
            # names. Do not waive missing textures, geometry or arbitrary MDL files.
            remaining=[str(x) for x in unresolved if str(x) not in BUILTIN_MDL]
            if remaining:raise RuntimeError("Unresolved USD dependencies: "+str(remaining))
            for dep in list(assets)+[x.realPath for x in dep_layers if x.realPath]:
                if remote(str(dep)):raise RuntimeError("Remote dependency remains: "+str(dep))
            stage=Usd.Stage.Open(str(target))
            if not stage:raise RuntimeError("Cannot compose "+str(target))
            prim=stage.GetDefaultPrim()
            if not prim:raise RuntimeError("Missing default prim: "+str(target))
            nodes=list(Usd.PrimRange(prim,Usd.TraverseInstanceProxies()))
            bodies=[str(x.GetPath()) for x in nodes if x.HasAPI(UsdPhysics.RigidBodyAPI)]
            colliders=[str(x.GetPath()) for x in nodes if x.HasAPI(UsdPhysics.CollisionAPI)]
            if len(bodies)!=1 or not colliders:raise RuntimeError("Invalid rigid object "+row["object_id"]+" bodies="+str(bodies)+" colliders="+str(colliders))
            row["original_usd_path"]=str(original);row["original_source_sha256"]=row["source_sha256"]
            row["usd_path"]=str(target);row["source_sha256"]=digest(target)
            row["rigid_root_suffix"]=bodies[0][len(str(prim.GetPath())):]
            converted.append(row["object_id"]);ready.append(row)
            print("YCB_LOCAL_OK",row["object_id"],"rigid",len(bodies),"colliders",len(colliders),flush=True)
        except Exception as exc:
            failures[row["object_id"]]=str(exc)
            print("GOMP_ASSET_FAILED",row["object_id"],str(exc),flush=True)
            # A failed recursive walk may have left memo entries without files.
            memo.clear()
            if not a.continue_on_error:raise
    if a.split!="pilot":
        dst["objects"]=ready
        dst["localization_split"]=a.split
        dst["localization_expected"]=len(expected)
        dst["localization_failed"]=failures
    elif set(converted)!=expected:raise RuntimeError("Incomplete pilot assets")
    report=dict(protocol="exact_source_usd_localization_v1",source_manifest=str(a.manifest.resolve()),source_manifest_sha256=digest(a.manifest),objects=converted,expected=sorted(expected),failed=failures,split=a.split,downloads=downloads,layers=layers,builtin_mdl=sorted(builtin_mdl),notes="Asset paths rewritten only; original GOMP files untouched; no 4.5 substitutions. Kit built-in MDL resolution is deferred to the renderer.")
    def write(p,obj):
        p.parent.mkdir(parents=True,exist_ok=True)
        tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(obj,indent=2));tmp.replace(p)
    write(a.cache/("localization_report.json" if a.split=="pilot" else f"localization_{a.split}_report.json"),report)
    write(a.out,dst)
    print("YCB_LOCAL_READY",a.out.resolve(), "verified",len(converted),"expected",len(expected),"failed",len(failures),flush=True)
    if not ready:raise RuntimeError("No verified assets")

if __name__=="__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        # Kit shutdown can otherwise conceal a failure or replace its exit code.
        if _app is not None:
            os._exit(1)
        raise
    if _app is not None:
        _app.close()
