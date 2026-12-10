#!/usr/bin/env python3
"""Inventory and resumable per-object collection/pool preparation for multi-object SR5.
Run from the existing RAL_MuJoCo root. No new environments or asset downloads.
Only real, distinct, compatible scenes count toward the requested object budget.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import numpy as np
import mujoco as mj

def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+".tmp");t.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n");t.replace(p)

def read(p):return json.loads(Path(p).read_text())

def inspect_scene(p):
    m=mj.MjModel.from_xml_path(str(p))
    def idx(k,n):
        j=mj.mj_name2id(m,k,n)
        if j<0:raise ValueError("missing "+n)
        return j
    g=idx(mj.mjtObj.mjOBJ_GEOM,"target_geom")
    b=idx(mj.mjtObj.mjOBJ_BODY,"target_object")
    if m.geom_bodyid[g]!=b:raise ValueError("target_geom not attached to target_object")
    if m.body_jntnum[b]!=1 or m.jnt_type[m.body_jntadr[b]]!=int(mj.mjtJoint.mjJNT_FREE):
        raise ValueError("target is not a single free rigid body")
    for i in range(1,7):idx(mj.mjtObj.mjOBJ_JOINT,f"joint{i}")
    for n in ("tabletop","ral_left_finger_collision_0","ral_right_finger_collision_0"):idx(mj.mjtObj.mjOBJ_GEOM,n)
    idx(mj.mjtObj.mjOBJ_KEY,"home")
    d=mj.MjData(m);mj.mj_resetDataKeyframe(m,d,idx(mj.mjtObj.mjOBJ_KEY,"home"));mj.mj_forward(m,d)
    typ=int(m.geom_type[g]);data=int(m.geom_dataid[g])
    if typ==int(mj.mjtGeom.mjGEOM_MESH):
        adr=int(m.mesh_vertadr[data]);n=int(m.mesh_vertnum[data])
        v=np.asarray(m.mesh_vert[adr:adr+n],dtype=np.float64)
        world=v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
        obj=(world-d.xpos[b])@d.xmat[b].reshape(3,3)
        pts=np.unique(np.round(obj,5),axis=0)
        shape=hashlib.sha256(pts.astype("<f8").tobytes()).hexdigest()
        dims=np.ptp(obj,axis=0).tolist()
    else:
        if typ!=int(mj.mjtGeom.mjGEOM_BOX):raise ValueError("non-mesh non-box primitive lacks exact geometry in current collector")
        dims=(2*m.geom_size[g]).tolist()
        shape=hashlib.sha256(np.r_[typ,np.round(m.geom_size[g],5)].astype("<f8").tobytes()).hexdigest()
    # Exact geometry fingerprint, not a semantic class label. Rescaled or
    # differently oriented meshes can require later manual duplicate audit.
    return dict(scene=str(p),object_id=p.stem,geometry_sha256=shape,dimensions_m=dims,
                mass_kg=float(m.body_mass[b]),geom_type=typ,nq=int(m.nq),nv=int(m.nv))

def inventory(a):
    seen=sorted(Path(a.scene_dir).glob(a.seen_glob))
    unseen=sorted(Path(a.scene_dir).glob(a.unseen_glob))
    rows=[];bad=[];dups=[];used={}
    for split,paths in (("train",seen),("unseen",unseen)):
        for p in paths:
            try:
                x=inspect_scene(p);x["split"]=split
                key=x["geometry_sha256"]
                if key in used:
                    dups.append(dict(scene=str(p),duplicate_of=used[key]));continue
                used[key]=str(p);rows.append(x)
            except Exception as e:bad.append(dict(scene=str(p),error=str(e)))
    tr=[x for x in rows if x["split"]=="train"];te=[x for x in rows if x["split"]=="unseen"]
    report=dict(compatible_train=len(tr),compatible_unseen=len(te),rejected=bad,duplicates=dups,objects=rows,
                note="Exact geometry fingerprint only; object instances not semantic categories. No automatic mesh fabrication.")
    write(a.out/"inventory.json",report)
    print("RAL_MULTI_INVENTORY",json.dumps({k:v for k,v in report.items() if k not in ("objects","rejected","duplicates")}),flush=True)
    if len(tr)<a.train_objects or len(te)<a.unseen_objects:
        raise RuntimeError(f"Not enough real unique compatible scenes: train {len(tr)}/{a.train_objects}, unseen {len(te)}/{a.unseen_objects}; inspect inventory.json and add real assets.")
    # Deterministic geometric diversity: sort normalized aspect ratios and
    # interleave evenly across this order instead of picking only first IDs.
    def select(xs,k):
        if k==0:return []
        xs=sorted(xs,key=lambda x:(tuple(np.sort(x["dimensions_m"])/(max(x["dimensions_m"])+1e-9)),x["object_id"]))
        ids=np.linspace(0,len(xs)-1,k,dtype=int)
        return [xs[i] for i in ids]
    rows=select(tr,a.train_objects)+select(te,a.unseen_objects)
    for i,x in enumerate(rows):
        x.update(index=i,collection_seed=a.seed+104729*i,owner="4090" if i%2==0 else "3090")
    manifest=dict(protocol="ral_multi_manifest_v1",train_objects=a.train_objects,unseen_objects=a.unseen_objects,
                  drops=a.drops,eval_drops=a.eval_drops,random_target=a.random_target,reverse_target=a.reverse_target,
                  min_refs=a.min_refs,min_eval=a.min_eval,seed=a.seed,objects=rows,
                  unseen_protocol="Object identity excluded from PPO; object-specific support/calibration positives collected separately from independent query states. Not zero-shot graspability.")
    p=a.out/"manifest.json"
    if p.exists() and read(p)!=manifest:raise RuntimeError("Existing manifest differs; keep frozen selection or choose new output")
    write(p,manifest);return manifest

def validate_full_manifest(manifest,gomp_usd=Path("data/GOMP_USD"),allow_pilot=False):
    if manifest.get("asset_protocol")!="official_gomp_full_plus_real_v1":
        if allow_pilot:return
        raise RuntimeError("Formal experiment requires full GOMP+extra asset manifest. Run ral_gomp_full_assets.py first; pilot requires explicit --allow-pilot.")
    rows=manifest["objects"]
    if len({x["object_id"] for x in rows})!=len(rows):raise RuntimeError("Duplicate object IDs")
    for official_split,split,n,key in (("seen","train",66,"train_objects"),("unseen","unseen",20,"unseen_objects")):
        f=Path(gomp_usd)/(official_split+".json")
        if hashlib.sha256(f.read_bytes()).hexdigest()!=manifest["official_list_sha256"][official_split]:
            raise RuntimeError("Local official GOMP list differs from manifest")
        raw=read(f)
        expected={int(e.get("id",j)):e for j,e in enumerate(raw)}
        xs=[x for x in rows if x["source"]=="GOMP" and x.get("official_split")==official_split]
        if len(expected)!=n or len(xs)!=n or {int(x["official_id"]) for x in xs}!=set(expected):
            raise RuntimeError("Missing or duplicate official GOMP IDs: "+official_split)
        for x in xs:
            e=expected[int(x["official_id"])]
            scale=np.asarray(e["scale"],float)
            if scale.ndim==0:scale=np.repeat(scale,3)
            if x["split"]!=split or x["source_path"]!=e["usd_path"] or not np.array_equal(x["scale"],scale):
                raise RuntimeError("Official GOMP identity/scale/split mismatch: "+x["object_id"])
        all_split=[x for x in rows if x["split"]==split]
        if len(all_split)!=manifest[key] or len(all_split)<=n:
            raise RuntimeError("Each split must be larger than GOMP: "+split)
    if any(x["split"] not in ("train","unseen") for x in rows):
        raise RuntimeError("Invalid object split")

def paths(root,x):
    d=root/"objects"/x["object_id"]
    return d,d/"collection"/x["object_id"]/"dataset.npz",d/"pool"

def command(cmd):
    print("RAL_MULTI_CMD",json.dumps(cmd),flush=True)
    subprocess.run(cmd,check=True)

def prepare(a,manifest):
    import torch
    if a.machine not in torch.cuda.get_device_name(0):raise RuntimeError("GPU mismatch")
    result={}
    p=a.out/f"prepare_{a.machine}.json"
    if p.exists():result=read(p)
    for x in manifest["objects"]:
        if a.shard=="owned" and x["owner"]!=a.machine:continue
        if a.split!="all" and x["split"]!=a.split:continue
        oid=x["object_id"];d,ds,pool=paths(a.out,x)
        try:
            if inspect_scene(Path(x["scene"]))["geometry_sha256"]!=x["geometry_sha256"]:
                raise RuntimeError("Geometry mismatch: "+oid)
            command([sys.executable,"-u","scripts/ral_expanded_supervise.py",
                     "--scene",x["scene"],"--out",str(d/"collection"),"--seed",str(x["collection_seed"]),
                     "--drops",str(manifest["drops"]),"--eval-drops",str(manifest["eval_drops"]),
                     "--batch-size",str(a.batch_size)])
            command([sys.executable,"-u","scripts/ral_expanded_pool.py","--dataset",str(ds),"--out",str(pool),
                     "--envs",str(a.pool_envs),"--random-target",str(manifest["random_target"]),
                     "--reverse-target",str(manifest["reverse_target"]),"--min-refs",str(manifest["min_refs"]),
                     "--min-eval",str(manifest["min_eval"]),"--max-batches",str(a.max_batches),
                     "--orientation-only","--orientation-threshold","15"])
            pr=read(pool/"pool_report.json")
            if pr["status"]!="READY":raise RuntimeError("pool not ready")
            result[oid]=dict(status="READY",split=x["split"],refs=pr["reference_count"],
                             test=pr["test"]["accepted"],reverse=pr["pools"]["reverse"]["accepted"])
        except Exception as e:
            result[oid]=dict(status="PREP_FAILED",split=x["split"],source=x.get("source"),error=repr(e),returncode=getattr(e,"returncode",None))
        write(p,result);print("RAL_MULTI_PREP",oid,json.dumps(result[oid]),flush=True)
    failures=[k for k,v in result.items() if v["status"]!="READY"]
    if failures:print("RAL_MULTI_PREP_FAILURES",failures,flush=True);return 2
    return 0

def export(a,manifest):
    # Include only derived data and physics identity, not large per-grasp
    # videos or journals. Do not overwrite another machine's raw journal.
    archive=a.out/f"prepared_{a.machine}.tar.gz"
    n=0
    with tarfile.open(archive,"w:gz") as t:
        t.add(a.out/"manifest.json",arcname="manifest.json")
        rp=a.out/f"prepare_{a.machine}.json"
        if rp.exists():t.add(rp,arcname=rp.name)
        for x in manifest["objects"]:
            if x["owner"]!=a.machine and a.shard=="owned":continue
            d,ds,pool=paths(a.out,x)
            for f in (ds,ds.parent/"expanded_summary.json",ds.parent.parent/"config.json",
                      pool/"config.json",pool/"pool_report.json",pool/"frozen_pool.npz"):
                if f.is_file():t.add(f,arcname=str(f.relative_to(a.out)))
            if (pool/"pool_report.json").exists() and read(pool/"pool_report.json")["status"]=="READY":n+=1
    print("RAL_MULTI_EXPORT",str(archive),n,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("inventory","prepare","export"))
    p.add_argument("--out",type=Path,default=Path("outputs/ral_gomp_full_v1"))
    p.add_argument("--gomp-usd",type=Path,default=Path("data/GOMP_USD"))
    p.add_argument("--allow-pilot",action="store_true",help="Explicitly allow a smaller non-formal corpus")
    p.add_argument("--scene-dir",default="scenes");p.add_argument("--seen-glob",default="m3_seen_*.xml")
    p.add_argument("--unseen-glob",default="m3_unseen_*.xml")
    p.add_argument("--train-objects",type=int,default=10);p.add_argument("--unseen-objects",type=int,default=3)
    p.add_argument("--drops",type=int,default=160);p.add_argument("--eval-drops",type=int,default=40)
    p.add_argument("--random-target",type=int,default=128);p.add_argument("--reverse-target",type=int,default=256)
    p.add_argument("--min-refs",type=int,default=8);p.add_argument("--min-eval",type=int,default=12)
    p.add_argument("--seed",type=int,default=421031);p.add_argument("--machine",choices=("4090","3090"))
    p.add_argument("--shard",choices=("owned","all"),default="owned")
    p.add_argument("--split",choices=("all","train","unseen"),default="all")
    p.add_argument("--pool-envs",type=int,default=256);p.add_argument("--batch-size",type=int,default=25)
    p.add_argument("--max-batches",type=int,default=24)
    a=p.parse_args()
    if a.train_objects<2 or a.unseen_objects<0:p.error("need at least two train objects")
    if a.mode=="inventory":
        if not a.allow_pilot:p.error("Use scripts/ral_gomp_full_assets.py for full corpus; --allow-pilot required for subset selection")
        inventory(a);return 0
    if not a.machine:p.error("--machine required")
    manifest=read(a.out/"manifest.json")
    validate_full_manifest(manifest,a.gomp_usd,a.allow_pilot)
    if a.mode=="prepare":return prepare(a,manifest)
    export(a,manifest);return 0

if __name__=="__main__":raise SystemExit(main())
