#!/usr/bin/env python3
"""Freeze every native GOMP USD asset and optional independent additions.
No USD-to-MJCF conversion; no selection by grasp success. Standard library only.
The official 86 are an audit corpus, NOT a formal expanded training corpus.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

COUNTS={"seen":66,"unseen":20}
def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix(p.suffix+".tmp");t.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n");t.replace(p)
def read(p):return json.loads(Path(p).read_text())
def scale3(x):
    import math
    v=[float(x)]*3 if isinstance(x,(int,float)) else list(map(float,x))
    if len(v)!=3 or any(not math.isfinite(y) or y<=0 for y in v):raise ValueError("Invalid scale")
    return v
def build(root,extra=None):
    rows=[];hashes={};used=set();missing=[]
    for split,n in COUNTS.items():
        f=root/(split+".json");lst=read(f);hashes[split]=sha(f)
        if len(lst)!=n:raise RuntimeError(f"Official {split}: {len(lst)} != {n}")
        ids=set()
        for j,e in enumerate(lst):
            i=int(e.get("id",j))
            if i in ids:raise RuntimeError("Duplicate official ID")
            ids.add(i)
            prefix="data/GOMP_USD/"
            raw=e["usd_path"]
            if not raw.startswith(prefix):raise RuntimeError("Unexpected USD path "+raw)
            rel=Path(raw[len(prefix):])
            if rel.is_absolute() or ".." in rel.parts:raise RuntimeError("Invalid asset path")
            path=root/rel
            oid=f"gomp_{split}_{i:03d}"
            digest=sha(path) if path.is_file() else None
            if digest is None:missing.append(oid)
            else:used.add(digest)
            rows.append(dict(object_id=oid,source="GOMP",official_id=i,official_split=split,
                             split="train" if split=="seen" else "unseen",
                             usd_relpath=str(rel),usd_path=str(path.resolve()),scale=scale3(e["scale"]),
                             source_sha256=digest))
    if extra:
        for x in read(extra):
            oid=x["object_id"];p=Path(x["usd_path"]).resolve()
            if not re.fullmatch(r"extra_[A-Za-z0-9_-]+",oid) or x["split"] not in ("train","unseen"):raise ValueError("Invalid extra ID/split")
            if not p.is_file() or p.suffix.lower() not in (".usd",".usda",".usdc"):raise RuntimeError("Extra must be a real native USD: "+str(p))
            h=sha(p)
            if h in used:raise RuntimeError("Duplicate source file: "+oid)
            used.add(h);rows.append(dict(object_id=oid,source=x["source"],source_id=x["source_id"],split=x["split"],
                                        usd_path=str(p),scale=scale3(x.get("scale",1.)),source_sha256=h))
    if len({x["object_id"] for x in rows})!=len(rows):raise RuntimeError("Duplicate object IDs")
    counts={s:sum(x["split"]==s for x in rows) for s in ("train","unseen")}
    return dict(protocol="ral_isaac_native_assets_v1",official_counts=COUNTS,official_list_sha256=hashes,
                counts=counts,missing=missing,objects=rows,
                expanded=(counts["train"]>66 and counts["unseen"]>20),
                note="Official object IDs/scales unchanged. Extra source hashes prevent byte-identical duplicates only; geometric identity needs separate audit.")
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gomp-usd",type=Path,default=Path("../RAL_MuJoCo/data/GOMP_USD"))
    p.add_argument("--extra-list",type=Path)
    p.add_argument("--out",type=Path,default=(Path(__file__).resolve().parent.parent/"assets"/"gomp_manifest.json"))
    p.add_argument("--formal",action="store_true",help="Require at least 100 train and 39 unseen objects")
    a=p.parse_args();m=build(a.gomp_usd,a.extra_list)
    if m["missing"]:
        print("RAL_MANIFEST_MISSING",json.dumps(m["missing"]),flush=True);return 2
    if a.out.exists():
        old=read(a.out)
        if old!=m:raise RuntimeError("Refusing to overwrite a different frozen manifest; specify a new --out and verify asset hashes")
    else:write(a.out,m)
    print("RAL_ISAAC_MANIFEST",json.dumps({k:v for k,v in m.items() if k!="objects"}),flush=True)
    if m["missing"]:return 2
    if a.formal and (m["counts"]["train"]<100 or m["counts"]["unseen"]<39):return 2
    return 0
if __name__=="__main__":raise SystemExit(main())
