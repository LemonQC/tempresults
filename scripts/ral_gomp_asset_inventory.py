#!/usr/bin/env python3
"""Reconcile the official GOMP USD split lists with local SR5 scene candidates.
No downloads, asset generation, selection by grasp success, or physics changes.
Scene names are candidate mappings only; provenance must be verified before use.
"""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

def read(p):return json.loads(Path(p).read_text())

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gomp-usd",type=Path,required=True,help="Local directory containing official seen.json and unseen.json")
    p.add_argument("--scenes",type=Path,default=Path("scenes"))
    p.add_argument("--out",type=Path,default=Path("outputs/ral_gomp_assets_v1/inventory.json"))
    a=p.parse_args();rows=[];splits={}
    for split in ("seen","unseen"):
        f=a.gomp_usd/(split+".json")
        if not f.is_file():raise FileNotFoundError(f)
        entries=read(f)
        if not isinstance(entries,list):raise ValueError("Expected official list: "+str(f))
        ids=set()
        for entry in entries:
            i=int(entry["id"])
            if i in ids:raise ValueError("Duplicate official ID in "+split)
            ids.add(i)
            source=entry["usd_path"];scale=entry["scale"]
            if len(scale)!=3 or any(float(s)<=0 for s in scale):raise ValueError("Bad official scale")
            prefix="data/GOMP_USD/"
            if not source.startswith(prefix):raise ValueError("Unexpected official USD path: "+source)
            usd=a.gomp_usd/source[len(prefix):]
            candidates=[a.scenes/f"m3_{split}_{i:03d}.xml",a.scenes/f"gomp_{split}_{i:03d}.xml"]
            candidates=[q for q in candidates if q.is_file()]
            mesh_info=[]
            for q in candidates:
                try:
                    root=ET.parse(q).getroot()
                    target=root.find(".//body[@name='target_object']")
                    meshname=None
                    if target is not None:
                        g=target.find("geom[@name='target_geom']")
                        if g is not None:meshname=g.get("mesh")
                    matches=[dict(m.attrib) for m in root.findall(".//asset/mesh") if m.get("name")==meshname]
                    mesh_info.append(dict(scene=str(q),scene_sha256=sha(q),target_mesh=meshname,mesh_assets=matches))
                except ET.ParseError as e:mesh_info.append(dict(scene=str(q),error=str(e)))
            rows.append(dict(split=split,official_id=i,usd_path=source,scale=scale,
                             asset_group=source[len(prefix):].split("/")[0],usd_exists=usd.is_file(),
                             usd_sha256=sha(usd) if usd.is_file() else None,
                             local_scene_candidates=mesh_info,
                             status="CANDIDATE_NOT_PROVEN" if candidates else "MISSING_SCENE"))
        subset=[r for r in rows if r["split"]==split]
        splits[split]=dict(official_entries=len(subset),official_list_sha256=sha(f),
                           local_usd_present=sum(r["usd_exists"] for r in subset),
                           scene_candidates=sum(bool(r["local_scene_candidates"]) for r in subset),
                           missing_scene_ids=[r["official_id"] for r in subset if not r["local_scene_candidates"]])
    result=dict(protocol="gomp_official_asset_reconciliation_v1",source=str(a.gomp_usd),
                splits=splits,objects=rows,
                note="Candidate ID matching is not verified asset provenance. Preserve all official entries and scale; do not silently replace or exclude objects.")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix(".tmp");tmp.write_text(json.dumps(result,indent=2)+"\n");tmp.replace(a.out)
    print(json.dumps(splits,indent=2));print("RAL_GOMP_ASSET_INVENTORY",a.out)
    return 0
if __name__=="__main__":raise SystemExit(main())
