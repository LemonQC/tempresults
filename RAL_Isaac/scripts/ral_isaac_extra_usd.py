#!/usr/bin/env python3
"""Convert local genuine GraspNet meshes to self-contained native USD assets.
Run with existing Python that has pxr and trimesh; no Isaac app/GPU required.
No mesh rescaling, no procedural replacement. Explicit candidate ID lists
are frozen independently of graspability. Deduplicate normalized geometry
within these extras; source overlap with GOMP still requires identity audit.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import trimesh
from pxr import Usd,UsdGeom,UsdPhysics,Gf,Vt
from ral_isaac_manifest import write,sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path("data/extra_objects"))
    p.add_argument("--ids",nargs="+",type=int,default=[i for i in range(33,88) if i not in (45,71)])
    p.add_argument("--train-count",type=int,default=34)
    p.add_argument("--seed",type=int,default=421031)
    a=p.parse_args()
    if len(set(a.ids))!=len(a.ids) or not 0<a.train_count<len(a.ids):p.error("Unique IDs and nonempty splits required")
    base=a.models/"models" if (a.models/"models").is_dir() else a.models
    a.out.mkdir(parents=True,exist_ok=True);rows=[];errors=[];seen={}
    ids=sorted(a.ids,key=lambda i:hashlib.sha256(f"{a.seed}:{i}".encode()).hexdigest())
    for j,i in enumerate(ids):
        oid=f"extra_graspnet_{i:03d}"
        try:
            root=base/f"{i:03d}"
            src=next((root/n for n in ("nontextured.ply","textured.obj") if (root/n).is_file()),None)
            if src is None:raise FileNotFoundError(root)
            m=trimesh.load(str(src),force="mesh",process=False)
            v=np.asarray(m.vertices,np.float64);f=np.asarray(m.faces,np.int64)
            if v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3 or len(v)<4 or not len(f) or not np.isfinite(v).all() or f.min()<0 or f.max()>=len(v):
                raise RuntimeError("Invalid mesh")
            size=np.ptp(v,axis=0)
            if min(size)<=1e-5 or max(size)>1.:raise RuntimeError("Suspicious metric dimensions "+str(size))
            normalized=(v-(v.min(0)+v.max(0))*.5)/max(size)
            key=hashlib.sha256(np.unique(np.round(normalized,6),axis=0).astype("<f8").tobytes()).hexdigest()
            if key in seen:raise RuntimeError("Duplicate geometry "+seen[key])
            seen[key]=oid
            dst=(a.out/(oid+".usd")).resolve()
            tmp=dst.with_name(dst.stem+".partial.usda")
            if tmp.exists():tmp.unlink()
            stage=Usd.Stage.CreateNew(str(tmp))
            UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z);UsdGeom.SetStageMetersPerUnit(stage,1.)
            mesh=UsdGeom.Mesh.Define(stage,"/Object")
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v.astype(np.float32)))
            mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f),3,np.int32)))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.astype(np.int32).ravel()))
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            mesh.CreateExtentAttr([Gf.Vec3f(*map(float,v.min(0))),Gf.Vec3f(*map(float,v.max(0)))])
            stage.SetDefaultPrim(mesh.GetPrim())
            UsdPhysics.RigidBodyAPI.Apply(mesh.GetPrim())
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
            UsdPhysics.MassAPI.Apply(mesh.GetPrim()).CreateDensityAttr(1000.)
            stage.GetRootLayer().Save();del mesh,stage
            tmp.replace(dst)
            rows.append(dict(object_id=oid,source="GraspNet-1Billion",source_id=i,
                         split="train" if j<a.train_count else "unseen",
                         usd_path=str(dst),scale=[1.,1.,1.],source_mesh_sha256=sha(src),dimensions_m=size.tolist(),
                         normalized_geometry_sha256=key))
            print("RAL_ISAAC_EXTRA_READY",oid,flush=True)
        except Exception as e:
            errors.append(dict(object_id=oid,error=repr(e)))
            print("RAL_ISAAC_EXTRA_FAILED",oid,repr(e),flush=True)
    write(a.out/"extra_build_report.json",dict(requested=len(ids),ready=len(rows),errors=errors,objects=rows,
          note="Cross-dataset semantic and geometric duplication not certified; review source IDs before formal use. Convex collision approximation."))
    if errors:return 2
    write(a.out/"extra_list.json",rows)
    print("RAL_ISAAC_EXTRAS_READY",len(rows),flush=True)
    return 0
if __name__=="__main__":raise SystemExit(main())
