#!/usr/bin/env python3
"""Build a full official GOMP object manifest plus genuine additional meshes.
Preserves every official split entry, its native mesh and declared scale.
Uses a separate SR5 scene namespace; never changes m3 scenes or old training.
GraspNet non-YCB IDs are optional extension candidates, not invented assets.
Requires pxr (USD Python bindings), numpy, mujoco and trimesh for extra meshes.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from ral_multi_prepare import inspect_scene, write, read

PROTOCOL="ral_multi_manifest_v1"
OFFICIAL_COUNTS={"seen":66,"unseen":20}
GRASPNET_NON_YCB=tuple(i for i in range(33,88) if i not in (45,71))

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def scale3(x):
    a=np.asarray(x,dtype=float)
    if a.ndim==0:a=np.repeat(a,3)
    if a.shape!=(3,) or not np.isfinite(a).all() or np.any(a<=0):raise ValueError("Invalid scale")
    return a

def official(root):
    rows=[];hashes={}
    for split,n in OFFICIAL_COUNTS.items():
        p=root/(split+".json");entries=read(p);hashes[split]=sha(p)
        if not isinstance(entries,list) or len(entries)!=n:
            raise RuntimeError(f"Unexpected official {split} list length: {len(entries)} vs {n}; verify source")
        ids=set()
        for j,e in enumerate(entries):
            i=int(e.get("id",j))
            if i in ids:raise RuntimeError("Duplicate official ID")
            ids.add(i)
            raw=e["usd_path"];prefix="data/GOMP_USD/"
            if not raw.startswith(prefix):raise RuntimeError("Unexpected GOMP path: "+raw)
            rel=Path(raw[len(prefix):])
            if rel.is_absolute() or ".." in rel.parts:raise RuntimeError("Invalid source path")
            rows.append(dict(object_id=f"gomp_{split}_{i:03d}",split="train" if split=="seen" else "unseen",
                             source="GOMP",official_split=split,official_id=i,source_path=raw,
                             source_file=root/rel,scale=scale3(e["scale"]).tolist()))
    return rows,hashes

def usd_mesh(p,scale):
    from pxr import Usd,UsdGeom
    stage=Usd.Stage.Open(str(p.resolve()),load=Usd.Stage.LoadAll)
    if not stage:raise RuntimeError("Cannot open USD")
    root=stage.GetDefaultPrim()
    if not root:
        roots=list(stage.GetPseudoRoot().GetChildren())
        if len(roots)!=1:raise RuntimeError("No unique USD object root")
        root=roots[0]
    # Keep the already validated upstream layout path unchanged.
    prim=None
    if root.IsA(UsdGeom.Mesh):prim=root
    else:
        for child in root.GetChildren():
            if child.IsA(UsdGeom.Mesh):prim=child;break
            if child.GetName()=="geometry":
                for grand in child.GetChildren():
                    if grand.IsA(UsdGeom.Mesh):prim=grand;break
                if prim is not None:break
    if prim is not None:
        selected=[prim];selection="upstream_layout"
    else:
        # Some YCB assets have nested Xforms, references or instanceable
        # subtrees. Ordinary GetChildren()/Traverse() omit instance proxies.
        descendants=list(Usd.PrimRange(root,Usd.TraverseInstanceProxies()))
        meshes=[q for q in descendants if q.IsA(UsdGeom.Mesh)]
        def visible_render(q):
            image=UsdGeom.Imageable(q)
            return (image.ComputeVisibility()!=UsdGeom.Tokens.invisible and
                    image.ComputePurpose() in (UsdGeom.Tokens.default_,UsdGeom.Tokens.render))
        render=[q for q in meshes if visible_render(q)]
        def collision_named(q):
            rel=str(q.GetPath()).lower().split("/")
            return any("collision" in part or "collider" in part for part in rel)
        selected=[q for q in render if not collision_named(q)]
        if not selected:
            # Never silently substitute hidden collision geometry or another
            # object. Preserve useful composition evidence on failure.
            summary=dict(root=str(root.GetPath()),
                         prims=[dict(path=str(q.GetPath()),type=q.GetTypeName(),
                                     instance=bool(q.IsInstance()),proxy=bool(q.IsInstanceProxy()))
                                for q in descendants[:100]],
                         mesh_paths=[str(q.GetPath()) for q in meshes],
                         layers=[str(l.realPath) for l in stage.GetUsedLayers()])
            raise RuntimeError("No visible native render mesh in USD subtree: "+json.dumps(summary))
        selection="recursive_visible_mesh_instance_proxies"
    cache=UsdGeom.XformCache()
    root_inv=cache.GetLocalToWorldTransform(root).GetInverse()
    vertices=[];faces=[];offset=0
    for prim in selected:
        mesh=UsdGeom.Mesh(prim)
        v=np.asarray(mesh.GetPointsAttr().Get(),dtype=np.float64)
        counts=np.asarray(mesh.GetFaceVertexCountsAttr().Get(),dtype=int)
        ix=np.asarray(mesh.GetFaceVertexIndicesAttr().Get(),dtype=int)
        if counts.ndim!=1 or np.any(counts!=3) or ix.size!=3*len(counts):
            raise RuntimeError("Expected upstream triangular mesh: "+str(prim.GetPath()))
        f=ix.reshape(-1,3)
        if v.ndim!=2 or v.shape[1]!=3 or not len(v) or not len(f) or f.min()<0 or f.max()>=len(v):
            raise RuntimeError("Invalid mesh topology: "+str(prim.GetPath()))
        # USD uses row-vector composition. Preserve root-relative native
        # geometry and apply the official declared scale exactly once.
        transform=cache.GetLocalToWorldTransform(prim)*root_inv
        mat=np.asarray(transform,dtype=float)
        v=(v@mat[:3,:3]+mat[3,:3])*scale3(scale)
        if np.linalg.det(mat[:3,:3])<0:f=f[:,[0,2,1]]
        if mesh.GetOrientationAttr().Get()==UsdGeom.Tokens.leftHanded:f=f[:,[0,2,1]]
        vertices.append(v);faces.append(f+offset);offset+=len(v)
    layers=[]
    for layer in stage.GetUsedLayers():
        path=Path(layer.realPath) if layer.realPath else None
        if path is not None and path.is_file():layers.append(sha(path))
    return np.concatenate(vertices),np.concatenate(faces),dict(
        mesh_prim=str(selected[0].GetPath()),mesh_prims=[str(q.GetPath()) for q in selected],
        mesh_selection=selection,usd_meters_per_unit=float(UsdGeom.GetStageMetersPerUnit(stage)),
        usd_layer_sha256=sorted(set(layers)),transform="root-relative USD transform + declared scale once")

def extra_mesh(p,scale):
    import trimesh
    m=trimesh.load(str(p),force="mesh",process=False)
    if not isinstance(m,trimesh.Trimesh):raise RuntimeError("Expected one mesh")
    return np.asarray(m.vertices,float)*scale3(scale),np.asarray(m.faces,int),dict(transform="mesh native units times declared scale")

def validate_mesh(v,f):
    if v.ndim!=2 or v.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3 or len(v)<4 or not len(f):
        raise RuntimeError("Invalid triangular geometry")
    if not np.isfinite(v).all() or f.min()<0 or f.max()>=len(v):raise RuntimeError("Invalid mesh values")
    size=np.ptp(v,axis=0)
    if min(size)<=1e-5 or max(size)>1.0:raise RuntimeError(f"Suspicious object dimensions in meters: {size.tolist()}")
    # The same mesh at a different translation/scale is not a new object.
    q=(v-(v.min(0)+v.max(0))*.5)/max(size)
    sig=hashlib.sha256(np.unique(np.round(q,6),axis=0).astype("<f8").tobytes()).hexdigest()
    return size,sig

def write_obj(p,v,f):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(".tmp")
    with tmp.open("w") as out:
        out.write("# Native asset geometry in meters; no size normalization\n")
        np.savetxt(out,v,fmt="v %.9g %.9g %.9g")
        np.savetxt(out,f+1,fmt="f %d %d %d")
    tmp.replace(p)

def template_xml(p):
    # Flatten includes using native MuJoCo XML save; write in same scene dir
    # so relative robot meshes and textures retain their resolution.
    m=mj.MjModel.from_xml_path(str(p))
    with tempfile.NamedTemporaryFile(suffix=".xml",dir=p.parent,delete=False) as t:tmp=Path(t.name)
    try:
        mj.mj_saveLastXML(str(tmp),m)
        root=ET.parse(tmp).getroot()
    finally:tmp.unlink(missing_ok=True)
    return root,m

def idx(m,kind,name):
    i=mj.mj_name2id(m,kind,name)
    if i<0:raise RuntimeError("Missing template entity: "+name)
    return i

def fmt(x):
    return " ".join(format(float(v),".17g") for v in np.atleast_1d(x))

def pin_template_inertials(xml,base,target):
    """Use compiled SR5 body masses and inertial frames verbatim.
    A model-wide settotalmass or inertiafromgeom=true can otherwise change
    robot mass whenever the target mesh/density changes. Do not relax the gate.
    """
    compiler=xml.find("compiler")
    if compiler is None:compiler=ET.SubElement(xml,"compiler")
    compiler.set("inertiafromgeom","auto")
    compiler.set("settotalmass","-1")
    # Compiled body inertials already include any original minimum mass/inertia
    # corrections. Do not apply those globally for a second time.
    compiler.set("boundmass","0")
    compiler.set("boundinertia","0")
    bodies=list(xml.findall(".//worldbody//body"))
    if len(bodies)!=base.nbody-1:
        raise RuntimeError(f"Flattened XML body count mismatch: {len(bodies)} vs {base.nbody-1}")
    for j,body in enumerate(bodies,1):
        name=mj.mj_id2name(base,mj.mjtObj.mjOBJ_BODY,j)
        if (name or "")!=(body.get("name") or ""):
            raise RuntimeError(f"Flattened body order mismatch: id={j} native={name} xml={body.get('name')}")
        for old in list(body.findall("inertial")):body.remove(old)
        if j==target:continue
        # Explicit zero inertial also preserves originally massless welded bodies.
        ET.SubElement(body,"inertial",pos=fmt(base.body_ipos[j]),
                      quat=fmt(base.body_iquat[j]),mass=fmt(base.body_mass[j]),
                      diaginertia=fmt(base.body_inertia[j]))

def inertia_tensor(model,i):
    mat=np.empty(9,dtype=np.float64)
    mj.mju_quat2Mat(mat,model.body_iquat[i])
    rot=mat.reshape(3,3)
    return (rot*model.body_inertia[i])@rot.T

def check_template_physics(model,base,target):
    if (model.nq,model.nv,model.nu,model.nbody)!=(base.nq,base.nv,base.nu,base.nbody):
        raise RuntimeError("SR5 topology changed")
    bad=[]
    for i in range(1,base.nbody):
        if i==target:continue
        name=mj.mj_id2name(base,mj.mjtObj.mjOBJ_BODY,i)
        if name!=mj.mj_id2name(model,mj.mjtObj.mjOBJ_BODY,i):
            raise RuntimeError("Compiled body identity/order changed")
        mass_ok=np.isclose(model.body_mass[i],base.body_mass[i],rtol=2e-4,atol=1e-7)
        com_ok=np.allclose(model.body_ipos[i],base.body_ipos[i],rtol=2e-4,atol=1e-7)
        inertia_ok=np.allclose(inertia_tensor(model,i),inertia_tensor(base,i),rtol=2e-4,atol=1e-9)
        if not (mass_ok and com_ok and inertia_ok):
            bad.append(dict(body=name,id=i,expected_mass=float(base.body_mass[i]),
                            actual_mass=float(model.body_mass[i]),com_ok=bool(com_ok),inertia_ok=bool(inertia_ok)))
    if bad:raise RuntimeError("Robot/table inertial mismatch: "+json.dumps(bad))
    # The same controller and joint parameters must survive conversion.
    for key in ("jnt_type","jnt_qposadr","jnt_dofadr","jnt_range","dof_damping",
                "dof_armature","dof_frictionloss","actuator_gainprm","actuator_biasprm",
                "actuator_ctrlrange","actuator_forcerange"):
        if not np.allclose(getattr(model,key),getattr(base,key),rtol=2e-4,atol=1e-7):
            raise RuntimeError("Robot/control parameter mismatch: "+key)

def make_scene(a,root,base,row,v,f):
    oid=row["object_id"]
    scene=a.scenes/(oid+".xml")
    mesh=a.mesh_dir/(oid+".obj")
    write_obj(mesh,v,f)
    xml=copy.deepcopy(root)
    body=xml.find(".//body[@name='target_object']")
    if body is None:raise RuntimeError("Template missing target_object")
    geom=body.find("geom[@name='target_geom']")
    if geom is None:raise RuntimeError("Template missing target_geom")
    # Native SR5 model and camera settings stay frozen. Only target body changes.
    if len(body.findall("geom"))!=1:raise RuntimeError("Template needs one target geom")
    asset=xml.find("asset")
    if asset is None:asset=ET.SubElement(xml,"asset")
    oldmesh=geom.get("mesh")
    for k in ("mesh","size","pos","quat","axisangle","euler","xyaxes","zaxis","fromto","mass","density","material","hfield"):
        geom.attrib.pop(k,None)
    meshname="ral_gomp_native_"+oid
    compiler=xml.find("compiler")
    if compiler is None:compiler=ET.SubElement(xml,"compiler")
    mesh_base=Path(compiler.get("meshdir",compiler.get("assetdir",".")))
    if not mesh_base.is_absolute():mesh_base=scene.parent/mesh_base
    mesh_rel=os.path.relpath(mesh.resolve(),mesh_base.resolve())
    compiler.set("strippath","false")
    ET.SubElement(asset,"mesh",name=meshname,file=mesh_rel,scale="1 1 1")
    geom.attrib.update(type="mesh",mesh=meshname,rgba="0.55 0.64 0.73 1",density=str(a.density))
    if oldmesh and not any(g.get("mesh")==oldmesh for g in xml.iter("geom")):
        for g in list(asset):
            if g.tag=="mesh" and g.get("name")==oldmesh:asset.remove(g)
    target_id=idx(base,mj.mjtObj.mjOBJ_BODY,"target_object")
    pin_template_inertials(xml,base,target_id)
    # Use home pose and original workspace XY; lift the native object above
    # the table without rescaling or altering its support geometry.
    b=idx(base,mj.mjtObj.mjOBJ_BODY,"target_object")
    if base.body_parentid[b]!=0:raise RuntimeError("Expected top-level free target body")
    free=int(base.jnt_qposadr[base.body_jntadr[b]])
    table=idx(base,mj.mjtObj.mjOBJ_GEOM,"tabletop")
    key=idx(base,mj.mjtObj.mjOBJ_KEY,"home")
    d=mj.MjData(base);mj.mj_resetDataKeyframe(base,d,key);mj.mj_forward(base,d)
    table_z=float(d.geom_xpos[table,2]+base.geom_size[table,2])
    initial=np.asarray(d.qpos[free:free+7],float).copy()
    initial[2]=table_z-float(v[:,2].min())+.02;initial[3:]=[1.,0.,0.,0.]
    body.set("pos"," ".join(f"{x:.12g}" for x in initial[:3]))
    for k in ("quat","axisangle","euler","xyaxes","zaxis"):body.attrib.pop(k,None)
    body.set("quat","1 0 0 0")
    for k in xml.findall(".//keyframe/key"):
        q=np.fromstring(k.get("qpos",""),sep=" ")
        if q.size==0:continue
        if q.size!=base.nq:raise RuntimeError("Unexpected keyframe qpos dimension")
        q[free:free+7]=initial;k.set("qpos"," ".join(f"{x:.12g}" for x in q))
    # A failed conversion must never become an accepted scene.
    tmp=scene.with_name(scene.stem+".partial.xml")
    ET.ElementTree(xml).write(tmp,encoding="utf-8",xml_declaration=True)
    try:
        m=mj.MjModel.from_xml_path(str(tmp))
        check_template_physics(m,base,b)
        item=inspect_scene(tmp)
        expected=np.ptp(v,axis=0)
        if not np.allclose(item["dimensions_m"],expected,rtol=2e-3,atol=2e-4):
            raise RuntimeError(f"Compiled geometry scale mismatch: {item['dimensions_m']} vs {expected.tolist()}")
        if not np.isfinite(item["mass_kg"]) or item["mass_kg"]<=0:raise RuntimeError("Invalid compiled mass")
        tmp.replace(scene)
    finally:tmp.unlink(missing_ok=True)
    item.update(scene=str(scene),object_id=oid)
    return item

def extra_candidates(a):
    rows=[]
    if a.graspnet_models:
        base=a.graspnet_models
        if (base/"models").is_dir():base=base/"models"
        for i in GRASPNET_NON_YCB:
            parent=base/f"{i:03d}"
            p=parent/"nontextured.ply"
            if not p.is_file():p=parent/"textured.obj"
            rows.append(dict(object_id=f"extra_graspnet_{i:03d}",source="GraspNet-1Billion",source_id=i,
                             source_file=p,source_path=f"GraspNet-1Billion/models/{i:03d}/{p.name}",scale=[1.,1.,1.]))
    if a.extra_list:
        # Additional genuine assets supplied with explicit unique source IDs,
        # scale and path. No procedural geometry or scaled replicas.
        for e in read(a.extra_list):
            oid=e["object_id"]
            if not re.fullmatch(r"extra_[A-Za-z0-9_-]+",oid):raise RuntimeError("Bad extra object ID")
            rows.append(dict(object_id=oid,source=e["source"],source_id=e["source_id"],
                             source_path=e["path"],source_file=Path(e["path"]),scale=scale3(e.get("scale",1.)).tolist()))
    if len({r["object_id"] for r in rows})!=len(rows):raise RuntimeError("Duplicate extra object ID")
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gomp-usd",type=Path,default=Path("data/GOMP_USD"))
    p.add_argument("--template",type=Path,default=Path("scenes/m3_seen_011.xml"))
    p.add_argument("--scenes",type=Path,default=Path("scenes"))
    p.add_argument("--mesh-dir",type=Path,default=Path("assets/ral_gomp_native_meshes"))
    p.add_argument("--out",type=Path,default=Path("outputs/ral_gomp_full_v1"))
    p.add_argument("--graspnet-models",type=Path,help="Existing GraspNet models directory or dataset root")
    p.add_argument("--extra-list",type=Path,help="JSON list of additional real models, not required for 139-object target")
    p.add_argument("--official-only-audit",action="store_true",help="Convert/audit all 86 official assets only; never emit a reduced training manifest")
    p.add_argument("--probe",action="store_true",help="Convert only official seen ID 011 for physics check; write probe report, never a training manifest")
    p.add_argument("--retry-failed",action="store_true",help="Reuse previously validated official scenes if source, geometry and physics still match; rebuild only missing/invalid entries")
    p.add_argument("--extra-train",type=int,default=34);p.add_argument("--extra-unseen",type=int,default=19)
    p.add_argument("--density",type=float,default=1000.,help="SR5 conversion density in kg/m^3; midpoint of upstream GOMP range")
    p.add_argument("--seed",type=int,default=421031)
    p.add_argument("--drops",type=int,default=160);p.add_argument("--eval-drops",type=int,default=40)
    p.add_argument("--random-target",type=int,default=128);p.add_argument("--reverse-target",type=int,default=256)
    p.add_argument("--min-refs",type=int,default=8);p.add_argument("--min-eval",type=int,default=12)
    a=p.parse_args()
    if min(a.extra_train,a.extra_unseen,a.drops,a.eval_drops,a.random_target,a.reverse_target,a.min_refs,a.min_eval)<1 or a.density<=0:
        p.error("Both splits must exceed GOMP; positive budgets required")
    from pxr import Usd  # fail early if missing
    official_rows,hashes=official(a.gomp_usd)
    # Record missing legacy IDs, but do NOT rely on their filename provenance.
    legacy={}
    for split in ("seen","unseen"):
        ids={r["official_id"] for r in official_rows if r["official_split"]==split}
        existing={int(x.stem.rsplit("_",1)[1]) for x in a.scenes.glob(f"m3_{split}_*.xml") if x.stem.rsplit("_",1)[1].isdigit()}
        legacy[split]=dict(official=len(ids),legacy_candidates=len(existing),missing_legacy_ids=sorted(ids-existing))
    print("RAL_GOMP_LEGACY",json.dumps(legacy),flush=True)
    # Never overwrite an already-frozen experiment with different inputs.
    a.out.mkdir(parents=True,exist_ok=True);a.scenes.mkdir(parents=True,exist_ok=True)
    manifest_path=a.out/"manifest.json"
    if manifest_path.exists():
        old=read(manifest_path)
        if old.get("official_list_sha256")!=hashes:raise RuntimeError("Frozen GOMP lists changed")
        if old.get("asset_protocol")!="official_gomp_full_plus_real_v1":raise RuntimeError("Existing manifest protocol mismatch")
        if any(old.get(k)!=getattr(a,k) for k in ("extra_train","extra_unseen","density","seed","drops","eval_drops","random_target","reverse_target","min_refs","min_eval")):
            raise RuntimeError("Existing frozen manifest differs; do not overwrite")
        bad=[]
        for item in old["objects"]:
            try:
                if inspect_scene(Path(item["scene"]))["geometry_sha256"]!=item["geometry_sha256"]:raise RuntimeError("geometry mismatch")
            except Exception as e:bad.append(dict(object_id=item["object_id"],error=str(e)))
        if not bad:
            print("RAL_GOMP_FULL_ALREADY_READY",len(old["objects"]),flush=True);return 0
        raise RuntimeError("Frozen manifest assets missing or changed: "+str(bad[:5]))
    root,base=template_xml(a.template)
    results=[];errors=[];dup=[];shape_seen={};source_seen=set()
    prior={}
    report_path=a.out/"asset_build_report.json"
    if a.retry_failed and report_path.is_file():
        prior={x["object_id"]:x for x in read(report_path).get("objects",[]) if x.get("source")=="GOMP"}
    def build(row):
        oid=row["object_id"];path=row["source_file"]
        try:
            if not path.is_file():raise FileNotFoundError(path)
            v,f,meta=usd_mesh(path,row["scale"]) if path.suffix.lower() in (".usd",".usda",".usdc") else extra_mesh(path,row["scale"])
            size,fingerprint=validate_mesh(v,f)
            source_hash=sha(path)
            previous=shape_seen.get(fingerprint)
            if row["source"]!="GOMP" and (previous or source_hash in source_seen):
                dup.append(dict(object_id=oid,duplicate_of=previous,source_path=row["source_path"]))
                return None
            item=None
            old=prior.get(oid)
            if old is not None:
                try:
                    scene=a.scenes/(oid+".xml")
                    if (old.get("source_sha256")!=source_hash or
                        old.get("normalized_vertex_sha256")!=fingerprint or
                        old.get("usd_layer_sha256")!=meta.get("usd_layer_sha256") or
                        old.get("scale")!=row["scale"] or old.get("density_kg_m3")!=a.density or
                        old.get("scene")!=str(scene)):
                        raise RuntimeError("Prior source or conversion configuration differs")
                    m=mj.MjModel.from_xml_path(str(scene))
                    b=idx(base,mj.mjtObj.mjOBJ_BODY,"target_object")
                    check_template_physics(m,base,b)
                    check=inspect_scene(scene)
                    if check["geometry_sha256"]!=old["geometry_sha256"] or not np.allclose(check["dimensions_m"],size,rtol=2e-3,atol=2e-4):
                        raise RuntimeError("Prior scene geometry differs")
                    item=dict(old,**check)
                    print("RAL_GOMP_ASSET_REUSED",oid,flush=True)
                except Exception as e:
                    print("RAL_GOMP_ASSET_REBUILD",oid,repr(e),flush=True)
            if item is None:item=make_scene(a,root,base,row,v,f)
            item.update({k:v for k,v in row.items() if k!="source_file"})
            item.update(meta,source_sha256=source_hash,normalized_vertex_sha256=fingerprint,
                        source_dimensions_m=size.tolist(),density_kg_m3=a.density)
            if previous:dup.append(dict(object_id=oid,duplicate_of=previous,official_retained=True))
            shape_seen.setdefault(fingerprint,oid);source_seen.add(source_hash)
            print("RAL_GOMP_ASSET_READY",oid,flush=True);return item
        except Exception as e:
            errors.append(dict(object_id=oid,source=row["source"],source_path=row["source_path"],error=repr(e)))
            print("RAL_GOMP_ASSET_FAILED",oid,repr(e),flush=True);return None
    if a.probe:
        probe=next((x for x in official_rows if x["official_split"]=="seen" and x["official_id"]==11),official_rows[0])
        item=build(probe)
        report=dict(status="PROBE_READY" if item is not None else "PROBE_FAILED",object=item,errors=errors)
        write(a.out/"asset_probe.json",report)
        print("RAL_GOMP_PROBE",report["status"],flush=True)
        return 0 if item is not None else 2
    for row in official_rows:
        item=build(row)
        if item is not None:results.append(item)
    # Fixed extra splits independent of grasp labels. Sort hashed source IDs
    # before assigning split; exact source/shape duplicates never count.
    candidates=[] if a.official_only_audit else extra_candidates(a)
    candidates.sort(key=lambda x:hashlib.sha256(f"{a.seed}:{x['object_id']}".encode()).hexdigest())
    extras=[]
    for row in candidates:
        item=build(row)
        if item is not None:extras.append(item)
    extra_need=a.extra_train+a.extra_unseen
    selected=extras[:extra_need]
    for j,item in enumerate(selected):item["split"]="train" if j<a.extra_train else "unseen"
    rows=results+selected
    report=dict(protocol="official_gomp_asset_build_v1",legacy=legacy,official_expected=OFFICIAL_COUNTS,
                official_ready=sum(x["source"]=="GOMP" for x in rows),extra_candidates=len(candidates),
                extra_ready=len(extras),extra_required=extra_need,errors=errors,duplicates=dup,
                objects=rows,unused_extra_ids=[x["object_id"] for x in extras[extra_need:]],
                status="READY" if len(results)==sum(OFFICIAL_COUNTS.values()) and len(extras)>=extra_need else "INCOMPLETE")
    if a.official_only_audit:
        report["status"]="OFFICIAL_READY_NO_TRAINING_MANIFEST" if len(results)==sum(OFFICIAL_COUNTS.values()) else "OFFICIAL_INCOMPLETE"
        write(a.out/"asset_build_report.json",report)
        print("RAL_GOMP_OFFICIAL_AUDIT",report["status"],len(results),flush=True)
        return 0 if len(results)==sum(OFFICIAL_COUNTS.values()) else 2
    write(a.out/"asset_build_report.json",report)
    if report["status"]!="READY":
        raise RuntimeError(f"Full corpus incomplete: GOMP {len(results)}/86, extras {len(extras)}/{extra_need}; see asset_build_report.json. No reduced training manifest emitted.")
    # Interleave within each split for balanced two-machine collection; keep
    # original split and official IDs, do not downselect GOMP entries.
    rows=sorted(rows,key=lambda x:(x["split"],x["source"]!="GOMP",x["object_id"]))
    for j,item in enumerate(rows):item.update(index=j,collection_seed=a.seed+104729*j,owner="4090" if j%2==0 else "3090")
    manifest=dict(protocol=PROTOCOL,asset_protocol="official_gomp_full_plus_real_v1",
                  official_list_sha256=hashes,official_counts=OFFICIAL_COUNTS,
                  train_objects=sum(x["split"]=="train" for x in rows),
                  unseen_objects=sum(x["split"]=="unseen" for x in rows),
                  extra_train=a.extra_train,extra_unseen=a.extra_unseen,density=a.density,
                  drops=a.drops,eval_drops=a.eval_drops,random_target=a.random_target,reverse_target=a.reverse_target,
                  min_refs=a.min_refs,min_eval=a.min_eval,seed=a.seed,objects=rows,
                  unseen_protocol="No policy training on unseen objects; separate verified support/calibration positives. Not zero-shot.",
                  limitations="Native USD mesh and declared scale retained; MuJoCo convex collision and uniform density approximate Isaac physics. Exact geometry/source hash is not semantic duplicate proof.")
    write(manifest_path,manifest)
    print("RAL_GOMP_FULL_READY",json.dumps(dict(train=manifest["train_objects"],unseen=manifest["unseen_objects"],official=86,extras=extra_need)),flush=True)
    return 0
if __name__=="__main__":raise SystemExit(main())
