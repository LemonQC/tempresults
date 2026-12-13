#!/usr/bin/env python3
"""Actual GOMP USD mesh gallery. No Isaac simulation, policy, cameras or GraspNet.

Read composed visual geometry; use official manifest scales. Orthographic
geometry-only shaded previews (no texture). Review labels are human hypotheses,
never verified grasp labels. The unseen split remains held out.
"""
import argparse, csv, hashlib, html, json, math, re, sys
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BG=(246,248,251)
VIEWS=(("Isometric",(1.,-1.4,.95)),("Front",(0.,-1.,0.)),("Right",(1.,0.,0.)),("Top",(0.,0.,1.)))
GROUPS=("YCB","GraspFactory","DexGraspNet")
CATEGORIES={"pending":"Pending review","flat":"A - Whole-body width / support","local":"B - Local grasp region blocked","channel":"C - Access / finger clearance","stability":"D - Grasp stability","easy":"E - Likely directly graspable","incompatible":"F - Possibly incompatible","uncertain":"U - Uncertain"}
def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf","/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"):
        if Path(p).is_file():return ImageFont.truetype(p,size)
    return ImageFont.load_default()
def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".tmp");tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+"\n");tmp.replace(p)
def source_name(row):
    path=Path(row["usd_relpath"]);src={"ycb":"YCB","GraspFactory":"GraspFactory","DGN":"DexGraspNet"}.get(path.parts[0],path.parts[0])
    name=path.stem
    if src=="YCB":name=name.split("_",1)[-1].replace("_"," ")
    elif src=="GraspFactory":name="Part "+name.split("_")[0]
    elif src=="DexGraspNet":name=name.split("-")[1].replace("_"," ") if "-" in name else name
    return src,name
def asset_path(row,root,overrides):
    # Local manifest supplies verified current file locations; source list
    # still contains all official 66+20 entries.
    paths=[root/row["usd_relpath"]] if root else []
    if row["object_id"] in overrides:
        p=overrides[row["object_id"]].get("usd_path")
        if p:paths.append(Path(p))
    if row.get("usd_path"):paths.append(Path(row["usd_path"]))
    return next((p.resolve() for p in paths if p.is_file()),None)
def load_mesh(path,scale):
    from pxr import Usd,UsdGeom,UsdPhysics
    src=Usd.Stage.Open(str(path))
    if not src:raise ValueError("USD cannot be opened")
    root=src.GetDefaultPrim()
    if not root or not root.IsValid():
        roots=list(src.GetPseudoRoot().GetChildren())
        if len(roots)!=1:raise ValueError("No unambiguous USD default prim")
        root=roots[0]
    # Reference source through a scaled parent so authored nested transforms
    # remain intact. USD references do not automatically convert stage units.
    stage=Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z);UsdGeom.SetStageMetersPerUnit(stage,1.)
    parent=UsdGeom.Xform.Define(stage,"/Scale")
    from pxr import Gf
    parent.AddScaleOp().Set(Gf.Vec3f(*map(float,scale)))
    prim=stage.DefinePrim("/Scale/Asset")
    if not prim.GetReferences().AddReference(str(path),root.GetPath()):raise ValueError("USD reference failed")
    stage.Load()
    cache=UsdGeom.XformCache(Usd.TimeCode.Default());tri=[];names=[];excluded=[];nonmesh=[];nontri=0
    for p in Usd.PrimRange(prim,Usd.TraverseInstanceProxies()):
        if not p.IsA(UsdGeom.Gprim):continue
        im=UsdGeom.Imageable(p)
        if im.ComputeVisibility()==UsdGeom.Tokens.invisible or im.ComputePurpose() not in (UsdGeom.Tokens.default_,UsdGeom.Tokens.render):
            excluded.append(str(p.GetPath()));continue
        if not p.IsA(UsdGeom.Mesh):
            nonmesh.append(str(p.GetPath()));continue
        m=UsdGeom.Mesh(p);points=m.GetPointsAttr().Get();idx=m.GetFaceVertexIndicesAttr().Get();counts=m.GetFaceVertexCountsAttr().Get()
        if points is None or idx is None or counts is None:continue
        v=np.asarray(points,dtype=np.float64);mat=np.asarray(cache.GetLocalToWorldTransform(p),dtype=float)
        v=v@mat[:3,:3]+mat[3,:3]
        idx=np.asarray(idx,dtype=np.int64);counts=np.asarray(counts,dtype=np.int64)
        if counts.sum()!=len(idx) or idx.min(initial=0)<0 or idx.max(initial=0)>=len(v):raise ValueError("Malformed face index")
        if np.all(counts==3):faces=idx.reshape(-1,3)
        else:
            nontri+=int((counts!=3).sum());faces=[];offset=0
            for n in counts:
                f=idx[offset:offset+n];offset+=n
                if n>=3:faces.extend((f[0],f[j],f[j+1]) for j in range(1,n-1))
            faces=np.asarray(faces,dtype=int).reshape(-1,3)
        if not len(faces):continue
        tri.append(v[faces]);names.append(str(p.GetPath()))
    if not tri:raise ValueError("No composed visible mesh triangles")
    if nonmesh:raise ValueError("Visible non-mesh primitive(s) not supported: "+", ".join(nonmesh[:4]))
    tri=np.concatenate(tri)
    cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);area=np.linalg.norm(cross,axis=1)
    valid=np.isfinite(tri).all((1,2))&(area>1e-16);tri=tri[valid];area=area[valid]
    if not len(tri):raise ValueError("Degenerate mesh")
    meta=dict(mesh_paths=names,excluded_invisible_or_proxy=excluded,triangle_count=len(tri),fan_triangulated_faces=nontri,source_stage_meters_per_unit=float(UsdGeom.GetStageMetersPerUnit(src)),source_up_axis=str(UsdGeom.GetStageUpAxis(src)),geometry_frame="source composed transforms, official external scale; reference stage meters=1")
    return tri,area,meta
def describe(tri,area,jaw):
    v=tri.reshape(-1,3);lo=v.min(0);hi=v.max(0);dims=(hi-lo)*1000
    # Area-weighted surface covariance, not a physical COM or minimum OBB.
    center=(tri.mean(1)*area[:,None]).sum(0)/area.sum()
    a=(tri-center).reshape(-1,3);w=np.repeat(area/3,3);cov=(a.T*w)@a/w.sum()
    eig,R=np.linalg.eigh(cov);local=a@R;pca=(local.max(0)-local.min(0))*1000
    s=np.sort(pca)
    if s[0]<jaw<=s[1]:hint="Single narrow PCA dimension: inspect flat / local features"
    elif s[1]<jaw:hint="At least two narrow PCA dimensions: inspect direct grasps"
    elif s[0]>=jaw:hint="All PCA dimensions >= opening: inspect local features"
    else:hint="Inspect geometry"
    return dict(xyz_mm=[round(float(x),2) for x in dims],pca_sorted_mm=[round(float(x),2) for x in s],flatness_ratio=round(float(s[0]/max(s[2],1e-9)),4),surface_area_cm2=round(float(area.sum()/2*1e4),3),dimension_hint=hint,bbox_center_m=((lo+hi)/2).tolist(),render_radius_m=float(np.linalg.norm(v-(lo+hi)/2,axis=1).max()))
def render(tri,direction,center,radius,size=300):
    z=np.asarray(direction,dtype=float);z/=np.linalg.norm(z)
    up=np.array([0.,0.,1.]) if abs(z[2])<.99 else np.array([0.,1.,0.])
    x=np.cross(up,z);x/=np.linalg.norm(x);y=np.cross(z,x)
    R=np.stack((x,y,z),axis=1);q=(tri-center)@R
    scale=(size*.42)/max(radius,1e-9);xy=q[:,:,:2]*scale;xy[:,:,0]+=size/2;xy[:,:,1]=size/2-xy[:,:,1]
    norm=np.cross(q[:,1]-q[:,0],q[:,2]-q[:,0]);norm/=np.maximum(np.linalg.norm(norm,axis=1,keepdims=True),1e-16)
    # Double-sided neutral shading, no fabricated texture. Draw distant
    # triangles first (painter approximation, not a metric depth render).
    norm*=np.where(norm[:,2:3]>=0,1.,-1.)
    light=np.array([-.35,.55,.76]);light/=np.linalg.norm(light)
    lit=.42+.58*np.clip(norm@light,0,1);base=np.array([131.,166.,197.])
    colors=np.clip(base[None,:]*lit[:,None]+18,0,255).astype(np.uint8)
    order=np.argsort(q[:,:,2].mean(1),kind="stable")
    image=Image.new("RGB",(size,size),BG);draw=ImageDraw.Draw(image)
    pix=np.rint(xy).astype(np.int32)
    for i in order:
        draw.polygon([tuple(p) for p in pix[i]],fill=tuple(int(c) for c in colors[i]))
    return image
def panel(img,label):
    n=img.width;out=Image.new("RGB",(n,n+25),(255,255,255));out.paste(img,(0,25))
    ImageDraw.Draw(out).text((8,5),label,fill=(40,55,70),font=font(14))
    return out
def preview(tri,meta,out,oid,jaw):
    center=np.asarray(meta["bbox_center_m"]);radius=meta["render_radius_m"];size=280
    # Common metric scale across all four views of this object.
    panels=[panel(render(tri,v,center,radius,size),label) for label,v in VIEWS]
    combined=Image.new("RGB",(size*2,(size+25)*2),"white")
    for j,img in enumerate(panels):combined.paste(img,((j%2)*size,(j//2)*(size+25)))
    combined.save(out/"views"/(oid+".jpg"),quality=91)
    panels[0].save(out/"thumbs"/(oid+".jpg"),quality=90)
    return "views/"+oid+".jpg","thumbs/"+oid+".jpg"
def contact_sheets(records,out):
    sheets=[]
    for split in ("train","unseen"):
        for src in GROUPS:
            rr=[r for r in records if r["split"]==split and r["family"]==src]
            for page in range(0,len(rr),12):
                batch=rr[page:page+12];cw,ch=310,320
                img=Image.new("RGB",(cw*4+24,74+ch*math.ceil(len(batch)/4)+12),"white");d=ImageDraw.Draw(img)
                title=f"GOMP | {split.upper()} | {src} | {page+1}-{page+len(batch)} / {len(rr)}"
                d.text((20,15),title,font=font(23),fill=(23,39,57))
                d.text((20,46),"Actual scaled USD geometry; per-object normalized view; dimensions in mm",font=font(15),fill=(70,80,92))
                for j,r in enumerate(batch):
                    x=12+j%4*cw;y=74+j//4*ch
                    d.rounded_rectangle((x+4,y+3,x+cw-4,y+ch-5),radius=8,fill=BG,outline=(220,227,234))
                    d.text((x+12,y+10),r["object_id"],font=font(18),fill=(23,39,57))
                    d.text((x+12,y+35),r["name"][:31],font=font(14),fill=(62,80,98))
                    if r.get("thumb"):
                        with Image.open(out/r["thumb"]) as im:
                            im=im.crop((0,25,im.width,im.height));im.thumbnail((244,224));img.paste(im,(x+(cw-im.width)//2,y+58))
                        dims=" x ".join(f"{v:.1f}" for v in r["xyz_mm"])
                        d.text((x+12,y+288),"XYZ "+dims+" mm",font=font(14),fill=(40,55,70))
                    else:
                        d.text((x+15,y+130),r["status"],font=font(18),fill=(145,42,42))
                        d.text((x+15,y+165),str(r.get("error",""))[:32],font=font(12),fill=(145,42,42))
                name=f"sheet_{split}_{src}_{page//12+1:02d}.jpg";img.save(out/name,quality=92);sheets.append(name)
    return sheets
def gallery(records,sheets,out,jaw):
    # Embedded data: works from file:// and a LAN static server without fetch.
    data=json.dumps(records,ensure_ascii=False).replace("</","<\\/")
    cats=json.dumps(CATEGORIES);ss=json.dumps(sheets)
    page=r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>GOMP object geometry review</title>
<style>body{font:15px system-ui,sans-serif;background:#f2f5f8;color:#233449;margin:0}main{max-width:1500px;margin:auto;padding:24px}h1{margin:0 0 8px}p{line-height:1.5}header{position:sticky;top:0;background:#f2f5f8;padding:10px 0;z-index:2}input,select,button,textarea{font:inherit;border:1px solid #becbd7;padding:8px;border-radius:6px;background:white;color:#233449}button,a{cursor:pointer}button{background:#274e70;color:white}a{color:#245987}#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:14px}article{border:1px solid #d2dce6;border-radius:10px;background:white;padding:12px;overflow:hidden}article img{width:100%;aspect-ratio:1;object-fit:contain;background:#f6f8fb;cursor:zoom-in}small{color:#5b6d80}textarea{width:100%;box-sizing:border-box;margin-top:8px;resize:vertical}article select{width:100%}dialog{width:min(850px,95vw);border:0;border-radius:10px}dialog img{width:100%}dialog::backdrop{background:#0008}.missing{min-height:120px;color:#a23f3f}.holdout{background:#e8edf4;padding:3px 6px;border-radius:4px}</style>
<main><h1>GOMP / Object Geometry Review</h1><p>Actual composed USD geometry, official scales, neutral shading. Review is for candidate selection only, not a proof of graspability. Each image is independently normalized; XYZ dimensions are in mm. Jaw nominal opening: __JAW__ mm. Unseen assets are for held-out reporting only.</p>
<header><div id="stats"></div><div style="display:flex;flex-wrap:wrap;gap:8px;margin-top:10px"><select id="split"><option value="">All 86</option><option value="train" selected>Train / seen</option><option value="unseen">Held-out / unseen</option></select><select id="family"><option value="">All sources</option><option>YCB</option><option>GraspFactory</option><option>DexGraspNet</option></select><select id="class"><option value="">All review labels</option></select><input id="search" placeholder="ID / name / dimension hint"><button id="export">Export review JSON</button><button id="csv">Export CSV</button><label style="padding:8px;background:white;border-radius:6px">Import review <input id="import" type="file" accept=".json" style="max-width:160px"></label></div></header>
<p id="sheets"></p><div id="grid"></div></main><dialog id="dlg"><button onclick="this.parentNode.close()">Close</button><h3 id="dlgtitle"></h3><img id="big"></dialog>
<script>
const data=__DATA__,cats=__CATS__,sheets=__SHEETS__,key="ral-object-geometry-review-v1";let review={};try{review=JSON.parse(localStorage.getItem(key)||"{}")}catch(e){}
const $=x=>document.getElementById(x);const el=(t,s)=>{let n=document.createElement(t);if(s!==undefined)n.textContent=s;return n};
function save(){try{localStorage.setItem(key,JSON.stringify(review))}catch(e){}}
function get(r){return review[r.object_id]||{category:"pending",note:""}}
function stats(){let train=data.filter(r=>r.split==="train"),ok=data.filter(r=>r.status==="OK"),n=train.filter(r=>get(r).category!=="pending").length; $("stats").textContent="Rendered "+ok.length+"/"+data.length+" · Train reviewed "+n+"/"+train.length+" · Missing / failed "+(data.length-ok.length)}
function selectOptions(node,all){if(all)node.append(new Option("All review labels",""));for(let [k,v] of Object.entries(cats))node.append(new Option(v,k))}
$("class").replaceChildren();selectOptions($("class"),true);
for(let s of sheets){let a=el("a",s.replace(/^sheet_|\.jpg$/g,""));a.href=s;a.target="_blank";$("sheets").append(a,document.createTextNode("  ·  "))}
function render(){let g=$("grid");g.replaceChildren();let query=$("search").value.toLowerCase();for(let r of data){let v=get(r);if($("split").value&&r.split!==$("split").value||$("family").value&&r.family!==$("family").value||$("class").value&&v.category!==$("class").value||query&&!(r.object_id+" "+r.name+" "+(r.dimension_hint||"")).toLowerCase().includes(query))continue;
let a=el("article");a.append(el("strong",r.object_id),el("p",r.family+" · "+r.name+(r.split==="unseen"?" · HELD OUT":"")));
if(r.thumb){let im=el("img");im.src=r.thumb;im.alt=r.object_id+" actual mesh";im.loading="lazy";im.onclick=()=>{$("big").src=r.views;$("dlgtitle").textContent=r.object_id+" — "+r.name;$("dlg").showModal()};a.append(im,el("p","XYZ: "+r.xyz_mm.map(x=>x.toFixed(1)).join(" × ")+" mm"),el("small","PCA dimensions: "+r.pca_sorted_mm.map(x=>x.toFixed(1)).join(" × ")+" mm"),el("p",r.dimension_hint))}
else{let missing=el("p",r.status+": "+(r.error||""));missing.className="missing";a.append(missing)}
let sel=el("select");selectOptions(sel,false);sel.value=v.category;sel.disabled=r.split==="unseen"||r.status!=="OK";sel.onchange=()=>{review[r.object_id]={category:sel.value,note:note.value};save();stats()};let note=el("textarea");note.rows=2;note.placeholder="Reason / suspect blocked local region";note.value=v.note||"";note.disabled=sel.disabled;note.oninput=()=>{review[r.object_id]={category:sel.value,note:note.value};save()};a.append(sel,note);g.append(a)}stats()}
for(let k of ["split","family","class","search"])$(k).oninput=render;
function exportData(){return {protocol:"ral_geometry_review_v1",note:"Manual screening hypotheses, not physical labels; unseen excluded.",records:data.filter(r=>r.split==="train").map(r=>({object_id:r.object_id,source_sha256:r.actual_sha256||null,render_status:r.status,family:r.family,name:r.name,xyz_mm:r.xyz_mm||null,pca_sorted_mm:r.pca_sorted_mm||null,...get(r)}))}}
function download(name,text,type){let u=URL.createObjectURL(new Blob([text],{type}));let a=el("a");a.href=u;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(u),1000)}
$("export").onclick=()=>download("object_review.json",JSON.stringify(exportData(),null,2),"application/json");
$("csv").onclick=()=>{let keys=["object_id","family","name","render_status","xyz_mm","pca_sorted_mm","category","note"];let q=x=>'"'+String(x??"").replace(/"/g,'""')+'"';download("object_review.csv",keys.join(",")+"\n"+exportData().records.map(r=>keys.map(k=>q(r[k])).join(",")).join("\n"),"text/csv")};
$("import").onchange=async e=>{try{let d=JSON.parse(await e.target.files[0].text());for(let r of d.records||[]){let original=data.find(x=>x.object_id===r.object_id&&x.split==="train"&&x.status==="OK");if(original&&original.actual_sha256===r.source_sha256&&cats[r.category])review[r.object_id]={category:r.category,note:String(r.note||"")}}save();render()}catch(err){alert(String(err))}};
render();</script></html>'''
    page=page.replace("__DATA__",data).replace("__CATS__",cats).replace("__SHEETS__",ss).replace("__JAW__",str(jaw))
    (out/"index.html").write_text(page,encoding="utf-8")
def self_test(out):
    # Synthetic cube tests the renderer, not the GOMP assets.
    from itertools import product
    v=np.array(list(product((-0.025,0.025),repeat=3)));faces=np.array([[0,1,3],[0,3,2],[4,6,7],[4,7,5],[0,4,5],[0,5,1],[2,3,7],[2,7,6],[0,2,6],[0,6,4],[1,5,7],[1,7,3]])
    t=v[faces];a=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1);m=describe(t,a,80.)
    assert np.allclose(m["xyz_mm"],[50,50,50])
    im=render(t,(1.,-1.4,.95),np.zeros(3),m["render_radius_m"],128)
    assert (np.asarray(im)!=np.array(BG)).any()
    out.mkdir(parents=True,exist_ok=True);im.save(out/"synthetic_renderer_test.jpg")
    print("RAL_GALLERY_SELF_TEST_PASS",flush=True)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest",type=Path,default=Path("assets/gomp_manifest.json"))
    p.add_argument("--local-manifest",type=Path,default=Path("assets/gomp_manifest_local_train.json"))
    p.add_argument("--asset-root",type=Path,default=Path("../RAL_MuJoCo/data/GOMP_USD"))
    p.add_argument("--out",type=Path,default=Path("datasets/gomp_object_gallery_v1"))
    p.add_argument("--jaw-mm",type=float,default=80.)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--only",nargs="+",help="Optional smoke-test subset of official IDs")
    p.add_argument("--isaac-bootstrap",action="store_true",help="Use existing IsaacLab AppLauncher if pxr unavailable before launching")
    a=p.parse_args();out=a.out.resolve()
    if a.self_test:self_test(out);return 0
    app=None
    if a.isaac_bootstrap:
        from isaaclab.app import AppLauncher
        app=AppLauncher(headless=True).app
    try:
        from pxr import Usd
        rows=read(a.manifest)["objects"]
        rows=[r for r in rows if r.get("official_split") in ("seen","unseen")]
        assert len(rows)==86 and len({r["object_id"] for r in rows})==86,"Expected official 86-object manifest"
        overrides={r["object_id"]:r for r in read(a.local_manifest)["objects"]} if a.local_manifest.is_file() else {}
        if a.only:
            if set(a.only)-{r["object_id"] for r in rows}:raise ValueError("Unknown object ID")
            rows=[r for r in rows if r["object_id"] in a.only]
        for folder in ("views","thumbs"):(out/folder).mkdir(parents=True,exist_ok=True)
        records=[]
        for i,row in enumerate(rows):
            oid=row["object_id"];src,name=source_name(row)
            record=dict(object_id=oid,family=src,name=name,split=row["split"],usd_relpath=row["usd_relpath"],scale=row["scale"],status="PENDING",review_category="pending")
            for path in (out/"views"/(oid+".jpg"),out/"thumbs"/(oid+".jpg")):path.unlink(missing_ok=True)
            path=asset_path(row,a.asset_root,overrides)
            try:
                if path is None:record.update(status="MISSING",error="Local USD not found")
                else:
                    actual=digest(path);expected=row.get("source_sha256") or overrides.get(oid,{}).get("source_sha256")
                    record.update(actual_sha256=actual,expected_sha256=expected,hash_status="MATCH" if expected==actual else "UNPINNED" if not expected else "MISMATCH")
                    if expected and actual!=expected:raise ValueError("Source SHA256 differs from frozen manifest")
                    tri,area,meta=load_mesh(path,row["scale"]);record.update(meta);record.update(describe(tri,area,a.jaw_mm))
                    view,thumb=preview(tri,record,out,oid,a.jaw_mm);record.update(status="OK",views=view,thumb=thumb)
            except Exception as exc:record.update(status="FAILED",error=f"{type(exc).__name__}: {exc}")
            records.append(record);print("RAL_GALLERY",i+1,len(rows),oid,record["status"],record.get("xyz_mm",record.get("error","")),flush=True)
            write(out/"objects.json",dict(protocol="ral_gomp_object_gallery_v1",records=records,complete=False))
        sheets=contact_sheets(records,out);gallery(records,sheets,out,a.jaw_mm)
        write(out/"objects.json",dict(protocol="ral_gomp_object_gallery_v1",records=records,complete=True,sheets=sheets,counts=dict(Counter(r["status"] for r in records)),jaw_mm=a.jaw_mm,physical_grasp_labels=False))
        cols=["object_id","family","name","split","status","xyz_mm","pca_sorted_mm","flatness_ratio","dimension_hint","actual_sha256","error","review_category"]
        with (out/"objects.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=cols,extrasaction="ignore");w.writeheader();w.writerows(records)
        print("RAL_GALLERY_COMPLETE",json.dumps(dict(Counter(r["status"] for r in records))),str(out/"index.html"),flush=True)
        return 0 if any(r["status"]=="OK" for r in records) else 2
    finally:
        if app is not None:app.close()
if __name__=="__main__":raise SystemExit(main())
