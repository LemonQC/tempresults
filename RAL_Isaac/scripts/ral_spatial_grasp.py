"""Independent mesh-sampled antipodal proposals for simulation labels only.
TCP convention: x closes, +z approaches, fingertip z=+16.5 mm.
Sampled surface/envelope tests are NOT an exhaustive mesh collision certificate.
No GraspNet, SE(3)-DiF, field, or policy input from object truth.
"""
import numpy as np

def surface(stage,path,seed=73,count=12000):
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    prim=stage.GetPrimAtPath(path)
    nodes=list(Usd.PrimRange(prim,Usd.TraverseInstanceProxies()))
    roots=[p for p in nodes if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    if len(roots)!=1:raise ValueError("Expected single rigid root")
    cache=UsdGeom.XformCache(Usd.TimeCode.Default())
    M=cache.GetLocalToWorldTransform(roots[0])
    origin=np.asarray(M.Transform(Gf.Vec3d(0,0,0)),float)
    axes=np.stack([np.asarray(M.TransformDir(Gf.Vec3d(*v)),float) for v in ((1,0,0),(0,1,0),(0,0,1))],axis=1)
    u,_,vh=np.linalg.svd(axes);R=u@vh
    if np.linalg.det(R)<0:raise ValueError("Reflected rigid root; frame ambiguous")
    tri=[];paths=[]
    for p in nodes:
        if not p.IsA(UsdGeom.Mesh):continue
        g=UsdGeom.Mesh(p);im=UsdGeom.Imageable(p)
        if im.ComputeVisibility()==UsdGeom.Tokens.invisible or im.ComputePurpose() not in (UsdGeom.Tokens.default_,UsdGeom.Tokens.render):continue
        xyz=g.GetPointsAttr().Get();idx=g.GetFaceVertexIndicesAttr().Get();sizes=g.GetFaceVertexCountsAttr().Get()
        if xyz is None or idx is None or sizes is None:continue
        m=cache.GetLocalToWorldTransform(p)
        # USD matrices use row-vector convention. Preserve composed scale.
        mat=np.asarray(m,dtype=float)
        w=np.asarray(xyz,dtype=float)@mat[:3,:3]+mat[3,:3]
        v=(w-origin)@R
        idx=np.asarray(idx,dtype=int);off=0;faces=[]
        for size in sizes:
            f=idx[off:off+size];off+=size
            if size>=3:faces.extend((f[0],f[j],f[j+1]) for j in range(1,size-1))
        if not faces:continue
        face=np.asarray(faces,dtype=int)
        if g.GetOrientationAttr().Get()==UsdGeom.Tokens.leftHanded:face=face[:,[0,2,1]]
        if np.linalg.det(mat[:3,:3])<0:face=face[:,[0,2,1]]
        tri.append(v[face]);paths.append(str(p.GetPath()))
    if not tri:raise ValueError("No visible triangular mesh; no geometry label")
    tri=np.concatenate(tri);cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    area=np.linalg.norm(cross,axis=1);ok=np.isfinite(tri).all((1,2))&(area>1e-12)
    tri,cross,area=tri[ok],cross[ok],area[ok]
    if not len(area):raise ValueError("Degenerate surface")
    rng=np.random.default_rng(seed);ix=rng.choice(len(area),count,p=area/area.sum())
    a=rng.random(count);b=rng.random(count);s=a+b>1;a[s]=1-a[s];b[s]=1-b[s]
    points=tri[ix,0]+a[:,None]*(tri[ix,1]-tri[ix,0])+b[:,None]*(tri[ix,2]-tri[ix,0])
    normals=cross[ix]/area[ix,None]
    return points.astype(np.float32),normals.astype(np.float32),dict(mesh_paths=paths,triangles=len(tri),bounds=[tri.min((0,1)).tolist(),tri.max((0,1)).tolist()],rigid_root=str(roots[0].GetPath()),frame="metric rigid-root local; composed USD scale included")

def antipodal(points,normals,seed=73,limit=3000,pair_budget=240000):
    rng=np.random.default_rng(seed);p=np.asarray(points);n=np.asarray(normals)
    i=rng.integers(len(p),size=pair_budget);j=rng.integers(len(p),size=pair_budget)
    v=p[j]-p[i];w=np.linalg.norm(v,axis=1);x=v/np.maximum(w[:,None],1e-8)
    c1=-(n[i]*x).sum(1);c2=(n[j]*x).sum(1)
    good=(w>=.008)&(w<=.074)&(c1>=.88)&(c2>=.88)
    i,j,x,w,c1,c2=[v[good] for v in (i,j,x,w,c1,c2)]
    # Spread pairs across contact centers and closing directions.
    mid=(p[i]+p[j])*.5
    order=np.argsort(-(c1+c2));keep=[];seen=set()
    for k in order:
        sign=1 if x[k,np.argmax(np.abs(x[k]))]>=0 else -1
        key=tuple(np.rint(np.r_[mid[k]/.006,sign*x[k]/.20]).astype(int))
        if key in seen:continue
        seen.add(key);keep.append(k)
        if len(keep)>=max(1,(limit+7)//8):break
    if not keep:return dict(tcp=np.empty((0,3),np.float32),rotation=np.empty((0,3,3),np.float32),width=np.empty(0,np.float32),score=np.empty(0,np.float32),contacts=np.empty((0,2,3),np.float32))
    k=np.asarray(keep);x=x[k];mid=mid[k];w=w[k]
    h=np.eye(3)[np.argmin(np.abs(x),axis=1)]
    u=np.cross(x,h);u/=np.linalg.norm(u,axis=1,keepdims=True);v=np.cross(x,u)
    theta=np.arange(8)*np.pi/4
    z=(u[:,None]*np.cos(theta)[None,:,None]+v[:,None]*np.sin(theta)[None,:,None]).reshape(-1,3)
    xx=np.repeat(x,8,axis=0);y=np.cross(z,xx)
    R=np.stack((xx,y,z),axis=2)
    tcp=np.repeat(mid,8,axis=0)-.006*z
    return {k:np.asarray(v[:limit],np.float32) for k,v in dict(tcp=tcp,rotation=R,width=np.repeat(w,8),score=np.repeat((c1[k]+c2[k])/2,8),contacts=np.repeat(np.stack((p[i[k]],p[j[k]]),1),8,axis=0)).items()}

def object_filter(bank,points,device):
    """Approximate open-jaw and palm swept-volume test on sampled surface."""
    import torch
    t=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
    p=t(points);keep=[]
    for j in range(0,len(bank["tcp"]),64):
        xyz=t(bank["tcp"][j:j+64]);R=t(bank["rotation"][j:j+64])
        q=(p[None]-xyz[:,None])@R
        x,y,z=q.unbind(-1)
        finger=(x.abs()>=.040)&(x.abs()<=.052)&(y.abs()<=.012)&(z>=-.1385)&(z<=.0165)
        palm=(x.abs()<=.052)&(y.abs()<=.020)&(z>=-.200)&(z<-.0385)
        keep.extend((~(finger|palm).any(1)).cpu().tolist())
    return np.asarray(keep,dtype=bool)

def world_candidates(bank,mask,pose,Rw,table_z,device):
    import torch
    t=lambda x:torch.as_tensor(x,dtype=torch.float32,device=device)
    pp=t(bank["tcp"])@Rw.T+pose
    rr=Rw@t(bank["rotation"]);direction=rr[:,:,2]
    # Conservative existing SR5 fingertip box plus provisional palm envelope.
    # The pregrasp-to-grasp sweep is straight with constant orientation.
    verts=t([[x,y,z] for x in (-.052,.052) for y in (-.020,.020) for z in (-.10,.0165)])
    z=(verts[None]@rr.transpose(1,2)+pp[:,None])[:,:,2].amin(1)
    z=torch.minimum(z,z-.10*direction[:,2])
    valid=t(mask).bool()&(z>=table_z+.004)
    return pp,rr,valid,z

def diverse(bank,pp,rr,valid,z,budget):
    # Round-robin approach bins, then prefer distinct contact centers.
    import torch
    ix=torch.where(valid)[0].cpu().numpy()
    if not len(ix):return []
    p=pp.cpu().numpy();R=rr.cpu().numpy();clear=z.cpu().numpy()
    pools={}
    for j in ix:
        d=R[j,:,2];key=tuple(np.rint(d/.50).astype(int))
        pools.setdefault(key,[]).append(int(j))
    for pool in pools.values():pool.sort(key=lambda j:float(bank["score"][j]),reverse=True)
    order=sorted(pools,key=lambda k:float(bank["score"][pools[k][0]]),reverse=True)
    out=[]
    while order and len(out)<budget:
        nxt=[]
        for k in order:
            pool=pools[k]
            while pool:
                j=pool.pop(0)
                if any(np.linalg.norm(p[j]-p[h])<.008 and abs(R[j,:,0]@R[h,:,0])>.94 and R[j,:,2]@R[h,:,2]>.94 for h in out):continue
                out.append(j);break
            if pool:nxt.append(k)
            if len(out)>=budget:break
        order=nxt
    return [dict(rank=int(j)+1,score=float(bank["score"][j]),width_m=float(bank["width"][j]),tcp=p[j].tolist(),rotation=R[j].tolist(),approach=R[j,:,2].tolist(),finger_clearance_m=float(clear[j]),proposal_source="mesh_antipodal_multidirectional") for j in out]

def self_test():
    rng=np.random.default_rng(7);p=[];n=[]
    for axis in range(3):
        for sign in (-1,1):
            a=rng.uniform(-.02,.02,(2000,3));a[:,axis]=sign*.02
            z=np.zeros_like(a);z[:,axis]=sign;p.append(a);n.append(z)
    p=np.concatenate(p);n=np.concatenate(n)
    b=antipodal(p,n,seed=7,limit=512)
    assert len(b["tcp"])>100 and np.allclose(np.linalg.det(b["rotation"]),1,atol=1e-5)
    assert np.allclose(b["rotation"][:,:,2]*.006+b["tcp"],b["contacts"].mean(1),atol=1e-6)
    assert len(np.unique(np.round(b["rotation"][:,:,2],1),axis=0))>6
    import torch
    keep=object_filter(b,p,"cpu")
    assert int(keep.sum())>0
    xyz=torch.tensor([.56,0.,.045],dtype=torch.float32)
    R=torch.eye(3)
    pp,rr,ok,z=world_candidates(b,keep,xyz,R,0.,"cpu")
    assert int(ok.sum())>0 and bool((z[ok]>=.004).all())
    chosen=diverse(b,pp,rr,ok,z,5)
    assert chosen and all(x["finger_clearance_m"]>=.004 for x in chosen)
    _,_,bad,_=world_candidates(b,keep,xyz-torch.tensor([0.,0.,.30]),R,0.,"cpu")
    assert not bool(bad.any())
    print("RAL_SPATIAL_GRASP_SELF_TEST_PASS",len(b["tcp"]),int(keep.sum()),int(ok.sum()),len(chosen))
if __name__=="__main__":self_test()
