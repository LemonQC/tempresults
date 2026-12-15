#!/usr/bin/env python3
"""Stage-1 geometric audit. No GOMP grasp cache, no PPO, no physical success claims.
Conventions: meters; columns of R are closing x, finger-width y, approach +z;
object-local coordinates match ral_object_gallery.load_mesh.
"""
import argparse, csv, hashlib, json, math, sys, time, traceback
from pathlib import Path
import numpy as np
import torch

DEFAULT = dict(max_open=.080, finger_thickness=.012, finger_half_width=.012,
               finger_z_min=-.0385, finger_z_max=.0165,
               palm_half_x=.060, palm_half_y=.025, palm_z_min=-.075,
               palm_z_max=-.0385, approach=.100, contact_gap=.0008,
               contact_z=.004, clearance=.001, min_width=.006,
               normal_angle_deg=25., calibrated=False)

def write_json(p, x):
    p=Path(p); q=p.with_suffix(p.suffix+'.tmp'); q.write_text(json.dumps(x, indent=2, allow_nan=False)+'\n'); q.replace(p)

def csv_write(p, rows):
    if not rows: return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)

def hashfile(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def unit(a): return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-15)

def fibonacci(n):
    k=np.arange(n); z=1-2*(k+.5)/n; phi=k*math.pi*(3-math.sqrt(5)); r=np.sqrt(1-z*z)
    return np.stack([r*np.cos(phi),r*np.sin(phi),z],1)

def corners(lo,hi):
    return np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])

def boxes(width,c):
    """Five AABBs in TCP frame: straight approach sweep of palm+open fingers,
    then the two finger closing sweeps (up to a small precontact gap).
    Exact union for this box/translation model, not arbitrary real robot mesh.
    """
    h=c['max_open']/2; f=c['finger_thickness']; y=c['finger_half_width']; z0=c['finger_z_min']; z1=c['finger_z_max']; a=c['approach']; d=width/2+c['contact_gap']
    return np.asarray([
      [[-c['palm_half_x'],-c['palm_half_y'],c['palm_z_min']-a],[c['palm_half_x'],c['palm_half_y'],c['palm_z_max']]],
      [[h,-y,z0-a],[h+f,y,z1]], [[-h-f,-y,z0-a],[-h,y,z1]],
      [[d,-y,z0],[h+f,y,z1]], [[-h-f,-y,z0],[-d,y,z1]]],float)

def final_boxes(width,c):
    d=width/2+c['contact_gap']; f=c['finger_thickness']; y=c['finger_half_width']; z0=c['finger_z_min']; z1=c['finger_z_max']
    return np.asarray([[[-c['palm_half_x'],-c['palm_half_y'],c['palm_z_min']],[c['palm_half_x'],c['palm_half_y'],c['palm_z_max']]],[[d,-y,z0],[d+f,y,z1]],[[-d-f,-y,z0],[-d,y,z1]]])

def ray_nearest(origins,directions,tri,device,ray_chunk=48,tri_chunk=4096):
    """Two-sided Moller-Trumbore nearest positive intersection, tiled on device."""
    T=torch.as_tensor(np.array(tri,copy=True),device=device,dtype=torch.float32); hits=[]; ids=[]
    for start in range(0,len(origins),ray_chunk):
        o=torch.as_tensor(origins[start:start+ray_chunk],device=device,dtype=torch.float32)[:,None,:]
        d=torch.as_tensor(directions[start:start+ray_chunk],device=device,dtype=torch.float32)[:,None,:]
        best=torch.full((len(o),),float('inf'),device=device); ix=torch.full((len(o),),-1,dtype=torch.long,device=device)
        for j in range(0,len(T),tri_chunk):
            t=T[j:j+tri_chunk]; v0=t[None,:,0]; e1=t[None,:,1]-v0; e2=t[None,:,2]-v0
            p=torch.cross(d.expand(-1,len(t),-1),e2.expand(len(o),-1,-1),dim=-1)
            det=(e1*p).sum(-1); ok=det.abs()>1e-12; inv=torch.where(ok,1/det,0.)
            s=o-v0; u=(s*p).sum(-1)*inv; q=torch.cross(s,e1.expand(len(o),-1,-1),dim=-1)
            v=(d*q).sum(-1)*inv; dist=(e2*q).sum(-1)*inv
            valid=ok&(u>=-1e-6)&(v>=-1e-6)&(u+v<=1+1e-6)&(dist>1e-7)
            vals,idx=torch.where(valid,dist,float('inf')).min(1); upd=vals<best; best=torch.where(upd,vals,best); ix=torch.where(upd,idx+j,ix)
        hits.append(best.cpu().numpy()); ids.append(ix.cpu().numpy())
    return np.concatenate(hits),np.concatenate(ids)

def tri_box_hit(tri,lo,hi):
    """Triangle/AABB separating-axis test. Boundary contact is collision."""
    if not len(tri): return False
    lo=np.asarray(lo);hi=np.asarray(hi);center=(lo+hi)/2; half=(hi-lo)/2; t=tri-center
    e=np.roll(t,-1,axis=1)-t
    # 3 box normals, triangle normal, 9 triangle-edge cross box-axis.
    axes=np.concatenate([np.broadcast_to(np.eye(3),(len(t),3,3)),np.cross(e[:,0],e[:,1])[:,None,:],np.cross(e[:,:,None,:],np.eye(3)[None,None,:,:]).reshape(-1,9,3)],axis=1)
    proj=np.einsum('nvi,nai->nva',t,axes); rad=np.einsum('nai,i->na',np.abs(axes),half)
    sep=(proj.min(1)>rad+1e-12)|(proj.max(1)<-rad-1e-12)
    return bool(np.any(~sep.any(1)))

def inside_mesh(point,tri):
    # parity along non-axis ray, deduplicate hits on shared edges
    d=unit(np.array([.913,.371,.167])); e1=tri[:,1]-tri[:,0]; e2=tri[:,2]-tri[:,0]
    p=np.cross(d,e2); det=(e1*p).sum(1); ok=np.abs(det)>1e-13
    inv=np.divide(1.,det,out=np.zeros_like(det),where=ok); s=point-tri[:,0]; u=(s*p).sum(1)*inv; q=np.cross(s,e1)
    v=(q*d).sum(1)*inv; dist=(q*e2).sum(1)*inv
    t=np.sort(dist[ok&(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)&(dist>1e-8)])
    return bool(len(t) and (1+np.count_nonzero(np.diff(t)>1e-7))%2)

class Collision:
    def __init__(self,tri,watertight):
        self.tri=tri; self.lo=tri.min(1); self.hi=tri.max(1); self.closed=watertight; self.global_lo=self.lo.min(0);self.global_hi=self.hi.max(0)
    def collides(self,bb,R,t):
        for lo,hi in bb:
            w=corners(lo,hi)@R.T+t; lower=w.min(0)-1e-8; upper=w.max(0)+1e-8
            if np.any(lower>self.global_hi) or np.any(upper<self.global_lo): continue
            mask=((self.hi>=lower)&(self.lo<=upper)).all(1)
            indices=np.flatnonzero(mask)
            for start in range(0,len(indices),8192):
                if tri_box_hit((self.tri[indices[start:start+8192]]-t)@R,lo,hi): return True
            if self.closed and inside_mesh(((lo+hi)/2)@R.T+t,self.tri): return True
        return False

def sample_surface(tri,N,rng):
    cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]); area=np.linalg.norm(cross,axis=1)
    idx=rng.choice(len(tri),size=N,p=area/area.sum()); a,b=rng.random((2,N)); mask=a+b>1; a[mask]=1-a[mask]; b[mask]=1-b[mask]
    t=tri[idx]; p=t[:,0]+a[:,None]*(t[:,1]-t[:,0])+b[:,None]*(t[:,2]-t[:,0]); return p,unit(cross)[idx]

def propose(tri,watertight,c,a,rng,device):
    # Opposing contacts from normal rays; this finite search is not exhaustive.
    p,n=sample_surface(tri,a.rays,rng); d=-n; eps=1e-5
    dist,idx=ray_nearest(p+eps*d,d,tri,device)
    valid=(idx>=0)&np.isfinite(dist)&(dist+eps>=c['min_width'])&(dist+eps+2*c['contact_gap']<=c['max_open'])
    norms=unit(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])); ids=np.flatnonzero(valid)
    ids=ids[(norms[idx[ids]]*d[ids]).sum(1)>=math.cos(math.radians(c['normal_angle_deg']))]
    collision=Collision(tri,watertight); gs=[]; checked=0; dup=0; rejected=0
    # Randomized contact/roll pairs, seeded; finite candidate search.
    order=rng.permutation(len(ids)*a.rolls)
    for pair in order:
        k=int(pair%a.rolls);j=ids[pair//a.rolls]
        x=d[j]; width=float(dist[j]+eps); mid=p[j]+x*width/2
        seed=np.eye(3)[np.argmin(np.abs(x))]; z0=unit(seed-x*np.dot(seed,x)); z1=np.cross(x,z0)
        ang=2*math.pi*k/a.rolls; z=math.cos(ang)*z0+math.sin(ang)*z1; y=np.cross(z,x); R=np.stack([x,y,z],1)
        t=mid-c['contact_z']*z
        if any(np.linalg.norm(t-g[0])<a.dedup_m and abs(x@g[1][:,0])>.98 and z@g[1][:,2]>.98 for g in gs): dup+=1;continue
        checked+=1
        if collision.collides(boxes(width,c),R,t): rejected+=1;continue
        gs.append((t,R,width))
        if len(gs)>=a.grasps: break
    return gs,dict(rays=a.rays,opposing_pairs=len(ids),collision_checked=checked,collision_rejected=rejected,deduplicated=dup,candidates=len(gs))

def sample_union(bb,N,rng):
    # Uniform volume samples from the union; remove overlap multiplicity.
    v=np.prod(bb[:,1]-bb[:,0],1); out=[]; count=0
    while count<N:
        k=max(64,2*(N-count)); idx=rng.choice(len(bb),k,p=v/v.sum()); p=bb[idx,0]+rng.random((k,3))*(bb[idx,1]-bb[idx,0]); inside=((p[:,None]>=bb[None,:,0])&(p[:,None]<=bb[None,:,1])).all(-1).sum(1)
        keep=p[rng.random(k)<1/inside];out.append(keep);count+=len(keep)
    return np.concatenate(out)[:N]

def cache_arrays(gs,c,N,rng):
    v=[]; f=[]; s=[]; poses=[]; widths=[]
    for t,R,w in gs:
        bb=boxes(w,c); v.append(np.concatenate([corners(*b) for b in bb])@R.T+t)
        f.append(np.concatenate([corners(*b) for b in final_boxes(w,c)])@R.T+t)
        s.append(sample_union(bb,N,rng)@R.T+t); T=np.eye(4);T[:3,:3]=R;T[:3,3]=t;poses.append(T);widths.append(w)
    return [np.asarray(x,dtype=np.float32) for x in (v,f,s,poses,widths)]

def field(normals,support,v,f,s,clearance,device,chunk=128):
    """Exact max penetration for proxy swept boxes + sampled mean, meter outputs.
    h(n)=min n*x. Positive signed deficit means insufficient clearance.
    """
    V,F,S,H=[torch.as_tensor(x,device=device,dtype=torch.float32) for x in (v,f,s,support)]
    out=[]
    for i in range(0,len(normals),chunk):
        n=torch.as_tensor(normals[i:i+chunk],device=device,dtype=torch.float32)
        h=(n@H.T).amin(-1)[:,None]
        sw=h-torch.einsum('di,kvi->dkv',n,V).amin(-1)
        fin=h-torch.einsum('di,kvi->dkv',n,F).amin(-1)
        mean=(h[:,:,None]-torch.einsum('di,kvi->dkv',n,S)).clamp_min(0).mean(-1)
        out.append([x.cpu().numpy() for x in (sw,fin,mean)])
    return tuple(np.concatenate([x[j] for x in out],0) for j in range(3))

def support_data(tri):
    from scipy.spatial import ConvexHull
    v=np.unique(tri.reshape(-1,3),axis=0); hull=ConvexHull(v); hn=unit(-hull.equations[:,:3]); _,ids=np.unique(np.round(hn,5),axis=0,return_index=True)
    return v[hull.vertices], hn[np.sort(ids)]

def benchmark(normals,support,v,device,steps=100,clearance=.001):
    # Timing for 512 environments of ONE object; compute only max intrusion.
    H,V=[torch.as_tensor(x,device=device,dtype=torch.float32) for x in (support,v)]
    n=torch.as_tensor(normals[np.arange(512)%len(normals)],device=device,dtype=torch.float32)
    def sync():
        if device.type=='cuda':torch.cuda.synchronize(device)
    def step():
        return ((n@H.T).amin(1)[:,None]-torch.einsum('di,kvi->dkv',n,V).amin(-1)+clearance).clamp_min(0).amin(1)
    for _ in range(10):step()
    sync();t=time.perf_counter()
    for _ in range(steps):step()
    sync();dt=(time.perf_counter()-t)/steps
    return dict(same_object_512_reward_ms=dt*1000,env_reward_evals_per_sec=512/dt)

def report_plot(p,n,score,nsphere):
    try:
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        z=n[:nsphere];fig,ax=plt.subplots(figsize=(8,3.7)); sc=ax.scatter(np.degrees(np.arctan2(z[:,1],z[:,0])),np.degrees(np.arcsin(z[:,2])),c=score[:nsphere]*1000,s=8,cmap='viridis');fig.colorbar(sc,ax=ax,label='Minimum max deficit (mm)');ax.set(xlabel='Object-local longitude (deg)',ylabel='Latitude (deg)',title=p.stem);fig.tight_layout();fig.savefig(p,dpi=130);plt.close(fig)
    except ImportError:pass

def audit(row,a,c,device,out):
    from ral_object_gallery import load_mesh
    import trimesh
    oid=row['object_id']; dst=out/oid;dst.mkdir(exist_ok=True); path=(a.asset_root/row['usd_relpath']) if a.asset_root else Path(row['usd_path'])
    if not path.is_file(): raise FileNotFoundError(path)
    digest=hashfile(path)
    if row.get('source_sha256') and digest!=row['source_sha256']:raise ValueError('USD SHA256 mismatch: '+str(path))
    tri,_,meta=load_mesh(path.resolve(),row['scale']); mesh=trimesh.Trimesh(vertices=tri.reshape(-1,3),faces=np.arange(tri.size//3).reshape(-1,3),process=True)
    mesh.fix_normals();tri=np.asarray(mesh.triangles,dtype=np.float64);support,hn=support_data(tri);rng=np.random.default_rng(a.seed+int(row['official_id'])+(10000 if row['official_split']=='unseen' else 0)); st=time.perf_counter()
    gs,stats=propose(tri,bool(mesh.is_watertight),c,a,rng,device)
    meta.update(stats);meta.update(dict(object_id=oid,split=row['official_split'],source=str(path),source_sha256=digest,scale=row['scale'],extents_mm=(mesh.extents*1000).tolist(),watertight=bool(mesh.is_watertight),winding_consistent=bool(mesh.is_winding_consistent),gripper_config=c,geometry_only=True))
    if not gs:
        meta.update(status='NO_CANDIDATES_UNKNOWN',elapsed_s=time.perf_counter()-st);write_json(dst/'meta.json',meta);return meta
    v,f,s,g,width=cache_arrays(gs,c,a.sweep_samples,rng);ns=fibonacci(a.directions); normals=np.concatenate([ns,hn]); sw,fin,mean=field(normals,support,v,f,s,c['clearance'],device)
    # Signed support deficit, exact for proxy. Margin included only in feasibility.
    best=sw.min(1); best_idx=sw.argmin(1); final=fin.min(1); m=mean.min(1); isclear=best<=-c['clearance']; finalclear=final<=-c['clearance'];
    np.savez_compressed(dst/'cache.npz',sweep_vertices=v,final_vertices=f,sweep_samples=s,grasp_tcp_object=g,width_m=width,support_vertices=support.astype(np.float32),normals=normals.astype(np.float32),sweep_signed_deficit_m=sw,final_signed_deficit_m=fin,mean_intrusion_m=mean,clearance_m=np.float32(c['clearance']))
    rows=[]
    # Approach-only angle diagnostic, not GOMP full pose / bbox reward.
    vertical_angle=np.degrees(np.arccos(np.clip((normals@(-g[:,:3,2]).T).max(1),-1,1)))
    for i,n in enumerate(normals):
        rows.append(dict(direction_id=i,kind='sphere' if i<len(ns) else 'hull_face_not_stability_verified',nx=n[0],ny=n[1],nz=n[2],best_candidate=int(best_idx[i]),min_sweep_signed_deficit_mm=best[i]*1000,min_final_signed_deficit_mm=final[i]*1000,min_mean_intrusion_mm=m[i]*1000,clear_candidates=int((sw[i]<=-c['clearance']).sum()),geometry_clear=int(isclear[i]),nearest_vertical_approach_deg=vertical_angle[i]))
    csv_write(dst/'directions.csv',rows);report_plot(dst/'conflict.png',normals,np.maximum(best+c['clearance'],0),len(ns))
    coverage={}
    for k in sorted(set([min(len(gs),i) for i in (8,16,32,64,128,len(gs))])):
        coverage[str(k)]=float(np.mean(sw[:len(ns),:k].min(1)<=-c['clearance']))
    meta.update(status='GEOMETRY_ONLY',sphere_clear_fraction=float(isclear[:len(ns)].mean()),hull_direction_count=len(hn),hull_clear_fraction=float(isclear[len(ns):].mean()),sphere_final_clear_fraction=float(finalclear[:len(ns)].mean()),sphere_min_deficit_mm=float(best[:len(ns)].min()*1000),sphere_max_deficit_mm=float(best[:len(ns)].max()*1000),sphere_has_clear_and_conflict=bool(isclear[:len(ns)].any() and (~isclear[:len(ns)]).any()),hull_has_clear_and_conflict=bool(isclear[len(ns):].any() and (~isclear[len(ns):]).any()),candidate_prefix_clear_fraction=coverage,elapsed_s=time.perf_counter()-st)
    meta.update(benchmark(normals,support,v,device,clearance=c['clearance']));write_json(dst/'meta.json',meta);return meta

def selftest(device):
    # Synthetic only for numerical unit tests; NEVER included in dataset audit.
    bb=np.array([[-.02,-.01,-.01],[.02,.01,.01]]); v=corners(*bb)[None]; sup=corners(np.array([-.03,-.02,0]),np.array([.03,.02,.01])); n=np.array([[0,0,1],[0,0,-1],[1,0,0]],float)
    sw,fin,mean=field(n,sup,v,v,v,.001,device);np.testing.assert_allclose(sw[:,0],[.01,0.,-.01],atol=1e-7)
    t=np.array([[[-2,0,0],[2,0,0],[0,2,0]]],float); assert tri_box_hit(t,[-.5,-.5,-.5],[.5,.5,.5]); assert not tri_box_hit(t,[4,4,4],[5,5,5]);
    dist,ix=ray_nearest(np.array([[0,0,1.]]),np.array([[0,0,-1.]]),t,device);np.testing.assert_allclose(dist,[1.]);assert ix[0]==0
    rng=np.random.default_rng(3); b=boxes(.04,DEFAULT); s=sample_union(b,100,rng);assert (((s[:,None]>=b[None,:,0])&(s[:,None]<=b[None,:,1])).all(-1).any(1)).all()
    assert np.isfinite(mean).all();print('SELFTEST PASS',device)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,default=Path('assets/gomp_manifest.json'));p.add_argument('--asset-root',type=Path);p.add_argument('--project',type=Path,default=Path('.'));p.add_argument('--out',type=Path,default=Path('outputs/conflict_audit_v1'));p.add_argument('--split',choices=['seen','unseen','all'],default='seen');p.add_argument('--ids',nargs='+');p.add_argument('--limit',type=int);p.add_argument('--rays',type=int,default=512);p.add_argument('--rolls',type=int,default=12);p.add_argument('--grasps',type=int,default=64);p.add_argument('--directions',type=int,default=2048);p.add_argument('--sweep-samples',type=int,default=256);p.add_argument('--dedup-m',type=float,default=.004);p.add_argument('--seed',type=int,default=17);p.add_argument('--device',default='cuda:0');p.add_argument('--gripper-json',type=Path);p.add_argument('--selftest',action='store_true');a=p.parse_args();device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; use your existing CUDA-enabled PyTorch or explicit --device cpu for selftest only.')
    if a.selftest:selftest(device);return
    if min(a.rays,a.rolls,a.grasps,a.directions,a.sweep_samples)<1:raise ValueError('sampling parameters must be positive')
    sys.path.insert(0,str((a.project/'scripts').resolve()));c=DEFAULT.copy()
    if a.gripper_json:
        changes=json.loads(a.gripper_json.read_text());unknown=set(changes)-set(c)
        if unknown:raise ValueError('Unknown gripper fields: '+str(unknown))
        c.update(changes)
    if not (0<c['min_width']<c['max_open'] and c['finger_z_min']<c['contact_z']<c['finger_z_max'] and c['palm_z_min']<c['palm_z_max'] and all(c[k]>0 for k in ['finger_thickness','finger_half_width','palm_half_x','palm_half_y','approach','contact_gap','clearance'])):raise ValueError('Invalid gripper config')
    rows=json.loads(a.manifest.read_text())['objects']; ids=[r['object_id'] for r in rows]
    if len(set(ids))!=len(ids):raise ValueError('Duplicate manifest object ids')
    if sum(r['official_split']=='seen' for r in rows)!=66 or sum(r['official_split']=='unseen' for r in rows)!=20:raise ValueError('Expected frozen 66/20 manifest')
    if a.ids and set(a.ids)-set(ids):raise ValueError('Unknown object ids: '+str(set(a.ids)-set(ids)))
    rows=[r for r in rows if (a.split=='all' or r['official_split']==a.split) and (not a.ids or r['object_id'] in a.ids)]
    if a.limit:rows=rows[:a.limit]
    if not rows:raise ValueError('No matching objects')
    a.out.mkdir(parents=True,exist_ok=True);
    if any(a.out.iterdir()):raise RuntimeError('Output directory is not empty; choose a new --out to avoid mixing runs.')
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()};config.update(gripper=c,torch_version=torch.__version__,gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,manifest_sha256=hashfile(a.manifest),warning='Geometry-only; no stability, IK, force closure, physical grasp or PPO. Proxy gripper until calibrated.')
    write_json(a.out/'run_config.json',config); print('Device:',device,config['gpu'],'objects:',len(rows),'calibrated:',c['calibrated'],flush=True);results=[]
    for j,r in enumerate(rows):
        oid=r['object_id'];print(f'[{j+1}/{len(rows)}] {oid}',flush=True)
        try:rec=audit(r,a,c,device,a.out)
        except Exception as e:
            traceback.print_exc();rec=dict(object_id=oid,split=r['official_split'],status='ERROR',error=str(e));dst=a.out/oid;dst.mkdir(exist_ok=True);write_json(dst/'meta.json',rec)
        results.append(rec);summary=[{k:v for k,v in x.items() if not isinstance(v,(list,dict))} for x in results];csv_write(a.out/'summary.csv',summary);write_json(a.out/'summary.json',results);print({k:rec.get(k) for k in ['status','candidates','sphere_clear_fraction','hull_clear_fraction','elapsed_s','error']},flush=True)
    print('DONE',a.out,'errors',sum(r['status']=='ERROR' for r in results),flush=True)
    if any(r['status']=='ERROR' for r in results):sys.exit(2)
if __name__=='__main__':main()
