#!/usr/bin/env python3
"""Paired, protocol-eliminated tabletop geometry audit (v2).
No PPO, GOMP grasp cache, target poses, new objects or physical success labels.
All lengths in metres; fixed TCP orientation and straight approach; symmetric
box-proxy jaws. Surface collision intervals solved analytically, then checked
with the independent SAT/containment implementation in v1.
"""
import argparse, glob, math, sys, time, traceback, json
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'conflict_audit_v1'))
import ral_conflict_audit as v1

def slab_projection(tri,y0,y1,z0,z1,return_ids=False):
    """Per-triangle min/max x over intersection with y/z slab.
    Vertices of clipped polygon: original vertices, edge/plane intersections,
    or intersection of two slab planes and the triangle plane. Vectorized.
    Empty intersections removed. This is not a surface sampling method.
    """
    if not len(tri):return (np.empty((0,2)),np.empty(0,dtype=int)) if return_ids else np.empty((0,2))
    tol=1e-10
    mask=(tri[:,:,1].max(1)>=y0-tol)&(tri[:,:,1].min(1)<=y1+tol)&(tri[:,:,2].max(1)>=z0-tol)&(tri[:,:,2].min(1)<=z1+tol)
    t=tri[mask]
    if not len(t):return (np.empty((0,2)),np.empty(0,dtype=int)) if return_ids else np.empty((0,2))
    low=np.full(len(t),np.inf);high=np.full(len(t),-np.inf)
    def add(p,ok):
        ok=ok&(p[:,1]>=y0-tol)&(p[:,1]<=y1+tol)&(p[:,2]>=z0-tol)&(p[:,2]<=z1+tol)
        np.minimum(low,np.where(ok,p[:,0],np.inf),out=low)
        np.maximum(high,np.where(ok,p[:,0],-np.inf),out=high)
    for j in range(3):
        a=t[:,j];b=t[:,(j+1)%3];e=b-a
        add(a,np.ones(len(t),bool))
        for axis,value in ((1,y0),(1,y1),(2,z0),(2,z1)):
            ok=np.abs(e[:,axis])>1e-15
            u=np.divide(value-a[:,axis],e[:,axis],out=np.zeros(len(t)),where=ok)
            add(a+u[:,None]*e,ok&(u>=-tol)&(u<=1+tol))
    a=t[:,0];u=t[:,1]-a;v=t[:,2]-a;det=u[:,1]*v[:,2]-u[:,2]*v[:,1];ok=np.abs(det)>1e-16
    for y in (y0,y1):
        for z in (z0,z1):
            dy=y-a[:,1];dz=z-a[:,2]
            s=np.divide(dy*v[:,2]-dz*v[:,1],det,out=np.zeros(len(t)),where=ok)
            r=np.divide(u[:,1]*dz-u[:,2]*dy,det,out=np.zeros(len(t)),where=ok)
            add(a+s[:,None]*u+r[:,None]*v,ok&(s>=-tol)&(r>=-tol)&(s+r<=1+tol))
    valid=low<=high
    result=np.stack([low[valid],high[valid]],1)
    return (result,np.flatnonzero(mask)[valid]) if return_ids else result

def first_free(lower,upper,forbidden):
    """First allowed u after removing closed intervals, with numerical guard.
    Each blocked interval is already expanded by a user-visible tolerance.
    """
    u=lower
    for l,h in sorted(forbidden):
        if h<u:continue
        if l>u:break
        u=np.nextafter(h,np.inf)
        if u>upper:return None
    return float(u) if u<=upper else None

def solve_opening(local,width,c,extra,guard,diag=None):
    """Find minimum half-opening u satisfying swept SURFACE nonintersection.
    d=width/2+contact_gap, u>=d+extra. Closing sweep [d,u+f] is nested.
    Positive finger open approach sweep x=[u,u+f], fixed y/z slab.
    Each clipped triangle x projection [l,h] forbids u in [l-f,h].
    Negative finger mirrors x. Palm and final boxes tested independently.
    """
    d=width/2+c['contact_gap'];lo=d+extra;hi=c['max_open']/2
    if lo>hi:
        if diag is not None:diag['reason']='opening_limit'
        return None,False,0
    f=c['finger_thickness'];y=c['finger_half_width'];z0=c['finger_z_min'];z1=c['finger_z_max']
    palm=np.asarray([[-c['palm_half_x'],-c['palm_half_y'],c['palm_z_min']-c['approach']],[c['palm_half_x'],c['palm_half_y'],c['palm_z_max']]])
    # Palm does not depend on opening.
    m=((local.max(1)>=palm[0])&(local.min(1)<=palm[1])).all(1)
    if v1.tri_box_hit(local[m],*palm):
        if diag is not None:diag['reason']='palm_surface'
        return None,False,0
    forbidden=[];cap=hi;max_surface_ok=True
    for sign in (1,-1):
        t=local.copy();t[:,:,0]*=sign
        # Restrict triangles to x extent reachable by the finger.
        t=t[(t[:,:,0].max(1)>=d-guard)&(t[:,:,0].min(1)<=hi+f+guard)]
        close=slab_projection(t,-y,y,z0,z1)
        close=close[close[:,1]>=d-guard]
        if len(close):
            cap=min(cap,float(close[:,0].min()-f-guard))
            if np.any(close[:,0]<=hi+f):max_surface_ok=False
        approach=slab_projection(t,-y,y,z0-c['approach'],z1)
        for l,h in approach:
            l=float(l-f-guard);h=float(h+guard)
            if h>=lo and l<=hi:forbidden.append((l,h))
            if l+guard<=hi<=h-guard:max_surface_ok=False
    u=first_free(lo,cap,forbidden) if cap>=lo else None
    if diag is not None:
        diag.update(reason='verified_surface' if u is not None else 'closure_limit' if cap<lo else 'approach_intervals',closure_cap_mm=2*cap*1000,opening_lower_mm=2*lo*1000)
    return u,max_surface_ok,len(forbidden)

def boxes_at(width,u,c):
    cfg=dict(c,max_open=2*float(u));return v1.boxes(width,cfg)

def vertices(bb,R,t):
    return np.concatenate([v1.corners(*b) for b in bb])@R.T+t

def pad_support_recenter(local,R,t,c,a):
    """Second geometric proposal family. The contact pair from a normal ray
    may be recessed behind a rim. Compute the true two pad-side extrema of
    the object surface inside the entire finger slab, then re-center the
    closing axis and update width. Require near-extreme opposing normals
    on the interior of both pads; no claim of force closure.
    """
    y=c['finger_half_width']; z0=c['finger_z_min']; z1=c['finger_z_max']
    pad=.001
    full=slab_projection(local,-y,y,z0,z1)
    core,idx=slab_projection(local,-y+pad,y-pad,z0+pad,z1-pad,True)
    if not len(full) or not len(core):return None,'pad_empty'
    lo=float(full[:,0].min());hi=float(full[:,1].max());w=hi-lo
    if not c['min_width']<=w<=c['max_open']-2*(c['contact_gap']+a.min_extra):return None,'pad_width'
    normals=v1.unit(np.cross(local[idx,1]-local[idx,0],local[idx,2]-local[idx,0]))
    cos=math.cos(math.radians(c['normal_angle_deg']))
    # Interior support near the exact outermost surfaces; 0.1 mm tolerance
    # accommodates numerical/mesh tessellation differences, not penetration.
    tol=1e-4
    if not ((core[:,0]<=lo+tol)&(normals[:,0]<=-cos)).any():return None,'pad_left_normal'
    if not ((core[:,1]>=hi-tol)&(normals[:,0]>=cos)).any():return None,'pad_right_normal'
    shift=(lo+hi)/2
    return (t+R[:,0]*shift,w),'pad_support'

def search(tri,watertight,c,a,device,rng):
    from collections import Counter
    p,n=v1.sample_surface(tri,a.rays,rng);d=-n;eps=1e-5
    dist,ix=v1.ray_nearest(p+eps*d,d,tri,device)
    width=dist+eps;valid=(ix>=0)&np.isfinite(width)&(width>=c['min_width'])&(width/2+c['contact_gap']+a.min_extra<=c['max_open']/2)
    norms=v1.unit(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]));ids=np.flatnonzero(valid)
    ids=ids[(norms[ix[ids]]*d[ids]).sum(1)>=math.cos(math.radians(c['normal_angle_deg']))]
    order=rng.permutation(len(ids)*a.rolls*len(a.contact_depths))
    collider=v1.Collision(tri,watertight);ret=[];log=[];dedup=set();checked=0;seed_checked=0;reason=Counter();pad_reason=Counter();family_count=Counter()
    def evaluate(t,R,w,depth,family):
        nonlocal checked
        if checked>=a.trials or len(ret)>=a.grasps:return False
        x=R[:,0];z=R[:,2];xx=x if x[np.argmax(np.abs(x))]>=0 else -x
        key=tuple(np.rint(np.r_[t/a.dedup_m,xx/.15,z/.15,w/.001]).astype(int))
        if key in dedup:return False
        dedup.add(key);checked+=1
        local=(tri-t)@R
        full=boxes_at(w,c['max_open']/2,c)
        # Keep separate rejection bits, not just the first collision.
        bits=[bool(collider.collides(b[None],R,t)) for b in full]
        fixed=not any(bits)
        diag={}
        u,pred,ninterval=solve_opening(local,w,c,a.min_extra,a.guard,diag)
        analytic_found=u is not None
        verified=analytic_found and not collider.collides(boxes_at(w,u,c),R,t)
        rejected=bool(analytic_found and not verified)
        fallback=bool(fixed and not verified)
        if fallback:u=c['max_open']/2;verified=True
        why='verified' if verified else 'independent_sat_or_containment' if rejected else diag.get('reason','unknown')
        reason[why]+=1;family_count[family+'_tested']+=1
        log.append(dict(trial=checked,family=family,width_mm=w*1000,contact_depth_mm=depth*1000,fixed_clear=int(fixed),fixed_palm_hit=int(bits[0]),fixed_approach_hit=int(bits[1] or bits[2]),fixed_closure_hit=int(bits[3] or bits[4]),analytic_found=int(analytic_found),analytic_sat_rejected=int(rejected),surface_fixed_disagree=int(pred!=fixed),fallback_fixed=int(fallback),verified_adaptive=int(verified),adaptive_open_mm=2*u*1000 if verified else '',forbidden_intervals=ninterval,rejection_reason=why,closure_cap_mm=diag.get('closure_cap_mm',''),opening_lower_mm=diag.get('opening_lower_mm','')))
        if verified:
            family_count[family+'_retained']+=1;ret.append(dict(t=t,R=R,w=w,u=u,fixed=fixed,trial=checked,depth=depth,family=family))
        return verified
    for pair in order:
        if checked>=a.trials or len(ret)>=a.grasps:break
        k=int(pair%a.rolls);depth=a.contact_depths[(pair//a.rolls)%len(a.contact_depths)];j=ids[pair//(a.rolls*len(a.contact_depths))]
        x=d[j];w=float(width[j]);mid=p[j]+x*w/2
        seed=np.eye(3)[np.argmin(np.abs(x))];z0=v1.unit(seed-x*np.dot(seed,x));z1=np.cross(x,z0);ang=2*math.pi*k/a.rolls
        z=math.cos(ang)*z0+math.sin(ang)*z1;y=np.cross(z,x);R=np.stack([x,y,z],1);t=mid-depth*z
        seed_checked+=1
        ok=evaluate(t,R,w,depth,'normal_ray')
        if not ok and a.pad_recenter and checked<a.trials and len(ret)<a.grasps:
            refined,why=pad_support_recenter((tri-t)@R,R,t,c,a);pad_reason[why]+=1
            if refined is not None:evaluate(refined[0],R,refined[1],depth,'pad_support')
    return ret,log,dict(opposing_pairs=len(ids),ray_hits=int((ix>=0).sum()),ray_width_ok=int(valid.sum()),seed_poses_checked=seed_checked,proposal_budget=a.trials,proposals_checked=checked,retained=len(ret),fixed_retained=sum(g['fixed'] for g in ret),adaptive_only_retained=sum(not g['fixed'] for g in ret),budget_hit=checked>=a.trials,cap_hit=len(ret)>=a.grasps,analytic_sat_rejections=sum(r['analytic_sat_rejected'] for r in log),surface_fixed_disagreements=sum(r['surface_fixed_disagree'] for r in log),fallback_fixed=sum(r['fallback_fixed'] for r in log),rejection_counts=dict(reason),pad_screen_counts=dict(pad_reason),family_counts=dict(family_count),palm_hits=sum(r['fixed_palm_hit'] for r in log),approach_hits=sum(r['fixed_approach_hit'] for r in log),closure_hits=sum(r['fixed_closure_hit'] for r in log))

def margins(normals,support,verts,device,chunk=128):
    H=torch.as_tensor(support,dtype=torch.float32,device=device);V=torch.as_tensor(verts,dtype=torch.float32,device=device);out=[]
    for i in range(0,len(normals),chunk):
        n=torch.as_tensor(normals[i:i+chunk],dtype=torch.float32,device=device)
        out.append((torch.einsum('di,kvi->dkv',n,V).amin(2)-(n@H.T).amin(1)[:,None]).cpu().numpy())
    return np.concatenate(out)

def angular_upper(normals,feasible,device,chunk=256):
    if not len(feasible):return np.full(len(normals),np.nan)
    F=torch.as_tensor(feasible,dtype=torch.float32,device=device);out=[]
    for i in range(0,len(normals),chunk):
        n=torch.as_tensor(normals[i:i+chunk],dtype=torch.float32,device=device)
        out.append(torch.rad2deg(torch.acos((n@F.T).amax(1).clamp(-1,1))).cpu().numpy())
    return np.concatenate(out)

def read_states(a):
    """Explicitly opt in to historical state format, never treat failures as proof.
    pose_local=[x,y,z,q0,q1,q2,q3], user must specify actual quaternion order.
    Only records with asset hash, settling and valid unit quaternion are accepted.
    No inference that historical labels were causally paired.
    """
    from scipy.spatial.transform import Rotation
    out={};seen=set();skips=0
    for pattern in a.state_glob:
        for path in sorted(glob.glob(pattern,recursive=True)):
            try:data=json.loads(Path(path).read_text())
            except (ValueError,OSError):skips+=1;continue
            if not isinstance(data,dict):continue
            for r in data.get('states',[]):
                oid=r.get('object_id');sid=r.get('state_id');pose=np.asarray(r.get('pose_local',[]),dtype=float)
                if not oid or not sid or sid in seen or not r.get('asset_sha256') or not r.get('settling') or pose.shape!=(7,) or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:])-1)>.002:skips+=1;continue
                q=pose[3:];q=q[[1,2,3,0]] if a.quat_order=='wxyz' else q
                n=Rotation.from_quat(q).as_matrix().T@np.array([0.,0.,1.])
                seen.add(sid);out.setdefault(oid,[]).append(dict(n=n,state_id=sid,asset_sha256=r['asset_sha256'],label=r.get('label',''),physical_success=r.get('physical_success'),parent_state_id=r.get('parent_state_id',''),source_path=path))
    print('Historical records loaded:',sum(map(len,out.values())),'skipped:',skips,flush=True);return out

def resolve_asset(row,a):
    """Verify the frozen original asset AND any path-only localized override.
    Never apply a new scale or accept a different source identity.
    """
    oid=row['object_id'];original=(a.asset_root/row['usd_relpath']) if a.asset_root else Path(row['usd_path'])
    digest=v1.hashfile(original)
    if digest!=row['source_sha256']:raise ValueError('Original USD SHA256 mismatch: '+str(original))
    override=a.local_overrides.get(oid)
    if override and override.get('original_source_sha256'):
        if override['original_source_sha256']!=digest or override.get('usd_relpath')!=row['usd_relpath'] or not np.array_equal(np.asarray(override['scale']),np.asarray(row['scale'])):raise ValueError('Localized source identity or scale mismatch: '+oid)
        path=Path(override['usd_path'])
        localized_digest=v1.hashfile(path)
        if localized_digest!=override['source_sha256']:raise ValueError('Localized USD SHA256 mismatch: '+str(path))
        return path,digest,dict(original_usd=str(original),resolved_usd=str(path),resolved_sha256=localized_digest,asset_resolution='verified_localization')
    return original,digest,dict(original_usd=str(original),resolved_usd=str(original),resolved_sha256=digest,asset_resolution='original')

def audit(row,a,c,device,history):
    from ral_object_gallery import load_mesh
    import trimesh
    oid=row['object_id'];dst=a.out/oid;dst.mkdir(exist_ok=True);path,digest,assetmeta=resolve_asset(row,a)
    tri,_,meta=load_mesh(path.resolve(),row['scale']);mesh=trimesh.Trimesh(vertices=tri.reshape(-1,3),faces=np.arange(tri.size//3).reshape(-1,3),process=True);mesh.fix_normals();tri=np.asarray(mesh.triangles,dtype=np.float64)
    support,hn=v1.support_data(tri);rng=np.random.default_rng(a.seed+int(row['official_id'])+(10000 if row['official_split']=='unseen' else 0));start=time.perf_counter()
    gs,logs,stats=search(tri,bool(mesh.is_watertight),c,a,device,rng);v1.csv_write(dst/'proposals.csv',logs)
    meta.update(assetmeta);meta.update(stats);meta.update(object_id=oid,split=row['official_split'],asset_sha256=digest,extents_mm=(mesh.extents*1000).tolist(),watertight=bool(mesh.is_watertight),calibrated=bool(c['calibrated']),geometry_only=True)
    if not gs:
        meta.update(status='NO_VERIFIED_GEOMETRIC_CANDIDATES_UNKNOWN',elapsed_s=time.perf_counter()-start);v1.write_json(dst/'meta.json',meta);return meta
    # Same set of independently generated and verified contact/TCP relations.
    av=np.array([vertices(boxes_at(g['w'],g['u'],c),g['R'],g['t']) for g in gs]);fv=np.array([vertices(boxes_at(g['w'],c['max_open']/2,c),g['R'],g['t']) for g in gs]);valid=np.array([g['fixed'] for g in gs],bool)
    sphere=v1.fibonacci(a.directions);hist=[r for r in history.get(oid,[]) if r['asset_sha256']==digest];hnorm=np.asarray([r['n'] for r in hist]).reshape(-1,3);normals=np.concatenate([sphere,hn,hnorm])
    kind=np.array(['sphere']*len(sphere)+['hull_face_NOT_stability']*len(hn)+['historical_settling_record']*len(hist))
    A=margins(normals,support,av,device);F=margins(normals,support,fv,device);F[:,~valid]=-np.inf
    if valid.any():
        # Proof check: same contact/TCP; smaller opening cannot worsen table
        # min clearance under our symmetric box/straight protocol model.
        min_gain=float((A[:,valid]-F[:,valid]).min())
        if min_gain< -2e-6:raise RuntimeError('Opening dominance violated: '+str(min_gain))
    else:min_gain=None
    best=A.max(1);best_fixed=F.max(1);clear=best>=c['clearance'];fixed_clear=best_fixed>=c['clearance'];repair=clear&~fixed_clear
    # When neither protocol has a sampled feasible direction, do NOT claim impossibility.
    deficit=np.maximum(0,c['clearance']-best)
    # Rigorous conservative Lipschitz constant for the retained candidate set:
    # bounding box cross-difference bounds every ||b-x||.
    lo=av.reshape(-1,3).min(0);hi=av.reshape(-1,3).max(0);radius=float(np.linalg.norm(np.maximum(abs(hi-support.min(0)),abs(support.max(0)-lo))))
    lower=2*np.degrees(np.arcsin(np.minimum(1,deficit/(2*max(radius,1e-9)))))
    upper=angular_upper(normals,sphere[clear[:len(sphere)]],device);upper[clear]=0.
    ids=A.argmax(1);fixed_ids=F.argmax(1) if valid.any() else np.full(len(normals),-1)
    rows=[]
    for i,n in enumerate(normals):
        h=hist[i-len(sphere)-len(hn)] if kind[i]=='historical_settling_record' else {}
        rows.append(dict(kind=kind[i],nx=float(n[0]),ny=float(n[1]),nz=float(n[2]),best_adaptive_mm=float(best[i]*1000),best_fixed_mm=float(best_fixed[i]*1000) if np.isfinite(best_fixed[i]) else '',adaptive_clear=int(clear[i]),fixed_clear=int(fixed_clear[i]),protocol_repair=int(repair[i]) if valid.any() else '',adaptive_candidate=int(ids[i]),fixed_candidate=int(fixed_ids[i]),geometric_angle_lower_deg=float(lower[i]),sampled_sphere_angle_upper_deg=float(upper[i]) if np.isfinite(upper[i]) else '',state_id=h.get('state_id',''),historical_label=h.get('label',''),physical_success=h.get('physical_success',''),parent_state_id=h.get('parent_state_id',''),source_path=h.get('source_path','')))
    v1.csv_write(dst/'directions.csv',rows);v1.report_plot(dst/'residual_conflict.png',normals,deficit,len(sphere))
    T=np.tile(np.eye(4),(len(gs),1,1));T[:,:3,:3]=[g['R'] for g in gs];T[:,:3,3]=[g['t'] for g in gs]
    trial=np.array([g['trial'] for g in gs]);coverage=[]
    for b in sorted(set([min(len(logs),x) for x in (128,256,512,1024,2048,4096,len(logs))])):
        q=trial<=b
        if q.any():
            ca=A[:len(sphere),q].max(1)>=c['clearance'];cf=F[:len(sphere),q].max(1)>=c['clearance']
            coverage.append(dict(proposals=b,retained=int(q.sum()),fixed_retained=int((q&valid).sum()),adaptive_clear_fraction=float(ca.mean()),fixed_clear_fraction=float(cf.mean())))
        else:coverage.append(dict(proposals=b,retained=0,fixed_retained=0,adaptive_clear_fraction=None,fixed_clear_fraction=None))
    v1.csv_write(dst/'coverage.csv',coverage)
    for name,mask in [('sphere',kind=='sphere'),('hull',kind=='hull_face_NOT_stability'),('historical',kind=='historical_settling_record')]:
        meta[name+'_count']=int(mask.sum())
        if mask.any():
            meta[name+'_fixed_clear_fraction']=float(fixed_clear[mask].mean()) if valid.any() else None
            meta[name+'_adaptive_clear_fraction']=float(clear[mask].mean())
            meta[name+'_protocol_repair_fraction']=float(repair[mask].mean()) if valid.any() else None
            meta[name+'_adaptive_residual_fraction']=float((~clear[mask]).mean())
    meta.update(status='GEOMETRY_ONLY',min_paired_gain_mm=None if min_gain is None else min_gain*1000,median_adaptive_open_mm=float(np.median([2*g['u']*1000 for g in gs])),radius_bound_m=radius,elapsed_s=time.perf_counter()-start,sphere_sample_has_clear_and_residual=bool(clear[:len(sphere)].any() and (~clear[:len(sphere)]).any()),coverage=coverage)
    meta.update(v1.benchmark(normals,support,av,device,clearance=c['clearance']))
    # If fixed protocol absent, keep its mask explicit; no fake finite margin.
    np.savez_compressed(dst/'cache.npz',grasp_tcp_object=T.astype(np.float32),width_m=np.array([g['w'] for g in gs],np.float32),optimal_open_m=np.array([2*g['u'] for g in gs],np.float32),adaptive_sweep_vertices=av.astype(np.float32),fixed_sweep_vertices=fv.astype(np.float32),fixed_valid=valid,support_vertices=support.astype(np.float32),normals=normals.astype(np.float32),adaptive_margin_m=A,fixed_margin_m=F,trial=trial,family=np.array([g['family'] for g in gs]))
    v1.write_json(dst/'meta.json',meta);return meta

def selftest(device):
    v1.selftest(device)
    # Unit geometry only; never enters the dataset audit.
    t=np.array([[[-1.,-2.,-2.],[1.,2.,-2.],[3.,0.,2.]]])
    r=slab_projection(t,-.1,.1,-.1,.1);assert r.shape==(1,2) and r[0,0]<r[0,1]
    # Entire slab cross-section lies inside a triangle: corner-line cases.
    t=np.array([[[.03,-1.,-1.],[.03,1.,-1.],[.03,0.,1.]]])
    np.testing.assert_allclose(slab_projection(t,-.01,.01,-.01,.01),[[.03,.03]],atol=1e-10)
    assert first_free(.02,.04,[(.019,.025),(.024,.03)])>.03
    assert first_free(.02,.04,[(.01,.05)]) is None
    c=dict(v1.DEFAULT);width=.02
    u,_,_=solve_opening(np.array([[[.5,.5,.5],[.6,.5,.5],[.5,.6,.5]]]),width,c,.001,1e-5)
    np.testing.assert_allclose(u,width/2+c['contact_gap']+.001)
    # Non-monotonic approach obstacle at x=.022, in approach-only region.
    c=dict(c,palm_half_x=.010)  # isolate finger from palm in this unit fixture
    tri=np.array([[[.022,-.003,-.10],[.022,.003,-.10],[.022,0,-.09]]])
    u,_,_=solve_opening(tri,width,c,.001,1e-5)
    assert u is not None and u>.022
    coll=v1.Collision(tri,False);assert not coll.collides(boxes_at(width,u,c),np.eye(3),np.zeros(3))
    # Check analytical projection against independent SAT across random triangles
    # and opening values; omit intervals within tolerance of a boundary.
    rng=np.random.default_rng(41);count=0
    for _ in range(200):
        tri=rng.uniform(-.07,.07,(12,3,3));pr=slab_projection(tri,-.012,.012,-.05,.015)
        for u in (.012,.021,.034,.04):
            expect=bool(np.any((pr[:,0]<=u+.012)&(pr[:,1]>=u)))
            got=v1.tri_box_hit(tri,[u,-.012,-.05],[u+.012,.012,.015])
            assert expect==got,(pr,u,expect,got)
            count+=1
    # Interior opposed pad support: two planar faces at asymmetric x.
    t=np.array([[[-.02,-.008,-.02],[-.02,-.008,.01],[-.02,.008,.01]],
                [[.03,-.008,-.02],[.03,.008,.01],[.03,-.008,.01]]])
    # First face has outward -x normal, second +x.
    from types import SimpleNamespace
    cfg=dict(v1.DEFAULT)
    result,reason=pad_support_recenter(t,np.eye(3),np.zeros(3),cfg,SimpleNamespace(min_extra=.001))
    assert result is not None,reason
    np.testing.assert_allclose(result[0],[.005,0,0],atol=1e-10)
    np.testing.assert_allclose(result[1],.05,atol=1e-10)
    # Sweep clearance dominance at random orientations under proxy.
    n=v1.fibonacci(512);bb=vertices(boxes_at(.03,.020,c),np.eye(3),np.zeros(3));ff=vertices(boxes_at(.03,.04,c),np.eye(3),np.zeros(3))
    assert np.all((n@bb.T).min(1)>=(n@ff.T).min(1)-1e-10)
    print('V2 SELFTEST PASS',device,'SAT comparisons',count,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,default=Path('.'));p.add_argument('--manifest',type=Path,default=Path('assets/gomp_manifest.json'));p.add_argument('--asset-root',type=Path);p.add_argument('--local-manifest',type=Path,default=Path('assets/gomp_manifest_local_ycb.json'));p.add_argument('--pad-recenter',action='store_true',help='enable second geometry proposal family after normal ray failure');p.add_argument('--out',type=Path,default=Path('outputs/conflict_protocol_v2'));p.add_argument('--split',choices=['seen','unseen','all'],default='seen');p.add_argument('--ids',nargs='+');p.add_argument('--rays',type=int,default=512);p.add_argument('--rolls',type=int,default=12);p.add_argument('--trials',type=int,default=2048);p.add_argument('--grasps',type=int,default=256);p.add_argument('--directions',type=int,default=2048);p.add_argument('--dedup-m',type=float,default=.004);p.add_argument('--seed',type=int,default=17);p.add_argument('--min-extra',type=float,default=.001,help='minimum extra approach clearance per jaw beyond contact_gap');p.add_argument('--guard',type=float,default=1e-5);p.add_argument('--contact-depths',type=float,nargs='+',default=[-.008,.004,.012]);p.add_argument('--device',default='cuda:0');p.add_argument('--gripper-json',type=Path);p.add_argument('--state-glob',action='append',default=[]);p.add_argument('--quat-order',choices=['wxyz','xyzw']);p.add_argument('--selftest',action='store_true');a=p.parse_args();device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    if a.selftest:selftest(device);return
    if min(a.rays,a.rolls,a.trials,a.grasps,a.directions)<1 or a.min_extra<0 or a.guard<=0 or a.dedup_m<=0:raise ValueError('Invalid parameters')
    if a.state_glob and not a.quat_order:raise ValueError('--quat-order required with --state-glob; verify source convention first')
    sys.path.insert(0,str((a.project/'scripts').resolve()));c=dict(v1.DEFAULT)
    try:
        from pxr import Usd,UsdGeom,UsdPhysics
    except ModuleNotFoundError as exc:
        raise RuntimeError('USD unavailable: use PYTHONPATH=$HOME/.cache/ral_usd_core:$PYTHONPATH') from exc
    if a.gripper_json:
        cfg=json.loads(a.gripper_json.read_text())
        if set(cfg)-set(c):raise ValueError('Unknown gripper fields')
        c.update(cfg)
    if not all(c['finger_z_min']<x<c['finger_z_max'] for x in a.contact_depths):raise ValueError('Contact depths outside proxy fingers')
    if not (0<c['min_width']<c['max_open'] and c['finger_z_min']<c['finger_z_max'] and c['palm_z_min']<c['palm_z_max'] and all(c[k]>0 for k in ['finger_thickness','finger_half_width','palm_half_x','palm_half_y','approach','contact_gap','clearance'])):raise ValueError('Invalid gripper')
    rows=json.loads(a.manifest.read_text())['objects'];ids=[r['object_id'] for r in rows]
    overrides=json.loads(a.local_manifest.read_text())['objects'] if a.local_manifest.is_file() else []
    if len(set(ids))!=86 or sum(r['official_split']=='seen' for r in rows)!=66 or sum(r['official_split']=='unseen' for r in rows)!=20:raise ValueError('Expected original 66/20 asset manifest')
    if a.ids and set(a.ids)-set(ids):raise ValueError('Unknown IDs')
    rows=[r for r in rows if (a.split=='all' or r['official_split']==a.split) and (not a.ids or r['object_id'] in a.ids)]
    if not rows:raise ValueError('No objects')
    a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.iterdir()):raise RuntimeError('Output exists; use a fresh directory')
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()};config.update(gripper=c,torch_version=torch.__version__,gpu=torch.cuda.get_device_name(device) if device.type=='cuda' else None,manifest_sha256=v1.hashfile(a.manifest),warning='Finite candidates, proxy jaws, surface collision; no physical success or stability claims.')
    config['local_manifest_sha256']=v1.hashfile(a.local_manifest) if a.local_manifest.is_file() else None
    v1.write_json(a.out/'run_config.json',config);a.local_overrides={r['object_id']:r for r in overrides};history=read_states(a) if a.state_glob else {};results=[]
    print('DEVICE',device,config['gpu'],'objects',len(rows),'calibrated',c['calibrated'],flush=True)
    for j,row in enumerate(rows):
        oid=row['object_id'];print(f'[{j+1}/{len(rows)}] {oid}',flush=True)
        try:rec=audit(row,a,c,device,history)
        except Exception as e:
            traceback.print_exc();rec=dict(object_id=oid,status='ERROR',error=str(e));dst=a.out/oid;dst.mkdir(exist_ok=True);v1.write_json(dst/'meta.json',rec)
        results.append(rec);v1.csv_write(a.out/'summary.csv',[{k:v for k,v in r.items() if not isinstance(v,(dict,list))} for r in results]);v1.write_json(a.out/'summary.json',results)
        print({k:rec.get(k) for k in ('status','proposals_checked','retained','fixed_retained','adaptive_only_retained','sphere_fixed_clear_fraction','sphere_adaptive_clear_fraction','hull_adaptive_clear_fraction','analytic_sat_rejections','rejection_counts','family_counts','error')},flush=True)
    print('DONE',a.out,flush=True)
    if any(r['status']=='ERROR' for r in results):sys.exit(2)
if __name__=='__main__':main()
