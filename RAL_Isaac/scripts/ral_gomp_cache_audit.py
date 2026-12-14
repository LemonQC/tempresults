#!/usr/bin/env python3
"""Read-only audit of trusted GOMP pre_computed_*.pkl files.
No grasp generation, robot, Isaac Sim, or claim of physical graspability.
Only load official trusted pickle files; deserialization can execute code.
"""
import argparse
import csv
import json
import math
import pickle
import re
from pathlib import Path
import numpy as np

def fibonacci(n):
    z=1-2*(np.arange(n)+.5)/n
    t=np.arange(n)*math.pi*(3-math.sqrt(5))
    r=np.sqrt(1-z*z)
    return np.column_stack((r*np.cos(t),r*np.sin(t),z))

def rz(a):
    c,s=np.cos(a),np.sin(a)
    return np.array([[c,-s,0],[s,c,0],[0,0,1.]])

def audit_one(H,sphere):
    H=np.asarray(H,dtype=np.float64)
    finite=np.isfinite(H).all(axis=(1,2))
    R=H[:,:3,:3]
    with np.errstate(invalid='ignore',over='ignore'):
        ortho=np.linalg.norm(R.transpose(0,2,1)@R-np.eye(3),axis=(1,2))
        det=np.linalg.det(R)
    valid=finite&(ortho<1e-3)&(abs(det-1)<1e-3)&(np.max(abs(H[:,3,:]-[0,0,0,1]),axis=1)<1e-5)
    R=R[valid];H=H[valid]
    result={'raw_count':int(len(valid)),'valid_transform_count':int(valid.sum()),'invalid_transform_count':int((~valid).sum())}
    if not len(R):return result,None
    u=R[:,:,2].copy();u/=np.linalg.norm(u,axis=1,keepdims=True)
    sim=u@sphere.T
    angular=np.degrees(np.arccos(np.clip(sim.max(axis=0),-1,1)))
    result.update(occupied_direction_bins=int(len(np.unique(sim.argmax(axis=1)))),sphere_bins=len(sphere),
        sphere_coverage_within_15deg=float(np.mean(angular<=15)),sphere_coverage_within_30deg=float(np.mean(angular<=30)),
        approximate_max_direction_gap_deg=float(angular.max()),
        max_abs_grasp_translation_mm=float(np.linalg.norm(H[:,:3,3],axis=1).max()*1000))
    rx=np.diag([1.,-1.,-1.]);RR=rx@R.transpose(0,2,1)
    mirrored=rx@(R@rz(np.pi)).transpose(0,2,1)
    RR=np.concatenate([RR,mirrored],axis=0)
    reference_base=RR[:len(R)]
    for deg in (30,60,90,180):
        pert=rz(np.radians(deg))@reference_base
        cos=(np.einsum('aij,bij->ab',pert,RR)-1)/2
        near=np.degrees(np.arccos(np.clip(cos.max(axis=1),-1,1)))
        result[f'yaw_{deg}_nearest_reference_rotation_median_deg']=float(np.median(near))
        result[f'yaw_{deg}_nearest_reference_rotation_p90_deg']=float(np.percentile(near,90))
    return result,u

def load_cache(path):
    with path.open('rb') as f:H=pickle.load(f)
    if hasattr(H,'detach'):H=H.detach().cpu().numpy()
    H=np.asarray(H)
    if H.ndim!=4 or H.shape[-2:]!=(4,4) or H.shape[0]==0 or H.shape[1]==0:
        raise ValueError(f'Expected (N,G,4,4); got {H.shape}')
    return H

def run(path,out,bins):
    H=load_cache(path);sphere=fibonacci(bins)
    out.mkdir(parents=True,exist_ok=True)
    records=[];examples=[]
    for i,h in enumerate(H):
        stats,u=audit_one(h,sphere);records.append({'env_index':i,**stats})
        if i<12 and u is not None:examples.append((i,u))
    fields=sorted(set().union(*(r.keys() for r in records)))
    with (out/'per_environment.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['env_index']+[k for k in fields if k!='env_index']);w.writeheader();w.writerows(records)
    aggr={}
    for k in fields:
        if k=='env_index':continue
        a=np.asarray([r[k] for r in records if k in r],float)
        if len(a):aggr[k]={'min':float(a.min()),'median':float(np.median(a)),'max':float(a.max()),'mean':float(a.mean())}
    m=re.search(r'pre_computed_(\d+)grasps_(\d+)envs',path.name)
    report={'source_file':path.name,'actual_shape':list(H.shape),'configured_grasps_from_filename':int(m[1]) if m else None,
        'configured_envs_from_filename':int(m[2]) if m else None,'sphere_bins':bins,'summary':aggr,
        'notes':['Direction coverage measures sampled approach orientations only; not physical grasp feasibility.',
                 'Yaw diagnostic reports nearest reference rotation discrepancy with finger symmetry, not the exact GOMP keypoint reward.',
                 'Environment indices are not assigned object IDs: verify original scale cache and spawning order before mapping.',
                 'No table collision, stability, IK, closure, or lift verification.']}
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    if examples:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axs=plt.subplots(3,4,figsize=(13,9),subplot_kw={'projection':'mollweide'})
        for ax in axs.flat:ax.set_axis_off()
        for ax,(i,u) in zip(axs.flat,examples):
            ax.set_axis_on();ax.grid(True,alpha=.3);ax.scatter(np.arctan2(u[:,1],u[:,0]),np.arcsin(np.clip(u[:,2],-1,1)),s=7,alpha=.7)
            ax.set_title(f'Environment {i} | {len(u)} matrices',fontsize=9);ax.set_xticklabels([]);ax.set_yticklabels([])
        fig.suptitle('Cached grasp approach directions (object frame, +Z of gripper)');fig.tight_layout();fig.savefig(out/'directions.png',dpi=150);plt.close(fig)
    print(json.dumps({'source_file':path.name,'actual_shape':list(H.shape),'summary':str(out/'summary.json')},indent=2),flush=True)
    return report

def self_test():
    H=np.repeat(np.eye(4)[None],2,axis=0);H[1,:3,:3]=rz(np.pi)
    r,u=audit_one(H,fibonacci(512));assert r['valid_transform_count']==2 and r['occupied_direction_bins']==1
    assert abs(r['yaw_90_nearest_reference_rotation_median_deg']-90)<1e-6
    assert r['yaw_180_nearest_reference_rotation_median_deg']<1e-5
    H[1,0,0]=2;r,_=audit_one(H,fibonacci(512));assert r['invalid_transform_count']==1
    print('SELF_TEST_PASS')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-dir',type=Path,default=Path('assets/grasp_cache'))
    p.add_argument('--cache',type=Path,help='Audit one exact file instead of all published cache files')
    p.add_argument('--out',type=Path,default=Path('cache_audit'))
    p.add_argument('--sphere-bins',type=int,default=512)
    p.add_argument('--trusted-cache',action='store_true',help='Explicitly allow pickle loading from trusted source')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:self_test();return
    if not a.trusted_cache:p.error('Only load trusted official cache files; pass --trusted-cache to confirm.')
    if a.sphere_bins<16:p.error('--sphere-bins must be >= 16')
    files=[a.cache] if a.cache else sorted(a.cache_dir.glob('pre_computed_*.pkl'))
    if not files:p.error('No matching cache files; use --cache or --cache-dir')
    a.out.mkdir(parents=True,exist_ok=True);reports=[];errors=[]
    for f in files:
        try:reports.append(run(f,a.out/f.stem,a.sphere_bins))
        except Exception as exc:
            error={'source_file':f.name,'error':f'{type(exc).__name__}: {exc}'}
            errors.append(error);print(json.dumps(error),flush=True)
    (a.out/'index.json').write_text(json.dumps({'reports':reports,'errors':errors},indent=2,allow_nan=False)+'\n')
    if errors:raise SystemExit(2)

if __name__=='__main__':main()
