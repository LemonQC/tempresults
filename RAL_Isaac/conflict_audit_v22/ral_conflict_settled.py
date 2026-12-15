#!/usr/bin/env python3
"""Evaluate existing V2.1 caches on recorded settled Isaac states, not sphere samples.
Read-only historical audit, not physical replay or causal labeling.
No USD import, no candidate regeneration, no PPO.
"""
import argparse, csv, json, math, sys
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from scipy.spatial.transform import Rotation

def read(p):return json.loads(Path(p).read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def table(p,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def get_records(roots,ids,min_seconds):
    found=[];skip=Counter();seen={}
    files=set()
    for root in roots:
        if root.is_file():files.add(root.resolve())
        elif root.is_dir():files.update(p.resolve() for p in root.rglob('states.json'))
        else:skip['missing_root']+=1;print('MISSING_ROOT',root,flush=True)
    for path in sorted(files):
        try:d=read(path)
        except (ValueError,OSError):skip['unreadable_json']+=1;continue
        if not isinstance(d,dict) or not isinstance(d.get('states'),list):skip['not_state_list']+=1;continue
        for r in d['states']:
            if not isinstance(r,dict) or r.get('object_id') not in ids:continue
            sid=r.get('state_id');pose=np.asarray(r.get('pose_local',[]),dtype=float);settle=r.get('settling')
            if not sid or pose.shape!=(7,) or not np.isfinite(pose).all() or abs(np.linalg.norm(pose[3:])-1)>.002:skip['invalid_pose']+=1;continue
            if not isinstance(settle,dict) or not isinstance(settle.get('continuous_seconds'),(float,int)) or not math.isfinite(settle['continuous_seconds']) or settle['continuous_seconds']<min_seconds:skip['no_settling_evidence']+=1;continue
            if not r.get('asset_sha256'):skip['no_asset_hash']+=1;continue
            # Duplicates must agree; contradictory duplicate IDs excluded entirely.
            signature=json.dumps([r['object_id'],r['asset_sha256'],pose.tolist(),r.get('label'),r.get('physical_success'),r.get('parent_state_id')],sort_keys=True)
            if sid in seen:
                if seen[sid][0]!=signature:seen[sid]=(None,None);skip['conflicting_duplicate']+=1
                else:skip['duplicate']+=1
                continue
            seen[sid]=(signature,(r,pose,path))
    for sig,item in seen.values():
        if item is not None:found.append(item)
    return found,dict(skip),len(files)

def margins(n,p,support,v,device,table_z=0.,chunk=128):
    """Both support-normalized and actual-height clearances, in meters."""
    H,V=[torch.as_tensor(x,dtype=torch.float32,device=device) for x in (support,v)]
    best=[];raw=[];ix=[];counts=[];support_gap=[]
    for i in range(0,len(n),chunk):
        N=torch.as_tensor(n[i:i+chunk],dtype=torch.float32,device=device)
        P=torch.as_tensor(p[i:i+chunk,2],dtype=torch.float32,device=device)
        h=(N@H.T).amin(1)
        b=torch.einsum('di,kvi->dkv',N,V).amin(2)
        normalized=b-h[:,None];actual=b+P[:,None]-table_z
        best.append(normalized.cpu().numpy());raw.append(actual.cpu().numpy());support_gap.append((h+P-table_z).cpu().numpy())
    return np.concatenate(best),np.concatenate(raw),np.concatenate(support_gap)

def outcome(r):
    if r.get('physical_success') is True:return 'physical_success'
    # A finite-budget failure is not physical impossibility.
    trials=r.get('trials')
    if isinstance(trials,list) and len(trials):return 'no_success_in_recorded_trials'
    return 'no_verified_trial_outcome'

def audit(oid,items,cache,device,a):
    d=cache/oid;meta=read(d/'meta.json');cfg=read(cache/'run_config.json');eps=float(cfg['gripper']['clearance'])
    hashes={meta.get('asset_sha256'),meta.get('resolved_sha256')}-{None}
    accepted=[];mismatch=0
    for r,p,path in items:
        if r['asset_sha256'] not in hashes:mismatch+=1;continue
        accepted.append((r,p,path))
    if not accepted:return [],dict(object_id=oid,status='NO_MATCHED_SETTLED_RECORDS',hash_mismatch=mismatch)
    with np.load(d/'cache.npz',allow_pickle=False) as z:
        H=z['support_vertices'];V=z['adaptive_sweep_vertices'];F=z['fixed_sweep_vertices'];valid=z['fixed_valid'];T=z['grasp_tcp_object'];width=z['width_m'];op=z['optimal_open_m']
    pose=np.stack([x[1] for x in accepted]);q=pose[:,[4,5,6,3]] # recorded Isaac wxyz -> scipy xyzw
    R=Rotation.from_quat(q).as_matrix();n=R[:,2,:]
    A,raw,gap=margins(n,pose,H,V,device,a.table_z)
    B,Braw,_=margins(n,pose,H,F,device,a.table_z)
    B[:,~valid]=-np.inf;Braw[:,~valid]=-np.inf
    best=A.max(1);fixed=B.max(1);braw=raw.max(1);aid=A.argmax(1)
    rows=[]
    for i,(r,p,path) in enumerate(accepted):
        # USD visual geometry may differ from rigid-body collision support.
        # Check the frame/height consistency instead of silently forcing a fit.
        consistent=abs(float(gap[i]))<=a.support_tolerance
        k=int(aid[i]);wT=np.eye(4);wT[:3,:3]=R[i];wT[:3,3]=p[:3];goal=wT@T[k]
        ok=bool(best[i]>=eps);fok=bool(fixed[i]>=eps) if valid.any() else None
        rows.append(dict(object_id=oid,state_id=r['state_id'],parent_state_id=r.get('parent_state_id',''),label=r.get('label',''),recorded_outcome=outcome(r),physical_success=r.get('physical_success'),source=r.get('source',''),source_file=str(path),asset_sha256=r['asset_sha256'],px_m=float(p[0]),py_m=float(p[1]),pz_m=float(p[2]),qw=float(p[3]),qx=float(p[4]),qy=float(p[5]),qz=float(p[6]),nx=float(n[i,0]),ny=float(n[i,1]),nz=float(n[i,2]),support_gap_mm=float(gap[i]*1000),support_consistent=int(consistent),adaptive_normalized_margin_mm=float(best[i]*1000),adaptive_actual_margin_mm=float(braw[i]*1000),fixed_normalized_margin_mm=float(fixed[i]*1000) if np.isfinite(fixed[i]) else None,adaptive_clear=int(ok),fixed_clear=int(fok) if fok is not None else None,protocol_repair=int(ok and not fok) if fok is not None else None,adaptive_actual_clear=int(braw[i]>=eps),clear_candidate_count=int((A[i]>=eps).sum()),best_candidate=k,best_open_mm=float(op[k]*1000),best_contact_width_mm=float(width[k]*1000),best_tcp_local_json=json.dumps(goal[:3,3].tolist()),best_R_local_json=json.dumps(goal[:3,:3].tolist()),settled_seconds=r['settling']['continuous_seconds']))
    # Outcome summaries restricted to geometrically consistent support-height
    # cases. No claim of statistical independence: repeated states/parents remain.
    good=[r for r in rows if r['support_consistent']];summary=dict(object_id=oid,status='HISTORICAL_AUDIT_ONLY',records=len(rows),hash_mismatch=mismatch,support_consistent=len(good),support_inconsistent=len(rows)-len(good))
    for label in ['all','physical_success','no_success_in_recorded_trials','no_verified_trial_outcome']:
        sub=good if label=='all' else [r for r in good if r['recorded_outcome']==label]
        summary[label+'_n']=len(sub)
        summary[label+'_clear']=sum(r['adaptive_clear'] for r in sub)
        summary[label+'_residual']=sum(not r['adaptive_clear'] for r in sub)
        summary[label+'_actual_clear']=sum(r['adaptive_actual_clear'] for r in sub)
        summary[label+'_protocol_repair']=sum(r['protocol_repair']==1 for r in sub)
    # Observed orientation groups (greedy 2 degree representative bins).
    # This is a descriptive grouping, not a physical state distribution.
    groups=[]
    for r in good:
        v=np.array([r['nx'],r['ny'],r['nz']]);idx=next((j for j,g in enumerate(groups) if v@g['n']>=math.cos(math.radians(a.group_deg))),None)
        if idx is None:idx=len(groups);groups.append(dict(n=v,rows=[]))
        groups[idx]['rows'].append(r);r['orientation_group']=idx
    summary['orientation_groups']=len(groups)
    summary['groups_with_success_and_trial_failure']=sum(any(r['recorded_outcome']=='physical_success' for r in g['rows']) and any(r['recorded_outcome']=='no_success_in_recorded_trials' for r in g['rows']) for g in groups)
    return rows,summary

def selftest(device):
    H=np.array([[-.03,0,0],[.03,0,.01]],np.float32);V=np.array([[[-.02,0,-.01],[.02,0,.01]]],np.float32)
    n=np.array([[0,0,1],[0,0,-1]],float);p=np.array([[0,0,0],[0,0,.01]])
    A,B,g=margins(n,p,H,V,device)
    np.testing.assert_allclose(A[:,0],[-.01,0.],atol=1e-7);np.testing.assert_allclose(g,[0,0],atol=1e-7);np.testing.assert_allclose(A,B,atol=1e-7)
    print('STATE AUDIT SELFTEST PASS',device)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,default=Path('outputs/conflict_protocol_v21'));p.add_argument('--states-root',type=Path,nargs='+',default=[Path('datasets'),Path('outputs')]);p.add_argument('--ids',nargs='+',default=['gomp_seen_001','gomp_seen_002','gomp_seen_005','gomp_seen_011','gomp_seen_048']);p.add_argument('--out',type=Path,default=Path('outputs/conflict_settled_v22'));p.add_argument('--device',default='cuda:0');p.add_argument('--table-z',type=float,default=0.);p.add_argument('--min-settle-seconds',type=float,default=1.);p.add_argument('--support-tolerance',type=float,default=.005);p.add_argument('--group-deg',type=float,default=2.);p.add_argument('--selftest',action='store_true');a=p.parse_args();device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    if a.selftest:selftest(device);return
    if a.min_settle_seconds<0 or a.support_tolerance<=0 or not 0<a.group_deg<=180:raise ValueError('Invalid audit parameters')
    if not (a.cache/'run_config.json').is_file():raise FileNotFoundError(a.cache/'run_config.json')
    a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.iterdir()):raise RuntimeError('Use a new output directory')
    records,skip,nfiles=get_records(a.states_root,set(a.ids),a.min_settle_seconds)
    write(a.out/'inventory.json',dict(files=nfiles,unique_settling_records=len(records),skipped=skip,roots=[str(x) for x in a.states_root],table_z=a.table_z,support_tolerance=a.support_tolerance,min_settle_seconds=a.min_settle_seconds,orientation_group_deg=a.group_deg,cache=str(a.cache),warning='Historical observations only; no proof of causal effects, no proof of ungraspability.'))
    print('STATE_INVENTORY files',nfiles,'records',len(records),'skipped',skip,flush=True);summaries=[];all_rows=[]
    for oid in a.ids:
        items=[x for x in records if x[0]['object_id']==oid]
        if not (a.cache/oid/'cache.npz').is_file():rows=[];summary=dict(object_id=oid,status='MISSING_CACHE',records=len(items))
        elif not items:rows=[];summary=dict(object_id=oid,status='NO_SETTLED_RECORDS')
        else:rows,summary=audit(oid,items,a.cache,device,a)
        summaries.append(summary);all_rows.extend(rows);print(summary,flush=True)
    table(a.out/'states.csv',all_rows);table(a.out/'summary.csv',summaries);write(a.out/'summary.json',summaries)
    print('DONE',a.out,'matched records',len(all_rows),flush=True)
    if not all_rows:sys.exit(3)
if __name__=='__main__':main()
