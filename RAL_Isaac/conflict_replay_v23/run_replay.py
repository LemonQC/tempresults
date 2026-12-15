#!/usr/bin/env python3
"""Prepare and run matched direct-grasp replays from existing V2.1/V2.2 data.
No PPO, no new asset, no candidate regeneration, no change to base controller.
Run with the existing Isaac Python; standalone pxr is not needed here.
"""
import argparse,csv,hashlib,json,math,os,subprocess,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
IDS=['gomp_seen_001','gomp_seen_002','gomp_seen_005','gomp_seen_011','gomp_seen_048']

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def read(p):return json.loads(Path(p).read_text())
def write(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp')
    q.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');q.replace(p)
def table(p,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with open(p,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def truth(x):return str(x).lower() in ('1','true')
def pose_R(p):
    p=np.asarray(p,dtype=float)
    if p.shape!=(7,) or not np.isfinite(p).all() or abs(np.linalg.norm(p[3:])-1)>.002:raise ValueError('Invalid recorded WXYZ pose')
    return p[:3],Rotation.from_quat(p[[4,5,6,3]]).as_matrix()

def candidate_order(T,margin,valid,limit,eps):
    pool=np.flatnonzero(valid&(margin>=eps))
    if not len(pool):return []
    chosen=[int(pool[np.argmax(margin[pool])])]
    # Deterministic diversity: first maximal table clearance, then spread
    # approach directions and TCP positions while staying within the clear set.
    while len(chosen)<min(limit,len(pool)):
        rem=np.array([k for k in pool if k not in chosen],dtype=int)
        if not len(rem):break
        z=T[rem,:3,2];zs=T[chosen,:3,2]
        angle=np.arccos(np.clip(z@zs.T,-1,1))/np.pi
        dp=np.linalg.norm(T[rem,:3,3][:,None,:]-T[chosen,:3,3][None,:,:],axis=2)
        score=(angle+np.minimum(dp/.10,1.)).min(1)+.05*np.clip(margin[rem]/.05,0,1)
        chosen.append(int(rem[np.argmax(score)]))
    return chosen

def get_candidates(z,pose,eps,limit):
    p,R=pose_R(pose);T=z['grasp_tcp_object'];V=z['fixed_sweep_vertices'];valid=z['fixed_valid'].astype(bool);width=z['width_m']
    if not len(T) or V.shape[0]!=len(T) or valid.shape!=(len(T),):raise ValueError('Invalid V2.1 cache')
    margin=(V@R[2,:]).min(1)+p[2]
    chosen=candidate_order(T,margin,valid,limit,eps)
    out=[]
    for rank,k in enumerate(chosen,1):
        q=R@T[k,:3,:3];tcp=R@T[k,:3,3]+p
        if not np.isfinite(q).all() or abs(np.linalg.det(q)-1)>1e-3:raise ValueError('Invalid cached rotation')
        out.append(dict(rank=rank,score=float(margin[k]),score_kind='proxy_clearance_m_not_probability',width_m=float(width[k]),tcp=tcp.tolist(),tcp_local=tcp.tolist(),rotation=q.tolist(),approach=q[:,2].tolist(),finger_clearance_m=float(margin[k]),candidate_id=int(k),proposal_source='v21_fixed_open_cache',conflict_local_tcp=T[k,:3,3].tolist(),conflict_local_rotation=T[k,:3,:3].tolist(),conflict_sweep_vertices=V[k].tolist(),conflict_clearance_m=eps))
    return out,int(np.sum(valid&(margin>=eps))),float(margin[valid].max()) if valid.any() else None

def diversify(records,limit):
    # Avoid treating many repeats from the same parent as independent states.
    # One per orientation group and parent first, then spatial diversity.
    order=sorted(records,key=lambda r:(r['orientation_group'],r['parent_state_id'],r['state_id']))
    chosen=[];parents=set();groups=set()
    for pass_id in range(3):
        for r in order:
            if len(chosen)>=limit:return chosen
            if r in chosen:continue
            if pass_id==0 and (r['orientation_group'] in groups or r['parent_key'] in parents):continue
            if pass_id==1 and r['parent_key'] in parents:continue
            # Do not repeat nearly identical 6D states in this small pilot.
            p,R=pose_R(r['pose_local'])
            if any(np.linalg.norm(p-pose_R(k['pose_local'])[0])<.005 and (Rotation.from_matrix(R.T@pose_R(k['pose_local'])[1]).magnitude()<math.radians(2)) for k in chosen):continue
            chosen.append(r);parents.add(r['parent_key']);groups.add(r['orientation_group'])
    return chosen

def old_control(rec):
    g=rec.get('successful_grasp')
    if not isinstance(g,dict) or not rec.get('physical_success'):return None
    try:
        p=np.asarray(g['tcp_local'],float);R=np.asarray(g['rotation'],float)
        w=float(g['width_m'])
        if p.shape!=(3,) or R.shape!=(3,3) or not np.isfinite(p).all() or not np.isfinite(R).all() or abs(np.linalg.det(R)-1)>.005 or not 0<w<=.081:return None
    except (TypeError,KeyError,ValueError):return None
    return dict(rank=1,score=float(g.get('score',0)),width_m=w,tcp_local=p.tolist(),tcp=p.tolist(),rotation=R.tolist(),approach=R[:,2].tolist(),finger_clearance_m=float(g.get('finger_clearance_m') or 0),proposal_source='recorded_success_exact_tcp')

def resolve_manifest(a,cache,oids,out):
    original=read(a.manifest); local=read(a.local_manifest) if a.local_manifest.is_file() else {}
    overrides={r['object_id']:r for r in local.get('objects',[])}
    cfg=read(cache/'run_config.json')
    if cfg.get('manifest_sha256')!=sha(a.manifest):raise RuntimeError('Frozen manifest changed since V2.1; refuse replay.')
    if abs(float(cfg['gripper']['max_open'])-.08)>1e-6 or abs(float(cfg['gripper']['approach'])-.10)>1e-6:raise RuntimeError('Cache protocol differs from fixed 80mm / 100mm replay.')
    assets={};rows=[]
    for row in original['objects']:
        oid=row['object_id']
        if oid not in oids:continue
        meta=read(cache/oid/'meta.json')
        src=(a.asset_root/row['usd_relpath']).resolve()
        if not src.is_file() or sha(src)!=row['source_sha256'] or meta.get('asset_sha256')!=row['source_sha256']:raise RuntimeError('Original asset hash mismatch: '+oid)
        desired=meta.get('resolved_sha256',row['source_sha256'])
        # Prefer the exact composed file used when V2.1 was run.
        paths=[Path(meta.get('resolved_usd',str(src))),src]
        ov=overrides.get(oid)
        if ov and ov.get('original_source_sha256')==row['source_sha256'] and ov.get('source_sha256')==desired and ov.get('scale')==row['scale']:
            paths.append(Path(ov['usd_path']))
        resolved=next((x.resolve() for x in paths if x.is_file() and sha(x)==desired),None)
        if resolved is None:raise RuntimeError('Missing exact composed cache asset: '+oid)
        new=dict(row,usd_path=str(resolved),source_sha256=desired,original_source_sha256=row['source_sha256'])
        if ov and ov.get('source_sha256')==desired and 'rigid_root_suffix' in ov:new['rigid_root_suffix']=ov['rigid_root_suffix']
        rows.append(new);assets[oid]=dict(row=new,meta=meta,original_sha256=row['source_sha256'])
    # The existing collector only loads the requested object; no --asset-root
    # is passed because that would overwrite the localized resolved path.
    manifest=dict(original,objects=rows,protocol_note='V23 exact V21 resolved assets; no scale or asset substitutions')
    path=out/'replay_manifest.json';write(path,manifest);return path,assets

def asset_identity(recorded,audit_hash,asset,allow_seeds):
    # V22 accepted original or localized hashes for geometry audit. Neither
    # implies that original-wrapper states share the localized physical USD.
    if recorded!=audit_hash:return None
    if recorded==asset['row']['source_sha256']:return 'exact_composed'
    if allow_seeds and recorded==asset['original_sha256']:
        return 'original_wrapper_pose_seed'
    return None

def read_record(path,sid):
    d=read(path)
    for r in d.get('states',[]):
        if r.get('state_id')==sid:return r
    raise KeyError(sid)

def prepare(a):
    a.out.mkdir(parents=True,exist_ok=True)
    plan=a.out/'plan.json'
    if plan.is_file():
        raise RuntimeError('Existing plan: use a new --out, or --run-prepared to resume the same plan.')
    with (a.audit/'states.csv').open(newline='') as f:audits=list(csv.DictReader(f))
    oids=sorted({r['object_id'] for r in audits if r['object_id'] in a.ids})
    if not oids:raise RuntimeError('No selected V2.2 matched states.')
    manifest,assets=resolve_manifest(a,a.cache,oids,a.out)
    contract=read(a.contract);top=contract['table']['position'][2]+contract['table']['half_size'][2]
    if abs(top)>1e-6 or not np.allclose(contract['table']['rotation'],np.eye(3)):raise RuntimeError('Replay assumes original horizontal local table top z=0.')
    eps=max(float(read(a.cache/'run_config.json')['gripper']['clearance']),a.clearance)
    skips=Counter();inventory=[];state_sets=defaultdict(list);seen=set()
    for r in audits:
        oid=r['object_id'];sid=r['state_id']
        if oid not in assets or sid in seen:continue
        seen.add(sid)
        if not truth(r['support_consistent']):skips['support_inconsistent']+=1;continue
        if r['recorded_outcome'] not in ('physical_success','no_success_in_recorded_trials'):
            skips['unknown_trial_outcome']+=1;continue
        if not truth(r['fixed_clear']) or not truth(r['adaptive_actual_clear']):
            skips['no_fixed_proxy_clearance']+=1;continue
        path=Path(r['source_file'])
        if not path.is_absolute():path=(ROOT/path).resolve()
        if not path.is_file():skips['missing_source_file']+=1;continue
        try:old=read_record(path,sid);pose=old['pose_local'];p,R=pose_R(pose)
        except (KeyError,ValueError,OSError):skips['source_record_error']+=1;continue
        current=assets[oid]['row']['source_sha256']
        if old.get('object_id')!=oid or old.get('asset_sha256')!=r.get('asset_sha256'):
            skips['source_audit_identity_changed']+=1;continue
        identity=asset_identity(old.get('asset_sha256'),r.get('asset_sha256'),assets[oid],a.allow_original_pose_seeds)
        if identity is None:
            skips['source_not_exact_composed_hash']+=1
            inventory.append(dict(object_id=oid,state_id=sid,status='HASH_ALIAS_NOT_REPLAYED',recorded_hash=old.get('asset_sha256'),replay_hash=current));continue
        j=np.asarray(old.get('joint_pos',[]),float)
        if j.shape!=(8,) or not np.isfinite(j).all():skips['missing_joint_snapshot']+=1;continue
        if not np.allclose(p,[float(r['px_m']),float(r['py_m']),float(r['pz_m'])],atol=1e-6,rtol=0):skips['source_pose_changed']+=1;continue
        _,audit_R=pose_R([float(r[k]) for k in ('px_m','py_m','pz_m','qw','qx','qy','qz')])
        if not np.allclose(R,audit_R,atol=1e-5,rtol=0):skips['source_rotation_changed']+=1;continue
        group='known_success' if r['recorded_outcome']=='physical_success' else 'historical_failure_proxy_clear'
        exact=identity=='exact_composed'
        if not exact:
            group='fresh_seed_from_positive' if r['recorded_outcome']=='physical_success' else 'fresh_seed_from_trial_failure'
        state_sets[(oid,group)].append(dict(state_id=sid,object_id=oid,group=group,identity_mode=identity,recorded_outcome=r['recorded_outcome'],recorded_asset_sha256=old['asset_sha256'],pose_local=pose,joint_pos=j.tolist(),orientation_group=str(r.get('orientation_group','')),parent_state_id=r.get('parent_state_id',''),parent_key=r.get('parent_state_id') or sid,source_file=str(path),old_control=old_control(old) if exact else None))
    specs=[]
    for oid in oids:
        cases=[]
        with np.load(a.cache/oid/'cache.npz',allow_pickle=False) as z:
            for group,limit in [('known_success',a.controls_per_object),('historical_failure_proxy_clear',a.failures_per_object),('fresh_seed_from_positive',a.controls_per_object),('fresh_seed_from_trial_failure',a.failures_per_object)]:
                eligible=[]
                for r in state_sets[(oid,group)]:
                    cand,count,best=get_candidates(z,r['pose_local'],eps,a.candidates)
                    inventory.append(dict(object_id=oid,state_id=r['state_id'],group=group,identity_mode=r['identity_mode'],recorded_hash=r['recorded_asset_sha256'],replay_hash=assets[oid]['row']['source_sha256'],status='ELIGIBLE' if cand else 'NO_FIXED_ACTUAL_CLEARANCE_AT_MARGIN',clear_candidates=count,best_fixed_margin_m=best))
                    if cand:
                        r=dict(r,cache_candidates=cand)
                        eligible.append(r)
                    else:skips['no_candidate_at_replay_margin']+=1
                for r in diversify(eligible,limit):
                    core={k:v for k,v in r.items() if k not in ('cache_candidates','old_control')}
                    if group=='known_success' and r['old_control'] is not None:
                        cases.append(dict(core,kind='recorded_positive_control',candidates=[r['old_control']]))
                    cases.append(dict(core,kind='v21_fixed_open_cache',candidates=r['cache_candidates']))
        if not cases:continue
        spec=a.out/'specs'/(oid+'.json')
        write(spec,dict(protocol='ral_conflict_cache_replay_v1',object_id=oid,asset_sha256=assets[oid]['row']['source_sha256'],manifest_sha256=sha(manifest),contract_sha256=sha(a.contract),cases=cases))
        specs.append(dict(object_id=oid,spec=str(spec.resolve()),cases=len(cases)))
    table(a.out/'eligibility.csv',inventory)
    result=dict(protocol='ral_conflict_replay_plan_v23',manifest=str(manifest.resolve()),contract=str(a.contract.resolve()),manifest_sha256=sha(manifest),contract_sha256=sha(a.contract),cache=str(a.cache.resolve()),audit=str(a.audit.resolve()),clearance_m=eps,skips=dict(skips),specs=specs,settings=dict(candidates=a.candidates,controls_per_object=a.controls_per_object,failures_per_object=a.failures_per_object,allow_original_pose_seeds=a.allow_original_pose_seeds),selection_counts={oid:{g:len(v) for (o,g),v in state_sets.items() if o==oid} for oid in oids},warning='Exact replay and fresh original-wrapper pose seeds are separate cohorts. Seed historical outcomes are sampling hints only; new physical evidence required. Finite proxy-clear candidates; no ungraspability or causal claims.')
    write(plan,result);print('PREPARED',json.dumps(result),flush=True)
    if not specs:raise RuntimeError('No executable cases; inspect skips and eligibility.csv. For verified original-wrapper pose seeds only, opt in with --allow-original-pose-seeds and a new --out. Unknown hashes remain excluded.')
    return result

def summarize(a,plan):
    report=[];summary=[]
    for item in plan['specs']:
        oid=item['object_id'];d=a.out/'physical'/oid;path=d/'conflict_replay_result.json'
        spec=read(item['spec']);cases=read(path).get('cases',[]) if path.is_file() else []
        by={int(c['case']):c for c in cases}
        for i,expected in enumerate(spec['cases']):
            x=by.get(i);trials=(x or {}).get('trials',[])
            statuses=[t.get('status','UNKNOWN') for t in trials]
            report.append(dict(object_id=oid,case=i,source_state_id=expected['state_id'],group=expected['group'],identity_mode=expected.get('identity_mode','exact_composed'),historical_outcome_sampling_hint=expected['recorded_outcome'],protocol=expected['kind'],result_available=int(x is not None),matched_pose=int(bool(x and x.get('matched_pose'))),planned_candidates=len(expected['candidates']),attempted_candidates=len(trials),physical_success=int(bool(x and x.get('physical_success'))) if x and x.get('matched_pose') else None,trial_statuses=';'.join(statuses)))
        for group in ['known_success','historical_failure_proxy_clear','fresh_seed_from_positive','fresh_seed_from_trial_failure']:
            for protocol in ['recorded_positive_control','v21_fixed_open_cache']:
                q=[r for r in report if r['object_id']==oid and r['group']==group and r['protocol']==protocol]
                if not q:continue
                summary.append(dict(object_id=oid,group=group,protocol=protocol,planned_states=len(q),completed=sum(r['result_available'] for r in q),matched=sum(r['matched_pose'] for r in q),physical_success=sum(r['physical_success']==1 for r in q),attempts=sum(r['attempted_candidates'] for r in q),statuses=dict(Counter(s for r in q for s in r['trial_statuses'].split(';') if s))))
    table(a.out/'replay_cases.csv',report);write(a.out/'summary.json',summary)
    print('REPLAY_SUMMARY',json.dumps(summary),flush=True)
    return report

def run(a,plan):
    if not plan.get('specs'):raise RuntimeError('Empty plan cannot be executed; prepare a new nonempty plan.')
    if sha(plan['manifest'])!=plan['manifest_sha256'] or sha(plan['contract'])!=plan['contract_sha256']:raise RuntimeError('Prepared identity changed')
    if not a.robot_urdf.is_file():raise FileNotFoundError(a.robot_urdf)
    # Standalone usd-core is for the offline audit only. Never load it in Kit.
    env=os.environ.copy();bad=(Path.home()/'.cache/ral_usd_core').resolve()
    env['PYTHONPATH']=os.pathsep.join(x for x in env.get('PYTHONPATH','').split(os.pathsep) if x and Path(x).resolve()!=bad)
    failures=[]
    for item in plan['specs']:
        oid=item['object_id'];dst=a.out/'physical'/oid
        old=dst/'conflict_replay_result.json'
        if old.is_file() and len(read(old).get('cases',[]))==item['cases']:
            print('REUSE_COMPLETE',oid,flush=True);continue
        # Never overwrite partial physics evidence.
        if dst.exists():
            k=1
            while dst.with_name(dst.name+f'_partial_{k}').exists():k+=1
            dst.rename(dst.with_name(dst.name+f'_partial_{k}'))
        dst.mkdir(parents=True)
        cmd=[sys.executable,str(HERE/'ral_isaac_state_collect.py'),'--manifest',plan['manifest'],'--contract',plan['contract'],'--object-id',oid,'--robot-urdf',str(a.robot_urdf.resolve()),'--num-envs','1','--candidate-replay',item['spec'],'--grasp-controller','joint','--robot-dynamics','gomp','--cartesian-plan','--tensor-executor','--top-k',str(a.candidates),'--min-hard-attempts','1','--reverse-per-positive','0','--rounds','1','--archive-mode','key','--headless','--enable_cameras','--device',a.device,'--width','320','--height','240','--exit-on-complete','--out',str(dst.resolve())]
        print('RUN',oid,'cases',item['cases'],flush=True);write(dst/'command.json',cmd)
        with (dst/'console.log').open('w') as f:
            proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,errors='replace')
            for line in proc.stdout:
                f.write(line);f.flush()
                if line.startswith(('CONFLICT_REPLAY','RAL_SR5_FATAL','RAL_BANK_BATCH','Traceback')):print(line,end='',flush=True)
            rc=proc.wait()
        complete=old.is_file() and len(read(old).get('cases',[]))==item['cases']
        if rc!=0 or not complete:failures.append(dict(object_id=oid,exit_code=rc,complete=complete,log=str(dst/'console.log')));print('REPLAY_INCOMPLETE',failures[-1],flush=True)
        summarize(a,plan)
    write(a.out/'run_status.json',dict(failures=failures,completed=not failures))
    if failures:sys.exit(2)

def selftest():
    T=np.repeat(np.eye(4)[None],3,axis=0);T[1,:3,3]=[.05,0,0];T[2,:3,2]=[0,0,-1]
    assert candidate_order(T,np.array([.02,.01,.03]),np.array([1,1,0],bool),2,.001)==[0,1]
    p,R=pose_R([1,2,3,1,0,0,0]);np.testing.assert_allclose(p,[1,2,3]);np.testing.assert_allclose(R,np.eye(3))
    # Unit test only: fixed protocol, no physical scene or data.
    z=dict(grasp_tcp_object=T[:2],fixed_sweep_vertices=np.array([[[0,0,.01],[0,0,.02]],[[0,0,-.01],[0,0,.02]]]),fixed_valid=np.array([True,True]),width_m=np.array([.04,.04]))
    c,n,_=get_candidates(z,[0,0,0,1,0,0,0],.001,2);assert n==1 and c[0]['candidate_id']==0
    asset=dict(row=dict(source_sha256='localized'),original_sha256='original')
    assert asset_identity('localized','localized',asset,False)=='exact_composed'
    assert asset_identity('original','original',asset,False) is None
    assert asset_identity('original','original',asset,True)=='original_wrapper_pose_seed'
    assert asset_identity('other','other',asset,True) is None
    assert asset_identity('original','localized',asset,True) is None
    print('V23 PREPARATION SELFTEST PASS (exact identity and opt-in pose seeds)')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cache',type=Path,default=ROOT/'outputs/conflict_protocol_v21');p.add_argument('--audit',type=Path,default=ROOT/'outputs/conflict_settled_v22');p.add_argument('--out',type=Path,default=ROOT/'outputs/conflict_replay_v23');p.add_argument('--manifest',type=Path,default=ROOT/'assets/gomp_manifest.json');p.add_argument('--local-manifest',type=Path,default=ROOT/'assets/gomp_manifest_local_ycb.json');p.add_argument('--asset-root',type=Path,default=ROOT.parent/'RAL_MuJoCo/data/GOMP_USD');p.add_argument('--contract',type=Path,default=ROOT/'assets/sr5_contract.json');p.add_argument('--robot-urdf',type=Path,default=ROOT.parent/'RAL_MuJoCo/RobotSR5/source/assembled_portable.urdf');p.add_argument('--ids',nargs='+',default=IDS);p.add_argument('--device',default='cuda:0');p.add_argument('--controls-per-object',type=int,default=3);p.add_argument('--failures-per-object',type=int,default=6);p.add_argument('--candidates',type=int,default=3);p.add_argument('--clearance',type=float,default=.003);p.add_argument('--allow-original-pose-seeds',action='store_true',help='Use verified original-wrapper poses as fresh trials on the V21 localized asset, never as exact historical replay');p.add_argument('--prepare-only',action='store_true');p.add_argument('--run-prepared',action='store_true');p.add_argument('--selftest',action='store_true');a=p.parse_args()
    if a.selftest:selftest();return
    if not 1<=a.candidates<=10 or min(a.controls_per_object,a.failures_per_object)<1 or a.clearance<0:raise ValueError('Invalid replay budget')
    a.out=a.out.resolve();a.cache=a.cache.resolve();a.audit=a.audit.resolve()
    plan=read(a.out/'plan.json') if a.run_prepared else prepare(a)
    if a.run_prepared:a.candidates=int(plan['settings']['candidates'])
    if not a.prepare_only:run(a,plan)
if __name__=='__main__':main()
