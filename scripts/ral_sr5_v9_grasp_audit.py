#!/usr/bin/env python3
"""V9 SR5 native MuJoCo physical grasp diagnostic (not a policy or baseline).
Uses privileged scene geometry to propose top grasps. Never edits source/MJCF.
Run from the existing RAL_MuJoCo root. Requires numpy, scipy, mujoco.
"""
import argparse, json, sys, traceback
from pathlib import Path
from collections import Counter
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation


def unit(x):
    n=np.linalg.norm(x)
    if n<1e-8: raise ValueError('degenerate gripper axis')
    return x/n


def serial(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,np.generic): return x.item()
    raise TypeError(type(x).__name__)


def dump(path,x):
    path.write_text(json.dumps(x,indent=2,default=serial,allow_nan=False)+'\n')


class Audit:
    def __init__(self,scene,args):
        self.args=args; self.m=m=mj.MjModel.from_xml_path(str(scene)); self.d=d=mj.MjData(m)
        def idx(kind,name):
            i=mj.mj_name2id(m,kind,name)
            if i<0: raise ValueError('missing SR5 model element: '+name)
            return i
        J,A,B,G,S,K=(getattr(mj.mjtObj,'mjOBJ_'+k) for k in ['JOINT','ACTUATOR','BODY','GEOM','SITE','KEY'])
        self.j=np.array([idx(J,f'joint{i}') for i in range(1,7)])
        self.q=m.jnt_qposadr[self.j]; self.v=m.jnt_dofadr[self.j]
        self.a=np.array([idx(A,f'joint{i}_position') for i in range(1,7)])
        jj=np.array([idx(J,f'ral_{s}_jaw') for s in ('left','right')]); self.jq=m.jnt_qposadr[jj]
        self.ja=np.array([idx(A,f'ral_{s}_jaw_position') for s in ('left','right')])
        self.base=idx(B,'xMateSR5_base'); self.obj=idx(B,'target_object'); self.site=idx(S,'tcp')
        self.tg=idx(G,'target_geom'); self.table=idx(G,'tabletop'); self.f=np.array([idx(G,f'ral_{s}_finger_collision_0') for s in ('left','right')]); self.palm=idx(G,'ral_gripper_collision_0')
        self.key=idx(K,'home'); self.dt=float(m.opt.timestep)
        self.robot=set()
        for g,b in enumerate(m.geom_bodyid):
            while b:
                if b==self.base: self.robot.add(g); break
                b=int(m.body_parentid[b])
        self.profile='original_xml'
        if args.servo_profile=='retuned':
            from ral_sr5_servo_profile import apply
            self.profile=apply(m,self.v,self.a,'retuned')
        # Match the older published SR5 V4 jaw force cap; do not increase it silently.
        m.actuator_forcelimited[self.ja]=1
        m.actuator_forcerange[self.ja,0]=np.maximum(m.actuator_forcerange[self.ja,0],-8.)
        m.actuator_forcerange[self.ja,1]=np.minimum(m.actuator_forcerange[self.ja,1],8.)
        if np.any(m.actuator_gainprm[self.a,0]<=0): raise ValueError('expected positive position actuator gains')
        self.kp=m.actuator_gainprm[self.a,0].copy()
        self.ql=m.jnt_range[self.j,0]+1e-5; self.qh=m.jnt_range[self.j,1]-1e-5
        if not np.all(m.jnt_limited[self.j]): raise ValueError('expected six limited SR5 joints')
        self.reset()
        R=d.site_xmat[self.site].reshape(3,3).copy(); mid=d.geom_xpos[self.f].mean(0)
        self.offset=R.T@(mid-d.site_xpos[self.site]); closing=unit(R.T@(d.geom_xpos[self.f[1]]-d.geom_xpos[self.f[0]]))
        tip=R.T@(mid-d.geom_xpos[self.palm]); approach=unit(tip-closing*np.dot(tip,closing))
        self.local=np.column_stack((closing,unit(np.cross(approach,closing)),approach))

    def reset(self):
        mj.mj_resetDataKeyframe(self.m,self.d,self.key); mj.mj_forward(self.m,self.d)
        self.home=self.d.qpos[self.q].copy(); self.d.ctrl[self.a]=self.home
        self.d.ctrl[self.ja]=.04; mj.mj_forward(self.m,self.d)

    def contacts(self,d):
        actual=set(); other=[]; palm=False; table=False
        for c in d.contact:
            if c.dist>0: continue
            u,v=int(c.geom1),int(c.geom2)
            if u<0 or v<0: continue
            pair={u,v}
            if self.tg in pair:
                actual.update(int(i) for i in self.f if i in pair)
                palm|=self.palm in pair
            if self.table in pair and bool(pair & self.robot): table=True
            if pair & self.robot and not (self.tg in pair and bool(pair & set(self.f))):
                if len(other)<20: other.append([mj.mj_id2name(self.m,mj.mjtObj.mjOBJ_GEOM,i) or str(i) for i in (u,v)])
        return len(actual)==2,len(actual)>0,palm,table,other

    def ctrl(self,q,jaw):
        d,m=self.d,self.m; bias=d.qfrc_bias[self.v].copy(); fr=m.actuator_forcerange[self.a]
        mask=m.actuator_forcelimited[self.a].astype(bool); bias[mask]=np.clip(bias[mask],fr[mask,0],fr[mask,1]); u=q+bias/self.kp
        mask=m.actuator_ctrllimited[self.a].astype(bool); lim=m.actuator_ctrlrange[self.a]; u[mask]=np.clip(u[mask],lim[mask,0],lim[mask,1]); d.ctrl[self.a]=u; d.ctrl[self.ja]=jaw

    def move(self,stage,q,jaw,seconds,trace,stats,abort_table=True):
        d,m=self.d,self.m; q0=d.qpos[self.q].copy(); n=max(1,int(seconds/self.dt)); stride=max(1,round(.05/self.dt)); bilateral_run=0
        for i in range(n):
            s=min(1.,(i+1)/max(1,n*.7)); s=s*s*(3-2*s); ref=q0+s*(q-q0)
            self.ctrl(ref,jaw); mj.mj_step(m,d)
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all(): raise RuntimeError('nonfinite simulation')
            bil,one,palm,table,other=self.contacts(d); bilateral_run=bilateral_run+1 if bil else 0
            stats['bilateral_steps']+=int(bil); stats['palm_only_or_one_finger_steps']+=int(palm and not bil); stats['table_contact_steps']+=int(table); stats['any_finger_steps']+=int(one)
            if other:
                for p in other: stats['other_pairs'].add(tuple(p))
            lift=float(d.xpos[self.obj,2]-stats['start_z']); stats['peak_lift_m']=max(stats['peak_lift_m'],lift)
            if stage=='hold' and bil and lift>=.06: stats['hold_run']+=1; stats['max_hold_run']=max(stats['max_hold_run'],stats['hold_run'])
            elif stage=='hold': stats['hold_run']=0
            if i%stride==0 or i==n-1:
                trace.append(dict(stage=stage,t=float(d.time),q_error_rad=float(np.max(np.abs(d.qpos[self.q]-ref))),jaw_q=d.qpos[self.jq].copy(),jaw_force=d.actuator_force[self.ja].copy(),object_z=float(d.xpos[self.obj,2]),tcp=d.site_xpos[self.site].copy(),bilateral=bil,palm=palm,table=table))
            if abort_table and table: return 'ROBOT_TABLE_CONTACT'
        stats['stage_tracking_rad'][stage]=float(np.max(np.abs(d.qpos[self.q]-q)))
        if stage in ('pregrasp','approach','lift') and stats['stage_tracking_rad'][stage]>.06: return 'TRACKING_FAILED_'+stage.upper()
        return None

    def ik(self,p,R,start):
        m=self.m; d=mj.MjData(m); d.qpos[:]=self.d.qpos; d.qpos[self.q]=start
        jp=np.zeros((3,m.nv)); jr=jp.copy(); best=None
        for _ in range(250):
            mj.mj_forward(m,d); cur=d.site_xmat[self.site].reshape(3,3); ep=p-d.site_xpos[self.site]; er=Rotation.from_matrix(R@cur.T).as_rotvec(); e=np.r_[ep,er]; pe=np.linalg.norm(ep); re=np.linalg.norm(er)
            merit=pe+.1*re
            if best is None or merit<best[0]: best=(merit,d.qpos[self.q].copy(),float(pe),float(re))
            if pe<.003 and re<.05: return d.qpos[self.q].copy(),float(pe),float(re),True
            mj.mj_jacSite(m,d,jp,jr,self.site); J=np.vstack((jp[:,self.v],jr[:,self.v])); w=np.array([1,1,1,.25,.25,.25]); JW=J*w[:,None]; dq=JW.T@np.linalg.solve(JW@JW.T+.02**2*np.eye(6),w*e); d.qpos[self.q]=np.clip(d.qpos[self.q]+np.clip(dq,-.12,.12),self.ql,self.qh)
        return best[1],best[2],best[3],False

    def bounds(self):
        if not hasattr(self.m,'geom_aabb'): raise RuntimeError('MuJoCo model does not expose geom_aabb')
        a=self.m.geom_aabb[self.tg]; c=a[:3]; h=a[3:]; signs=np.array([[x,y,z] for x in [-1,1] for y in [-1,1] for z in [-1,1]])
        local=c+signs*h; R=self.d.geom_xmat[self.tg].reshape(3,3); return local@R.T+self.d.geom_xpos[self.tg]

    def trial(self,yaw):
        self.reset(); trace=[]; stats=dict(start_z=float(self.d.xpos[self.obj,2]),peak_lift_m=0.,bilateral_steps=0,any_finger_steps=0,palm_only_or_one_finger_steps=0,table_contact_steps=0,other_pairs=set(),hold_run=0,max_hold_run=0,stage_tracking_rad={})
        reason=self.move('settle',self.home,.04,2.,trace,stats)
        stats['start_z']=float(self.d.xpos[self.obj,2]); stats['peak_lift_m']=0.
        rec={'yaw_deg':float(np.degrees(yaw)),'servo_profile':self.profile,'ik':{},'trace':trace}
        def done(reason):
            rec.update(status=reason,success=reason=='PHYSICAL_GRASP_SUCCESS',**{k:v for k,v in stats.items() if k!='other_pairs'},other_pairs=sorted(stats['other_pairs']),final_lift_m=float(self.d.xpos[self.obj,2]-stats['start_z']))
            return rec
        if reason:return done(reason)
        pts=self.bounds(); axis=np.array([np.cos(yaw),np.sin(yaw),0.]); down=np.array([0.,0.,-1.]); frame=np.column_stack((axis,np.cross(down,axis),down)); R=frame@self.local.T
        width=float(np.ptp(pts@axis)); rec['conservative_width_m']=width
        if width>.076:return done('BBOX_WIDTH_OVER_LIMIT')
        low,high=pts.min(0),pts.max(0); mid=(low+high)/2; mid[2]=high[2]-min(.018,(high[2]-low[2])*.35); target=mid-R@self.offset
        goals=[('pregrasp',target+[0,0,.10]),('approach',target),('lift',target+[0,0,.10])]; q=self.home.copy(); sols={}
        for name,pos in goals:
            q,pe,re,ok=self.ik(pos,R,q); rec['ik'][name]={'position_error_m':pe,'rotation_error_rad':re,'accepted':ok}
            if not ok:return done('IK_FAILED_'+name.upper())
            sols[name]=q.copy()
        for name,q,jaw,sec in [('pregrasp',sols['pregrasp'],.04,2.5),('approach',sols['approach'],.04,1.5),('close',sols['approach'],0.,1.0),('lift',sols['lift'],0.,2.),('hold',sols['lift'],0.,1.)]:
            reason=self.move(name,q,jaw,sec,trace,stats)
            if reason:return done(reason)
            if name=='close' and not self.contacts(self.d)[0]:return done('NO_SIMULTANEOUS_FINGER_CONTACT')
        if stats['max_hold_run']*self.dt>=.5 and self.d.xpos[self.obj,2]-stats['start_z']>=.06 and self.contacts(self.d)[0]:return done('PHYSICAL_GRASP_SUCCESS')
        return done('LIFT_OR_HOLD_FAILED')


def main():
    p=argparse.ArgumentParser(); p.add_argument('--scenes',nargs='+',default=['scenes/m3_seen_000.xml','scenes/m3_seen_005.xml','scenes/m3_seen_006.xml','scenes/m3_seen_007.xml','scenes/m3_seen_008.xml','scenes/m3_seen_011.xml']); p.add_argument('--out',default='outputs/sr5_v9_grasp_audit'); p.add_argument('--yaw-count',type=int,default=4); p.add_argument('--servo-profile',choices=['retuned','original'],default='retuned'); args=p.parse_args()
    if not 1<=args.yaw_count<=36: p.error('yaw-count must be 1..36')
    sys.path.insert(0,str(Path.cwd()/'scripts'))
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True); rows=[]
    for path in map(Path,args.scenes):
        try:
            a=Audit(path,args)
            for k,yaw in enumerate(np.linspace(0,np.pi,args.yaw_count,endpoint=False)):
                r=a.trial(yaw); tracefile=out/f'{path.stem}_yaw{k:02d}.json'; dump(tracefile,r); brief={key:val for key,val in r.items() if key!='trace'}; brief.update(scene=str(path),trace_file=str(tracefile)); rows.append(brief); print('V9_TRIAL',json.dumps(brief,default=serial),flush=True)
        except Exception as e:
            rows.append(dict(scene=str(path),status='AUDIT_ERROR',success=False,error=str(e))); traceback.print_exc()
    summary=dict(protocol='geometry_oracle_diagnostic_not_baseline',mujoco=mj.__version__,requested_scenes=args.scenes,requested_yaws=args.yaw_count,attempted=sum(x['status']!='AUDIT_ERROR' for x in rows),successes=sum(x['success'] for x in rows),statuses=dict(Counter(x['status'] for x in rows)),trials=rows)
    dump(out/'summary.json',summary); print('V9_SUMMARY',json.dumps({k:v for k,v in summary.items() if k!='trials'}),flush=True)
    return 1 if any(x['status']=='AUDIT_ERROR' for x in rows) else 0

if __name__=='__main__': raise SystemExit(main())
