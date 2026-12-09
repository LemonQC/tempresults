#!/usr/bin/env python3
"""SR5 V10: local geometric grasp audit, not a policy or baseline.

Reuse the V9 SR5 control, IK and strict two-finger success test. Compare
whole-object mesh projection with local finger-footprint proposals; diagnose
contact loss. No scene/model files are modified. Native MuJoCo simulation only.
"""
import argparse
from collections import Counter
from pathlib import Path
import json
import traceback
import numpy as np
import mujoco as mj
from ral_sr5_v9_grasp_audit import Audit, dump, serial

SCENES = [f"scenes/m3_seen_{i:03d}.xml" for i in (0,5,6,7,8,11)]
SIGNS = np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])

def corners(m, g):
    a = m.geom_aabb[g]
    return a[:3] + SIGNS*a[3:]

def transform(d, g, pts):
    return pts @ d.geom_xmat[g].reshape(3,3).T + d.geom_xpos[g]

def surface(m,g):
    """Mesh vertices are already compiled into the geom's local frame.
    Extra barycentric samples approximate local occupancy, not contact labels."""
    typ = int(m.geom_type[g])
    if typ != int(mj.mjtGeom.mjGEOM_MESH):
        p = corners(m,g)
        if typ == int(mj.mjtGeom.mjGEOM_BOX):
            a = m.geom_aabb[g]
            uv = np.linspace(-1,1,25)
            u,v = np.meshgrid(uv,uv)
            patches = []
            for k in range(3):
                other = [j for j in range(3) if j != k]
                for s in (-1,1):
                    q = np.empty((u.size,3)); q[:,k]=s
                    q[:,other[0]]=u.ravel(); q[:,other[1]]=v.ravel()
                    patches.append(a[:3]+q*a[3:])
            return p,np.concatenate(patches),"box_exact"
        return p,None,"aabb_fallback_no_local"
    mid = int(m.geom_dataid[g])
    if mid < 0: raise RuntimeError("mesh without data id")
    va,vn = int(m.mesh_vertadr[mid]),int(m.mesh_vertnum[mid])
    fa,fn = int(m.mesh_faceadr[mid]),int(m.mesh_facenum[mid])
    v = np.asarray(m.mesh_vert[va:va+vn],dtype=float).copy()
    f = np.asarray(m.mesh_face[fa:fa+fn],dtype=int)
    if not len(v) or not len(f) or f.min()<0 or f.max()>=len(v):
        raise RuntimeError("invalid compiled mesh indices")
    tri = v[f]
    # Deterministic samples on every triangle; very large triangles remain
    # approximate. Do not interpret local span as a certified collision test.
    parts=[v]
    for i in range(7):
        for j in range(7-i):
            k=6-i-j
            parts.append((i*tri[:,0]+j*tri[:,1]+k*tri[:,2])/6.)
    return v,np.concatenate(parts),"mesh_vertices_and_sampled_faces"

class LocalAudit(Audit):
    def __init__(self,scene,args):
        super().__init__(scene,args)
        self.vertices,self.samples,self.geometry_source=surface(self.m,self.tg)
        R=self.d.site_xmat[self.site].reshape(3,3) @ self.local
        mid=self.d.geom_xpos[self.f].mean(0)
        pad=np.concatenate([transform(self.d,int(g),corners(self.m,int(g))) for g in self.f])
        pad=(pad-mid)@R
        self.pad_y=(float(pad[:,1].min()),float(pad[:,1].max()))
        # Approach axis points downward for the proposed top grasps.
        self.pad_z=(float(-pad[:,2].max()),float(-pad[:,2].min()))
        if self.pad_y[1]-self.pad_y[0]<.002 or self.pad_z[1]-self.pad_z[0]<.002:
            raise RuntimeError("degenerate finger footprint")
        self.active_diag=None
        self.stage=None
        self.mode="step"

    def proposals(self,yaw):
        axis=np.array([np.cos(yaw),np.sin(yaw),0.])
        down=np.array([0.,0.,-1.])
        trans=np.cross(down,axis)
        frame=np.column_stack((axis,trans,down))
        R=frame@self.local.T
        vv=transform(self.d,self.tg,self.vertices)
        bb=self.bounds()
        u=vv@axis; v=vv@trans
        lo,hi=vv[:,2].min(),vv[:,2].max()
        z0=hi-min(.018,(hi-lo)*.35)
        box_width=float(np.ptp(bb@axis)); mesh_width=float(np.ptp(u))
        report=dict(yaw_deg=float(np.degrees(yaw)),geometry_source=self.geometry_source,
                    bbox_width_m=box_width,whole_projection_width_m=mesh_width,
                    pad_y_m=self.pad_y,pad_z_m=self.pad_z,object_height_m=float(hi-lo))
        # Matched positive/negative controls use the original V9 proposal.
        bmin,bmax=bb.min(0),bb.max(0)
        center=(bmin+bmax)/2
        center[2]=bmax[2]-min(.018,(bmax[2]-bmin[2])*.35)
        candidates=[]
        if box_width<=.076:
            candidates.append(dict(kind="legacy",center=center,R=R,width_m=box_width))
        if mesh_width<=.076:
            center2=((u.min()+u.max())/2)*axis+((v.min()+v.max())/2)*trans
            center2[2]=z0
            candidates.append(dict(kind="whole_mesh",center=center2,R=R,width_m=mesh_width))
        local=[]
        if self.samples is not None:
            ss=transform(self.d,self.tg,self.samples)
            su,sv,sz=ss@axis,ss@trans,ss[:,2]
            vm=(v.min()+v.max())/2; span=np.ptp(v)
            for dz in (0.,-.012,.012,-.024):
                z=z0+dz
                for frac in (0.,-.25,.25):
                    y=vm+frac*span
                    use=((sv>=y+self.pad_y[0])&(sv<=y+self.pad_y[1])&
                         (sz>=z+self.pad_z[0])&(sz<=z+self.pad_z[1]))
                    if use.sum()<8: continue
                    uu=su[use]; w=float(np.ptp(uu))
                    if not .008<=w<=.076: continue
                    # Reject targets whose finger footprint reaches below
                    # the resting object's lowest point by more than 3 mm.
                    if z+self.pad_z[0]<lo-.003: continue
                    c=((uu.min()+uu.max())/2)*axis+y*trans
                    c[2]=z
                    local.append(dict(kind="local",center=c,R=R,width_m=w,
                                      depth_offset_m=dz,transverse_fraction=frac,
                                      surface_sample_count=int(use.sum())))
        report["local_candidates_before_cap"]=len(local)
        # Avoid identical motions; preserve the legacy control first.
        unique=[]
        for c in candidates+local:
            if any(np.linalg.norm(c["center"]-x["center"])<.003 for x in unique): continue
            if c["kind"]=="local" and sum(x["kind"]=="local" for x in unique)>=self.args.local_per_yaw: continue
            unique.append(c)
        report["selected_candidates"]=len(unique)
        return report,unique

    def ctrl(self,q,jaw):
        if self.stage=="close" and self.mode=="ramp":
            f=np.clip((self.d.time-self.close_t)/self.args.close_ramp_s,0.,1.)
            jaw=self.close_start*(1.-f)+jaw*f
        return super().ctrl(q,jaw)

    def contacts(self,d):
        result=super().contacts(d)
        # The V9 executor invokes contacts once per physics step. Avoid
        # counting duplicate stage-end queries as extra physics samples.
        a=self.active_diag
        if a is not None and self.stage is not None and self.last_t!=float(d.time):
            self.last_t=float(d.time)
            rec=a.setdefault(self.stage,dict(samples=0,bilateral_steps=0,
                object_table_steps=0,min_object_table_dist_m=None,
                min_object_z_m=None,max_object_z_m=None,max_bilateral_run_s=0.,
                first_bilateral_s=None,last_bilateral_s=None))
            rec["samples"]+=1
            z=float(d.xpos[self.obj,2])
            rec["min_object_z_m"]=z if rec["min_object_z_m"] is None else min(z,rec["min_object_z_m"])
            rec["max_object_z_m"]=z if rec["max_object_z_m"] is None else max(z,rec["max_object_z_m"])
            distances=[float(c.dist) for c in d.contact
                       if {int(c.geom1),int(c.geom2)}=={self.tg,self.table}]
            if distances:
                rec["object_table_steps"]+=1
                md=min(distances)
                prev=rec["min_object_table_dist_m"]
                rec["min_object_table_dist_m"]=md if prev is None else min(md,prev)
            if result[0]:
                rec["bilateral_steps"]+=1
                self.brun+=1
                rec["max_bilateral_run_s"]=max(rec["max_bilateral_run_s"],self.brun*self.dt)
                if rec["first_bilateral_s"] is None: rec["first_bilateral_s"]=float(d.time)
                rec["last_bilateral_s"]=float(d.time)
            else: self.brun=0
        return result

    def move(self,stage,q,jaw,seconds,trace,stats,abort_table=True):
        self.stage=stage; self.last_t=None; self.brun=0
        if stage=="close":
            self.close_t=float(self.d.time)
            self.close_start=self.d.qpos[self.jq].copy()
        result=super().move(stage,q,jaw,seconds,trace,stats,abort_table)
        self.stage=None
        return result

    def fresh(self):
        self.active_diag=None
        self.reset()
        trace=[]
        stats=dict(start_z=float(self.d.xpos[self.obj,2]),peak_lift_m=0.,
            bilateral_steps=0,any_finger_steps=0,palm_only_or_one_finger_steps=0,
            table_contact_steps=0,other_pairs=set(),hold_run=0,max_hold_run=0,
            stage_tracking_rad={})
        reason=self.move("settle",self.home,.04,2.,trace,stats)
        stats["start_z"]=float(self.d.xpos[self.obj,2])
        stats["peak_lift_m"]=0.
        return reason,trace,stats

    def run_candidate(self,c,report,mode):
        self.mode=mode
        reason,trace,stats=self.fresh()
        self.active_diag={}
        rec=dict(proposal={k:v for k,v in c.items() if k!="R"},
                 geometry=report,close_mode=mode,servo_profile=self.profile,ik={},trace=trace)
        def done(reason):
            rec.update(status=reason,success=reason=="PHYSICAL_GRASP_SUCCESS",
                **{k:v for k,v in stats.items() if k!="other_pairs"},
                other_pairs=sorted(stats["other_pairs"]),
                final_lift_m=float(self.d.xpos[self.obj,2]-stats["start_z"]),
                contact_diagnostics=self.active_diag,
                final_jaw_q=self.d.qpos[self.jq].copy())
            self.active_diag=None
            return rec
        if reason: return done(reason)
        R=c["R"]; target=c["center"]-R@self.offset
        goals=[("pregrasp",target+[0,0,.10]),("approach",target),("lift",target+[0,0,.10])]
        q=self.home.copy(); sols={}
        for name,p in goals:
            q,pe,re,ok=self.ik(p,R,q)
            rec["ik"][name]=dict(position_error_m=pe,rotation_error_rad=re,accepted=ok)
            if not ok: return done("IK_FAILED_"+name.upper())
            sols[name]=q.copy()
        stages=[("pregrasp",.04,2.5),("approach",.04,1.5),("close",0.,1.0),
                ("lift",0.,2.),("hold",0.,1.)]
        for name,jaw,sec in stages:
            q=sols["approach" if name=="close" else "lift" if name=="hold" else name]
            reason=self.move(name,q,jaw,sec,trace,stats)
            if reason: return done(reason)
            if name=="close" and not self.contacts(self.d)[0]:
                close=self.active_diag.get("close",{})
                if close.get("min_object_z_m",stats["start_z"])<stats["start_z"]-.06:
                    return done("OBJECT_CENTER_DROP_DURING_CLOSE")
                if close.get("bilateral_steps",0)>0:
                    return done("TRANSIENT_BILATERAL_CONTACT_LOST")
                return done("NO_SIMULTANEOUS_FINGER_CONTACT")
        if (stats["max_hold_run"]*self.dt>=.5 and
                self.d.xpos[self.obj,2]-stats["start_z"]>=.06 and self.contacts(self.d)[0]):
            return done("PHYSICAL_GRASP_SUCCESS")
        return done("LIFT_OR_HOLD_FAILED")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenes",nargs="+",default=SCENES)
    p.add_argument("--out",default="outputs/sr5_v10_local_grasp")
    p.add_argument("--yaw-count",type=int,default=12)
    p.add_argument("--local-per-yaw",type=int,default=2)
    p.add_argument("--close-mode",choices=["step","ramp","both"],default="step")
    p.add_argument("--close-ramp-s",type=float,default=.6)
    p.add_argument("--servo-profile",choices=["retuned","original"],default="retuned")
    args=p.parse_args()
    if not 1<=args.yaw_count<=36 or not 0<=args.local_per_yaw<=12 or not 0<args.close_ramp_s<1:
        p.error("invalid yaw-count, local-per-yaw or close-ramp-s")
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    rows=[]; proposals=[]; errors=[]
    modes=["step","ramp"] if args.close_mode=="both" else [args.close_mode]
    for path in map(Path,args.scenes):
        try:
            a=LocalAudit(path,args)
            for k,yaw in enumerate(np.linspace(0,np.pi,args.yaw_count,endpoint=False)):
                a.mode="step"
                reason,_,_=a.fresh()
                if reason: raise RuntimeError("settle failed: "+reason)
                report,cs=a.proposals(yaw)
                report.update(scene=str(path),yaw_index=k)
                proposals.append(report)
                print("V10_PROPOSALS",json.dumps(report,default=serial),flush=True)
                for j,c in enumerate(cs):
                    for mode in modes:
                        r=a.run_candidate(c,report,mode)
                        r.update(scene=str(path),yaw_index=k,candidate_index=j)
                        fn=out/f"{path.stem}_y{k:02d}_c{j:02d}_{mode}.json"
                        dump(fn,r)
                        row={key:v for key,v in r.items() if key!="trace"}
                        row["trace_file"]=str(fn); rows.append(row)
                        print("V10_TRIAL",json.dumps(row,default=serial),flush=True)
        except Exception as e:
            errors.append(dict(scene=str(path),error=str(e))); traceback.print_exc()
    summary=dict(protocol="local_geometry_oracle_diagnostic_not_baseline",
        mujoco=mj.__version__,config=vars(args),proposal_yaws=len(proposals),
        bbox_rejected_yaws=sum(r["bbox_width_m"]>.076 for r in proposals),
        whole_projection_rejected_yaws=sum(r["whole_projection_width_m"]>.076 for r in proposals),
        yaws_with_local_proposals=sum(r["local_candidates_before_cap"]>0 for r in proposals),
        executed=len(rows),successes=sum(r["success"] for r in rows),
        statuses=dict(Counter(r["status"] for r in rows)),errors=errors,
        proposal_records=proposals,trials=rows)
    dump(out/"summary.json",summary)
    print("V10_SUMMARY",json.dumps({k:v for k,v in summary.items() if k not in ("proposal_records","trials")}),flush=True)
    return int(bool(errors))

if __name__=="__main__":
    raise SystemExit(main())
