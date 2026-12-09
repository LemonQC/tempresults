"""Native MuJoCo CPU backend for V3 GOMP. No Warp/CUDA execution."""
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor
from ral_upstream_env_v4 import JointEnv, Chain

class CPUJointEnv(JointEnv):
    def __init__(self,a,z):
        import mujoco as mj
        self.mj=mj;self.a=a;self.device=torch.device("cpu");self.scene=str(z['scene'].item());self.m=m=mj.MjModel.from_xml_path(self.scene);self.d=d=mj.MjData(m);self.n=a.envs;self.dt=float(m.opt.timestep);self.chunk=10;self.substeps=50
        def idx(k,n):
            i=mj.mj_name2id(m,k,n)
            if i<0:raise ValueError('missing '+n)
            return i
        J=mj.mjtObj.mjOBJ_JOINT;A=mj.mjtObj.mjOBJ_ACTUATOR;G=mj.mjtObj.mjOBJ_GEOM;B=mj.mjtObj.mjOBJ_BODY
        js=np.array([idx(J,f'joint{i}') for i in range(1,7)]);self.qa_np=m.jnt_qposadr[js].copy();self.va_np=m.jnt_dofadr[js].copy();aa=np.array([idx(A,f'joint{i}_position') for i in range(1,7)]);jj=np.array([idx(J,f'ral_{s}_jaw') for s in ('left','right')]);self.jaw_np=m.jnt_qposadr[jj].copy();ja=np.array([idx(A,f'ral_{s}_jaw_position') for s in ('left','right')]);ob=idx(B,'target_object');self.free=int(m.jnt_qposadr[m.body_jntadr[ob]]);self.ov=int(m.jnt_dofadr[m.body_jntadr[ob]]);base=idx(B,'xMateSR5_base');site=idx(mj.mjtObj.mjOBJ_SITE,'tcp');target=idx(G,'target_geom');table=idx(G,'tabletop');fingers=[idx(G,f'ral_{s}_finger_collision_0') for s in ('left','right')]
        from ral_sr5_servo_profile import apply
        self.servo_profile=apply(m,self.va_np,aa,a.servo_profile)
        print('SR5_SERVO_PROFILE',self.scene,self.servo_profile,flush=True)
        if hasattr(mj.mjtEnableBit,'mjENBL_MULTICCD'):m.opt.enableflags|=int(mj.mjtEnableBit.mjENBL_MULTICCD)
        elif hasattr(mj.mjtDisableBit,'mjDSBL_MULTICCD'):m.opt.disableflags&=~int(mj.mjtDisableBit.mjDSBL_MULTICCD)
        for g in fingers:m.geom_priority[g]=max(int(m.geom_priority[g]),int(m.geom_priority[target]),int(m.geom_priority[table]))+1;m.geom_solref[g]=[max(.004,2*self.dt),1.]
        mj.mj_resetDataKeyframe(m,d,idx(mj.mjtObj.mjOBJ_KEY,'home'));mj.mj_forward(m,d);self.home=self.t(d.qpos[self.qa_np].copy());self.ctrl0=self.t(d.ctrl.copy());self.chain=Chain(self.home,d.xanchor[js].copy(),d.xaxis[js].copy(),d.site_xpos[site].copy(),d.site_xmat[site].reshape(3,3).copy(),m.jnt_range[js,0],m.jnt_range[js,1],a.device)
        # Verify analytical Jacobian at home against simulator.
        p,R,j=self.chain.fk(self.home[None]);jp=np.zeros((3,m.nv));jr=jp.copy();mj.mj_jacSite(m,d,jp,jr,site);err=max(float((p[0]-self.t(d.site_xpos[site])).abs().max()),float((j[0]-self.t(np.r_[jp[:,self.va_np],jr[:,self.va_np]])).abs().max()));
        if err>1e-4:raise RuntimeError(f'FK/Jacobian mismatch {err}')
        self.fk_error=err;self.table=self.t(d.geom_xpos[table].copy());self.size=self.t(m.geom_size[table].copy());self.tablez=float(self.table[2]+self.size[2]);self.jkp=self.t(m.actuator_gainprm[ja,0]);self.kp=self.t(m.actuator_gainprm[aa,0]);self.limits=self.t(m.actuator_forcerange[aa]);self.lo=self.t(m.actuator_ctrlrange[aa,0]);self.hi=self.t(m.actuator_ctrlrange[aa,1]);self.qa,self.va,self.aids,self.jaw,self.jaws=[self.t(x,torch.long) for x in (self.qa_np,self.va_np,aa,self.jaw_np,ja)]
        def isrobot(b):
            while b:
                if b==base:return 1
                b=int(m.body_parentid[b])
            return 0
        m.actuator_forcelimited[ja]=1; m.actuator_forcerange[ja,0]=np.maximum(m.actuator_forcerange[ja,0],-8.); m.actuator_forcerange[ja,1]=np.minimum(m.actuator_forcerange[ja,1],8.)
        self.target,self.table_geom,self.fingers=target,table,fingers
        self.palm=idx(G,"ral_gripper_collision_0")
        self.robot=np.asarray([isrobot(int(b)) for b in m.geom_bodyid],dtype=bool)
        self.datas=[mj.MjData(m) for _ in range(self.n)]
        self.Q=torch.zeros(self.n,m.nq);self.V=torch.zeros(self.n,m.nv);self.C=torch.zeros(self.n,m.nu)
        self.bias=torch.zeros(self.n,m.nv);self.force=torch.zeros(self.n,m.nu);self.GX=torch.zeros(self.n,m.ngeom,3)
        self.LEFT=torch.zeros(self.n,dtype=torch.int32);self.RIGHT=torch.zeros_like(self.LEFT);self.BAD=torch.zeros_like(self.LEFT)
        self.REASON=torch.zeros(self.n,6,dtype=torch.int32);self.PAIRS=torch.zeros(self.n,m.ngeom,m.ngeom,dtype=torch.int32);self.RECORD_PAIRS=torch.zeros(1,dtype=torch.int32)
        self.strict={"interaction":0,"strict":1,"official":2}[a.collision_mode]
        self.executor=ThreadPoolExecutor(max_workers=max(1,min(self.n,a.cpu_workers)))
        self.warnids=[int(getattr(mj.mjtWarning,k)) for k in ('mjWARN_BADQPOS','mjWARN_BADQVEL','mjWARN_BADQACC','mjWARN_BADCTRL')]
        for dd in self.datas:
            dd.qpos[:]=d.qpos;dd.ctrl[:]=d.ctrl;mj.mj_forward(m,dd)
        self._sync()
        print('NATIVE_CPU_PHYSICS',dict(mujoco=mj.__version__,worlds=self.n,workers=min(self.n,a.cpu_workers),dt=self.dt),flush=True)
        self.corners=self.t(z['corners']); support=z['support'];
        from scipy.spatial import ConvexHull,QhullError
        try:support=support[ConvexHull(support).vertices]
        except QhullError:pass
        self.support=self.t(support); self.home_state=self.t(d.qpos.copy()); self.jaw_target=torch.full((self.n,1),.04,device=self.device)
        self.initial=self.home_state.expand(self.n,-1).clone()
    def close(self):self.executor.shutdown(wait=True)
    def _sync(self):
        for i,d in enumerate(self.datas):
            for t,x in ((self.Q,d.qpos),(self.V,d.qvel),(self.C,d.ctrl),(self.bias,d.qfrc_bias),(self.force,d.actuator_force),(self.GX,d.geom_xpos)):
                t[i].copy_(torch.from_numpy(np.asarray(x)))
    def reset(self,mask,states):
        self.initial=torch.where(mask[:,None],states,self.initial)
        for i in mask.nonzero().flatten().tolist():
            d=self.datas[i];self.mj.mj_resetData(self.m,d);d.qpos[:]=states[i].numpy();d.qvel[:]=0;d.ctrl[:]=self.ctrl0.numpy();d.ctrl[self.aids.numpy()]=states[i,self.qa].numpy();d.ctrl[self.jaws.numpy()]=.04;self.mj.mj_forward(self.m,d)
        self.jaw_target.masked_fill_(mask[:,None],.04);self.LEFT.masked_fill_(mask,0);self.RIGHT.masked_fill_(mask,0);self.BAD.masked_fill_(mask,0);self._sync()
    def _run(self,i,ref,intervals,allow,record):
        d=self.datas[i];m=self.m; mj=self.mj; reason=np.zeros(6,dtype=np.int32);pairs=set();touch=False;bad=False;nf=False;left=right=False
        aa=self.aids.numpy();va=self.va_np;ja=self.jaws.numpy();kp=self.kp.numpy();lim=self.limits.numpy();lo=self.lo.numpy();hi=self.hi.numpy();jaw=self.jaw_target[i].numpy();hand=set(self.fingers+[self.palm]);target=self.target;table=self.table_geom;deep=self.a.deep_contact_m
        before=[d.warning[k].number for k in self.warnids]
        for _ in range(intervals):
            left=right=False
            d.ctrl[aa]=np.clip(ref+np.clip(d.qfrc_bias[va],lim[:,0],lim[:,1])/kp,lo,hi);d.ctrl[ja]=np.clip(jaw,0,.04)
            for _ in range(self.chunk):
                mj.mj_step(m,d)
                for c in d.contact:
                    u,v=int(c.geom1),int(c.geom2);dist=float(c.dist)
                    if u<0 or v<0 or dist>0 or not (self.robot[u] or self.robot[v]):continue
                    g={u,v};ho=target in g and bool(g&hand);ht=table in g and bool(g&hand)
                    if ho:
                        reason[0]=1;left|=self.fingers[0] in g or self.palm in g;right|=self.fingers[1] in g
                        if dist< -deep:reason[2]=1
                        bad|=not allow or (self.strict==1 and dist<-.004) or (self.strict==0 and dist< -deep)
                    elif ht:
                        reason[1]=1
                        if dist< -deep:reason[3]=1
                        bad|=not allow or self.strict==1 or (self.strict==0 and dist< -deep)
                    elif self.robot[u] and self.robot[v]:
                        reason[5]=1;bad|=not allow or self.strict!=2
                    else:
                        reason[4]=1
                        if record and allow:pairs.add((min(u,v),max(u,v)))
                        bad|=not allow or self.strict!=2
            nf=any(not np.isfinite(x).all() for x in (d.qpos,d.qvel,d.qfrc_bias,d.actuator_force,d.ctrl)) or any(d.warning[k].number>v for k,v in zip(self.warnids,before))
            if nf:break
            touch|=left or right
            if bad:break
        return i,nf,bad,touch,left,right,reason,pairs
    def physics(self,ref,intervals,live,allow=True):
        self.BAD.zero_();self.REASON.zero_();self.LEFT.zero_();self.RIGHT.zero_();nf=torch.zeros_like(live);col=nf.clone();touch=nf.clone();record=bool(self.RECORD_PAIRS.item());r=ref.detach().numpy()
        futures=[self.executor.submit(self._run,i,r[i],intervals,allow,record) for i in live.nonzero().flatten().tolist()]
        for f in futures:
            i,n,b,t,l,rr,reason,pairs=f.result();nf[i]=n;col[i]=b and not n;touch[i]=t and not n;self.BAD[i]=int(b);self.LEFT[i]=int(l);self.RIGHT[i]=int(rr);self.REASON[i]=torch.from_numpy(reason)
            for u,v in pairs:self.PAIRS[i,u,v]=1
        self._sync()
        if nf.any():self.reset(nf,self.initial.clone())
        return nf,col,touch,(self.LEFT>0)&(self.RIGHT>0)&live&~nf&~col
