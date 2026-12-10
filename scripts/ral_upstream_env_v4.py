"""SR5 live joint manipulation + grasp. Based on the validated V4 MJWarp control interface."""
from pathlib import Path
import sys, math
import numpy as np
import torch
from scipy.spatial.transform import Rotation
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from methods.mjwarp_batch.port_kinematics import Chain

def quatmat(q):
    w,x,y,z=(q/q.norm(dim=-1,keepdim=True).clamp_min(1e-8)).unbind(-1)
    return torch.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],-1).reshape(-1,3,3)

class JointEnv:
    def __init__(self,a,z):
        import mujoco as mj, mujoco_warp as mjw, warp as wp
        from methods.mjwarp_batch.upstream_contact_audit_v3 import audit
        self.mj,self.mjw,self.wp=mj,mjw,wp;self.a=a;self.device=torch.device(a.device);self.dev=wp.get_device(a.device);self.scene=str(z['scene'].item());self.m=m=mj.MjModel.from_xml_path(self.scene);self.d=d=mj.MjData(m);self.n=a.envs;self.dt=float(m.opt.timestep);self.chunk=10;self.substeps=50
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
        self.gm=mjw.put_model(m)
        # Older CUDA drivers cannot capture conditional graph nodes (CUDA 12.4+).
        # Keep ordinary graph capture and all native physics settings unchanged.
        conditional_supported=getattr(wp,"is_conditional_graph_supported",None)
        if conditional_supported is None:
            conditional_supported=getattr(wp.context,"is_conditional_graph_supported",None)
        if conditional_supported is not None and not conditional_supported():
            self.gm.opt.graph_conditional=False
            print("RAL_GRAPH_COMPAT graph_conditional=False (driver/toolkit lacks support)",flush=True)
        elif conditional_supported is None:
            # Older Warp releases may not expose a public capability query.
            # Honor explicit compatibility override below.
            pass
        import os
        if os.environ.get("RAL_DISABLE_CONDITIONAL_GRAPH","0")=="1":
            self.gm.opt.graph_conditional=False
            print("RAL_GRAPH_COMPAT graph_conditional=False (explicit override)",flush=True)
        print("RAL_GRAPH_MODE",dict(graph_conditional=bool(self.gm.opt.graph_conditional),outer_graph=not a.no_graph),flush=True)
        # MJWarp 3.5.0.1 nconmax and nccdmax are PER WORLD. Never multiply by nworld here.
        contact_per_world=max(128,int(d.ncon)+1,int(self.gm.nxn_geom_pair_filtered.shape[0])+1)
        self.gd=gd=mjw.put_data(m,d,nworld=self.n,nconmax=contact_per_world,nccdmax=contact_per_world,njmax=512)
        if gd.naconmax!=self.n*contact_per_world or gd.naccdmax!=self.n*contact_per_world:
            raise RuntimeError('unexpected MJWarp capacity semantics')
        print('PHYSICS_CAPACITY',dict(worlds=self.n,contact_per_world=contact_per_world,naconmax=int(gd.naconmax),naccdmax=int(gd.naccdmax),njmax=int(gd.njmax),ccd_iterations=int(self.gm.opt.ccd_iterations)),flush=True)
        self.Q,self.V,self.C,self.bias,self.force=[wp.to_torch(x) for x in (gd.qpos,gd.qvel,gd.ctrl,gd.qfrc_bias,gd.actuator_force)]
        self.NACON,self.NCOLLISION,self.NEFC=[wp.to_torch(x) for x in (gd.nacon,gd.ncollision,gd.nefc)]
        self.OVERFLOW=wp.to_torch(gd.overflow) if hasattr(gd,'overflow') else None
        self.rob=wp.array([isrobot(int(b)) for b in m.geom_bodyid],dtype=int,device=self.dev)
        self.active=wp.zeros(self.n,dtype=int,device=self.dev); self.allow=wp.zeros(1,dtype=int,device=self.dev); self.bad=wp.zeros(self.n,dtype=int,device=self.dev); self.left=wp.zeros(self.n,dtype=int,device=self.dev); self.right=wp.zeros(self.n,dtype=int,device=self.dev)
        self.ACT,self.ALLOW,self.BAD,self.LEFT,self.RIGHT=map(wp.to_torch,(self.active,self.allow,self.bad,self.left,self.right));self.ACT.fill_(1);self.ALLOW.fill_(1)
        self.target,self.table_geom,self.fingers=target,table,fingers
        self.reason=wp.zeros(self.n*6,dtype=int,device=self.dev);self.REASON=wp.to_torch(self.reason).reshape(self.n,6);self.strict={"interaction":0,"strict":1,"official":2}[a.collision_mode]
        self.pairs=wp.zeros(self.n*m.ngeom*m.ngeom,dtype=int,device=self.dev)
        self.record_pairs=wp.zeros(1,dtype=int,device=self.dev)
        self.PAIRS=wp.to_torch(self.pairs).reshape(self.n,m.ngeom,m.ngeom)
        self.RECORD_PAIRS=wp.to_torch(self.record_pairs)
        self.GX=wp.to_torch(gd.geom_xpos)
        if tuple(self.GX.shape)!=(self.n,m.ngeom,3):raise RuntimeError(f'unexpected geom_xpos shape {self.GX.shape}')
        def step():
            mjw.step(self.gm,gd)
            wp.launch(audit,dim=gd.naconmax,inputs=[gd.nacon,gd.contact.geom,gd.contact.worldid,gd.contact.dist,self.rob,self.active,self.allow,self.bad,self.left,self.right,self.reason,self.pairs,self.record_pairs,m.ngeom,target,*fingers,idx(G,"ral_gripper_collision_0"),table,self.strict,float(a.deep_contact_m)],device=self.dev)
        self.step=step;step();wp.synchronize_device(self.dev);self.graph=None
        if not a.no_graph:
            with wp.ScopedCapture(stream=wp.get_stream(self.dev)) as capture:
                for _ in range(self.chunk):step()
            self.graph=capture.graph
        self.corners=self.t(z['corners']); support=z['support'];
        from scipy.spatial import ConvexHull,QhullError
        try:support=support[ConvexHull(support).vertices]
        except QhullError:pass
        self.support=self.t(support); self.home_state=self.t(d.qpos.copy()); self.jaw_target=torch.full((self.n,1),.04,device=self.device)
        self.initial=self.home_state.expand(self.n,-1).clone()
    def t(self,x,dtype=torch.float32):return torch.as_tensor(x,device=self.device,dtype=dtype)
    def finite(self):return torch.isfinite(self.Q).all(1)&torch.isfinite(self.V).all(1)&torch.isfinite(self.bias).all(1)&torch.isfinite(self.force).all(1)&torch.isfinite(self.C).all(1)
    def object_pos(self):return self.Q[:,self.free:self.free+3]
    def geometry(self):
        R=quatmat(self.Q[:,self.free+3:self.free+7]);corn=self.corners@R.transpose(1,2)+self.object_pos()[:,None,:]
        return corn
    def bottom(self):
        R=quatmat(self.Q[:,self.free+3:self.free+7]);return (R[:,2,:]@self.support.T).amin(1)+self.object_pos()[:,2]
    def inside(self):
        # Use full bounding box for XY; bottom may rise during a grasp.
        pts=self.geometry();return ((pts[:,:,:2]-self.table[None,None,:2]).abs()<=self.size[None,None,:2]-.005).all(dim=(1,2))&(self.bottom()>self.tablez-.015)
    def reset(self,mask,states):
        self.initial=torch.where(mask[:,None],states,self.initial)
        self.mjw.reset_data(self.gm,self.gd,reset=self.wp.from_torch(mask.contiguous(),dtype=self.wp.bool))
        self.Q.copy_(torch.where(mask[:,None],states,self.Q));self.V.masked_fill_(mask[:,None],0.)
        ctrl=self.ctrl0.expand(self.n,-1).clone();ctrl[:,self.aids]=states[:,self.qa];ctrl[:,self.jaws]=.04
        self.C.copy_(torch.where(mask[:,None],ctrl,self.C));self.jaw_target.masked_fill_(mask[:,None],.04);self.mjw.forward(self.gm,self.gd)
        self.LEFT.masked_fill_(mask,0);self.RIGHT.masked_fill_(mask,0);self.BAD.masked_fill_(mask,0)
    def physics(self,ref,intervals,live,allow=True):
        live=live.clone();self.BAD.zero_();self.REASON.zero_(); self.ALLOW.fill_(int(allow));nf_total=torch.zeros_like(live);col=torch.zeros_like(live);touch=torch.zeros_like(live)
        for _ in range(intervals):
            self.LEFT.zero_();self.RIGHT.zero_();self.ACT.copy_(live.int());q=self.Q[:,self.qa];target=torch.where(live[:,None],ref,q);b=self.bias[:,self.va].maximum(self.limits[:,0]).minimum(self.limits[:,1]);self.C[:,self.aids]=(target+b/self.kp).maximum(self.lo).minimum(self.hi)
            # Model actuator force range is capped at +/-8N per jaw.
            self.C[:,self.jaws]=torch.where(live[:,None],self.jaw_target,self.Q[:,self.jaw]).clamp(0,.04)
            if self.graph is not None:self.wp.capture_launch(self.graph,stream=self.wp.get_stream(self.dev))
            else:
                for _ in range(self.chunk):self.step()
            nf=~self.finite();cap=(self.NACON.reshape(-1)[0]>=self.gd.naconmax)|(self.NCOLLISION.reshape(-1)[0]>=self.gd.naconmax)|(self.NEFC.amax()>=self.gd.njmax)
            if self.OVERFLOW is not None:cap|=(self.OVERFLOW!=0).any()
            any_nf,capacity=torch.stack((nf.any(),cap)).tolist()
            if capacity:raise RuntimeError('physics capacity reached')
            if any_nf:
                nf_total|=nf&live;live&=~nf;self.reset(nf,self.initial)
                if not bool(self.finite().all()):raise RuntimeError('nonfinite persists after reset')
            touch|=((self.LEFT>0)|(self.RIGHT>0))&live;col|=(self.BAD>0)&live;live&=~col
        return nf_total,col,touch,((self.LEFT>0)&(self.RIGHT>0))&live
    def sample_states(self,z,count,seed):
        """Random XY + uniform SO(3) drops near the historical task workspace; no grasp labels."""
        rng=np.random.default_rng(seed);q=np.tile(self.home_state.cpu().numpy(),(count,1));p=z['positions'];lo=p.min(0)[:2]-.04;hi=p.max(0)[:2]+.04
        mat=Rotation.random(count,random_state=rng).as_matrix();
        # CORN-style minority canonical drops to cover rare standing resting poses.
        k=count//5
        if k:
            axes=Rotation.create_group("O").as_matrix();mat[:k]=Rotation.from_euler("z",rng.uniform(-np.pi,np.pi,k)).as_matrix()@axes[rng.integers(len(axes),size=k)]
        R=Rotation.from_matrix(mat);corn=self.corners.cpu().numpy();pts=np.einsum('kij,nj->kni',mat,corn)
        table=self.table.cpu().numpy();size=self.size.cpu().numpy();lower=np.maximum(lo,table[:2]-size[:2]+.02-pts[:,:,:2].min(1));upper=np.minimum(hi,table[:2]+size[:2]-.02-pts[:,:,:2].max(1));good=(lower<=upper).all(1)
        q[:,self.free:self.free+2]=lower+rng.random((count,2))*(upper-lower);q[:,self.free+2]=self.tablez-np.einsum('ki,ni->kn',mat[:,2,:],self.support.cpu().numpy()).min(1)+rng.uniform(.015,.045,count);q[:,self.free+3:self.free+7]=R.as_quat()[:,[3,0,1,2]];q[:,self.jaw_np]=.04
        return q[good]
    def settle(self,qs):
        """Accept free settling, but not robot collision, falling, instability or nonfinite physics."""
        result=[];allmask=torch.ones(self.n,dtype=torch.bool,device=self.device)
        for start in range(0,len(qs),self.n):
            q=qs[start:start+self.n];k=len(q);q=np.concatenate([q,np.repeat(q[:1],self.n-k,axis=0)]);q=self.t(q);self.reset(allmask,q);live=allmask.clone();good=torch.zeros(self.n,dtype=torch.long,device=self.device)
            for _ in range(math.ceil(self.a.settle_seconds/(self.dt*self.chunk*5))):
                nf,col,_,_=self.physics(q[:,self.qa],5,live,allow=False);live&=~(nf|col);live&=self.inside();vel=self.V[:,self.ov:self.ov+6];stable=(vel[:,:3].norm(dim=1)<.015)&(vel[:,3:].norm(dim=1)<.10);bottom=self.bottom();stable&=(bottom-self.tablez).abs()<.012
                good=torch.where(live&stable,good+1,torch.zeros_like(good))
            ok=live&(good*self.dt*self.chunk*5>=.5-1e-6);result.extend(self.Q[:k][ok[:k]].cpu().numpy().copy())
        return np.asarray(result,dtype=np.float32).reshape(-1,self.m.nq)
    def make_pool(self,z,count,seed,near=False,allow_partial=False,max_attempts=1):
        # Keep the same physical acceptance criteria. Evaluation may report a
        # smaller independently seeded pool, but must never duplicate it.
        pools=[];generated=0;accepted=0
        for attempt in range(max_attempts):
            candidates=self.sample_states(z,count*2,seed+104729*attempt)
            generated+=len(candidates)
            settled=self.settle(candidates)
            pools.append(settled);accepted+=len(settled)
            if accepted>=count:break
        home=np.concatenate(pools,axis=0)[:count]
        if not allow_partial and len(home)<min(count,16):raise RuntimeError(f'not enough stable random resets {self.scene}: {len(home)}')
        near_q=np.empty((0,self.m.nq),np.float32)
        if near:
            # Reset-only geometric curriculum: above a randomly settled object, no target grasp pose.
            rng=np.random.default_rng(seed+19);q=self.t(home);R=quatmat(q[:,self.free+3:self.free+7]);pts=self.corners@R.transpose(1,2)+q[:,None,self.free:self.free+3];p=pts.mean(1);p[:,2]=pts[:,:,2].amax(1)+.055
            yaw=rng.uniform(-np.pi,np.pi,len(home));rot=Rotation.from_euler('z',yaw).as_matrix()@np.diag([1.,-1.,-1.]);j,ok,_,_=self.chain.ik(p,self.t(rot),self.home.expand(len(q),6),iterations=150);q[:,self.qa]=j
            candidate=q[ok].cpu().numpy();near_q=self.settle(candidate) if len(candidate) else near_q
        print('V7_RESET_POOL',self.scene,dict(generated=generated,home=len(home),near=len(near_q),attempts=attempt+1,requested=count),flush=True)
        return home,near_q
    def set_pool(self,home,near):self.home_pool=self.t(home);self.near_pool=self.t(near)
    def draw(self,near_fraction):
        home=self.home_pool[torch.randint(len(self.home_pool),(self.n,),device=self.device)];near=torch.rand(self.n,device=self.device)<near_fraction if len(self.near_pool) else torch.zeros(self.n,dtype=torch.bool,device=self.device)
        if len(self.near_pool):home=torch.where(near[:,None],self.near_pool[torch.randint(len(self.near_pool),(self.n,),device=self.device)],home)
        return home,near
    def begin(self,states,near):
        self.age=torch.zeros(self.n,dtype=torch.long,device=self.device);self.hold=torch.zeros_like(self.age);self.ever_bilateral=torch.zeros(self.n,dtype=torch.bool,device=self.device);self.touched=self.ever_bilateral.clone();self.near=near.clone();self.reset(torch.ones_like(near),states);self.origin=self.object_pos().clone();self.anchor=self.origin.clone();self.peak=torch.zeros(self.n,device=self.device)
    def restart(self,mask,near_fraction):
        q,near=self.draw(near_fraction);self.reset(mask,q);self.age.masked_fill_(mask,0);self.hold.masked_fill_(mask,0);self.ever_bilateral.masked_fill_(mask,False);self.touched.masked_fill_(mask,False);self.peak.masked_fill_(mask,0.);self.near=torch.where(mask,near,self.near);self.origin=torch.where(mask[:,None],self.object_pos(),self.origin);self.anchor=torch.where(mask[:,None],self.origin,self.anchor)
    def obs(self):
        q=self.Q[:,self.qa];p,R,_=self.chain.fk(q);obj=self.object_pos();rot=quatmat(self.Q[:,self.free+3:self.free+7]);size=(self.corners.amax(0)-self.corners.amin(0))/.1;mid=self.GX[:,self.fingers].mean(1);bilat=torch.stack((self.LEFT>0,self.RIGHT>0),1).float()
        x=torch.cat([q/3.14,self.V[:,self.va]/3.,p/.5,R.flatten(1),(obj-mid)/.3,obj/.5,rot.flatten(1),self.V[:,self.ov:self.ov+6],size.expand(self.n,3),self.Q[:,self.jaw]/.04,self.jaw_target/.04,bilat,self.ever_bilateral[:,None].float(),(obj-self.origin)/.3,(obj-self.anchor)/.05,self.hold[:,None].float()/max(1.,1/(self.dt*self.substeps)),self.age[:,None].float()/self.a.horizon],1)
        return x.clamp(-10,10)
    def distance(self):return (self.geometry().mean(1)-self.GX[:,self.fingers].mean(1)).norm(dim=1)
