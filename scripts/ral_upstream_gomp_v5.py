"""GOMP Teacher: author network/PPO/rewards/termination; MuJoCo SR5 adapter."""
import argparse,gc,json,time,sys,zlib,traceback
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch
from ral_upstream_env_v4 import JointEnv,quatmat
from ral_upstream_helpers import ROOT,dump
from ral_upstream_gomp_source import load

DIAG=("collision_termination","object_out_termination","timeout","hand_table_steps","deep_object_steps","deep_table_steps","other_robot_contact_steps","self_contact_steps","hand_object_steps","completed_episode_steps")
NSTATS=10+len(DIAG)

class Scene(dict):pass

class Env(JointEnv):
    def __init__(self,a,z,geo,grasps,up):
        super().__init__(a,z);self.up=up;self.num_envs=self.n;self.table_height=self.tablez
        self.obj_bbox=self.corners[None].expand(self.n,-1,-1);self.cloud=self.t(geo['surface'][::16][:512]);assert self.cloud.shape==(512,3)
        self.obj_pcd_from_mesh=self.t(geo['surface'][::4])[None].expand(self.n,-1,-1)
        self.pre_computed_grasps=self.t(grasps)[None].expand(self.n,-1,-1,-1)
        up.fn._preprocess_auto_target(self,None)
        self.scene_map=Scene();self.scene_map.env_origins=torch.zeros(self.n,3,device=self.device);self.last=torch.zeros(self.n,6,device=self.device);self.obj_manip_success_buffer=torch.zeros(self.n,device=self.device,dtype=torch.long)
        self.closed=False;self.phase=0
    def reset(self,mask,states):
        if getattr(self,'closed',False):states=states.clone();states[:,self.jaw]=0.
        super().reset(mask,states)
        if getattr(self,'closed',False):
            self.C[:,self.jaws]=torch.where(mask[:,None],0.,self.C[:,self.jaws]);self.jaw_target.masked_fill_(mask[:,None],0.);self.mjw.forward(self.gm,self.gd)
    def state(self):
        q=self.Q[:,self.qa];p,R,_=self.chain.fk(q);op=self.object_pos().clone();oq=self.Q[:,self.free+3:self.free+7].clone();vel=self.V[:,self.ov:self.ov+6].clone();return p,R,op,oq,vel
    def snapshot(self):
        p,R,op,oq,v=self.state();self.scene_map['object']=NS(data=NS(root_pos_w=op,root_quat_w=oq,root_lin_vel_w=v[:,:3],root_ang_vel_w=v[:,3:]));self.scene_map['ee_frame']=NS(data=NS(target_pos_w=p[:,None]));self.scene_map['robot']=NS(data=NS(applied_torque=self.force[:,self.aids],joint_vel=self.V[:,self.va]));return p,R,op,oq,v
    def ready(self,velocity):
        # Use original planar success function, not the older full XYZ hold test.
        return self.up.fn.object_manip_success_auto(self.view,ignore_position=False,pos_threshold=.05,ori_threshold=15,stable_velocity=velocity,lin_vel_threshold=self.linlim,ang_vel_threshold=self.anglim,stable_time=False,success_steps=5)
    def sync_view(self):
        self.view=NS(scene=self.scene_map,num_envs=self.n,device=self.device,auto_grasp_targets=self.auto_grasp_targets,obj_init_position=self.obj_init_position,obj_bbox=self.obj_bbox,sticky_mgr=self.sticky_mgr,obj_manip_success_buffer=self.obj_manip_success_buffer)
        self.snapshot()
    def begin_task(self,q):
        self.closed=True;super().begin(q,torch.zeros(self.n,dtype=torch.bool,device=self.device));self.obj_init_position=self.object_pos()[:,:2].clone();self.initial_rot=self.Q[:,self.free+3:self.free+7].clone();self.last.zero_();self.sticky_mgr.active_idx.zero_();self.linlim=.01;self.anglim=.1;self.sync_view();self.initial_ready=self.ready(False).clone()
    def reset_task(self,mask):
        super().restart(mask,0.);self.obj_init_position.copy_(torch.where(mask[:,None],self.object_pos()[:,:2],self.obj_init_position));self.initial_rot.copy_(torch.where(mask[:,None],self.Q[:,self.free+3:self.free+7],self.initial_rot));self.last.masked_fill_(mask[:,None],0);self.sticky_mgr.active_idx.masked_fill_(mask,0);self.snapshot();self.initial_ready.copy_(torch.where(mask,self.ready(False),self.initial_ready))
    def obs(self):
        from tensordict import TensorDict
        from lib.utils.transforms import rotmat_to_rot6d
        p,R,op,oq,v=self.state();cloud=self.cloud@quatmat(oq).transpose(1,2)+op[:,None];j=torch.stack([self.Q[:,self.qa],self.V[:,self.va]],-1);j=torch.cat([j,torch.zeros(self.n,1,2,device=self.device)],1) # preserve 7-joint upstream input: SR5 sixth + explicit zero pad
        return TensorDict({'robot_state':{'joint_state':j,'ee_state':torch.cat([p,rotmat_to_rot6d(R)],1),'last_action':self.last.clone()},'object_state':{'object_pcd':cloud,'object_state':torch.cat([op,oq,v],1),'object_init_position':self.obj_init_position-op[:,:2]}},batch_size=[self.n],device=self.device)
    def schedule(self,i,evaluate=False):
        if self.a.phase=='refine':
            f=np.clip((i*self.a.steps-10000)/90000,0,1);self.poslim=.06*(1-f)+.02*f;self.rotlim=.05*(1-f)+.03*f;self.stable=True;self.linlim=.01;self.anglim=.1
        else:
            f=np.clip((i*self.a.steps-50000)/100000,0,1);self.poslim=.06;self.rotlim=.1;self.stable=i*self.a.steps>=50000;self.linlim=.3*(1-f)+.01*f;self.anglim=1.2*(1-f)+.1*f
        if evaluate:self.stable=True;self.linlim=.01;self.anglim=.1
    @torch.no_grad()
    def advance(self,raw,live):
        from pytorch3d.transforms import quaternion_to_matrix
        p,R,op,oq,v=self.state();self.view.previous_obj_state=torch.cat([op,oq,v],1);self.view.previous_ee_state=p.clone()
        # Same normalized input clipping as upstream; SR5 uses existing DLS joint-position control.
        q=self.Q[:,self.qa].clone();u=raw.clamp(-1,1);_,_,J=self.chain.fk(q);delta=torch.cat([u[:,:3]*self.poslim,u[:,3:]*self.rotlim],1);W=self.t([1,1,1,.25,.25,.25]);JW=J*W[None,:,None];sol=torch.linalg.solve_ex(JW@JW.transpose(-1,-2)+.025**2*self.chain.I6,(delta*W)[...,None],check_errors=False).result;dq=torch.nan_to_num((JW.transpose(-1,-2)@sol).squeeze(-1)).clamp(-.15,.15);ref=(q+dq).maximum(self.chain.lo).minimum(self.chain.hi)
        self.jaw_target.zero_();nf,col,touch,_=self.physics(ref,self.substeps//self.chunk,live);self.touched|=touch&live;self.age+=live.long();self.last=torch.where(live[:,None],u,self.last);self.snapshot();out_of_bounds=(~self.inside()) if self.a.collision_mode=="strict" else (self.object_pos()[:,2]<self.tablez-.05);invalid=live&(col|out_of_bounds);success=self.ready(self.stable)&live&~invalid&~nf;timeout=(self.age>=self.a.horizon)&live&~invalid&~nf&~success;done=success|invalid|nf|timeout
        self.view.success_env=success;self.view.termination_manager=NS(dones=done,time_outs=timeout)
        # Exact upstream functions. Isaac reward manager multiplies by control dt.
        fn=self.up.fn
        reach=fn.reach_object_potential(self.view,k_1=.3,k_2=200.)
        manip=fn.manip_object_auto_softsticky(self.view,k_1=.3,k_2=200.,use_soft_set_goal=True)
        energy=fn.energy_penalty(self.view)
        # Deliberate single-variable SR5 ablation, not part of original GOMP.
        # Cost is in the same unscaled units as upstream success bonus (=1).
        drop_cost=-self.a.drop_penalty*(live&out_of_bounds&~nf).float()
        self.reward_parts=torch.stack([manip,.2*reach,-1e-4*energy,drop_cost],1)*(self.dt*self.substeps)
        self.reward_parts=torch.where((live&~nf)[:,None],self.reward_parts,0.)
        # Preserve upstream arithmetic order in zero-penalty control.
        r=(manip+.2*reach-1e-4*energy+drop_cost)*(self.dt*self.substeps);r=torch.where(nf,0.,r)
        self.audit_pose_ready=self.ready(False).clone()
        # Separate diagnostics, not reward. No initial-ready samples counted as rescue.
        p2,_,op2,oq2,_=self.state();g=self.auto_grasp_targets;R1=quatmat(oq2);R2=quaternion_to_matrix(g[:,:,3:]);target=g[:,:,:3].clone();target[:,:,:2]+=self.obj_init_position[:,None];target[:,:,2]=0.;cur=op2.clone();cur[:,2]=0.;d=((self.corners@R1.transpose(1,2)+cur[:,None])[:,None]-(self.corners@R2.transpose(-1,-2)+target[:,:,None])).norm(dim=-1).mean(-1).amin(1)
        self.audit_goal_distance=d.clone();self.last_done=done.clone();self.last_success=success.clone();self.last_invalid=invalid.clone();self.last_timeout=timeout.clone();self.last_collision=col.clone();self.last_out=out_of_bounds.clone();self.last_nf=nf.clone()
        stats=torch.stack([done.sum(),success.sum(),(done&self.touched).sum(),nf.sum(),invalid.sum(),(done&~self.initial_ready).sum(),(success&~self.initial_ready).sum(),torch.where(done,d,0.).sum(),torch.where(done,(op2-self.origin).norm(dim=1),0.).sum(),torch.where(live,(p2-p).norm(dim=1),0.).sum(),(live&col).sum(),(live&out_of_bounds).sum(),timeout.sum(),*((live&(self.REASON[:,k]>0)).sum() for k in (1,2,3,4,5,0)),torch.where(done,self.age,0).sum()]);return r,done,timeout,stats

def cpu_env_class():
    from ral_upstream_cpu_env_v4 import CPUJointEnv
    class CPUEnv(Env,CPUJointEnv):
        def reset(self,mask,states):
            if getattr(self,'closed',False):
                states=states.clone();states[:,self.jaw]=0.
            CPUJointEnv.reset(self,mask,states)
            if getattr(self,'closed',False):
                self.jaw_target.masked_fill_(mask[:,None],0.)
                for i in mask.nonzero().flatten().tolist():
                    d=self.datas[i];d.ctrl[self.jaws.numpy()]=0.;self.mj.mj_forward(self.m,d)
                self._sync()
    return CPUEnv

@torch.no_grad()
def evaluate(e,policy,home,folder,iteration,a):
    k=min(len(home),e.n);folder.mkdir(parents=True,exist_ok=True)
    if k==0:raise RuntimeError(f'Empty evaluation pool: {e.scene}')
    q=np.concatenate([home[:k],np.repeat(home[:1],e.n-k,axis=0)]);e.begin_task(e.t(q));e.PAIRS.zero_();e.RECORD_PAIRS.fill_(1);e.schedule(iteration,True);live=torch.arange(e.n,device=e.device)<k;trace=[e.Q[:k].clone()];tot=torch.zeros(NSTATS,device=e.device);end=e.Q[:k].clone();ready=e.initial_ready[:k].clone();terminal=torch.zeros(k,device=e.device,dtype=torch.long);reason=torch.zeros(k,6,device=e.device,dtype=torch.bool);length=torch.zeros(k,device=e.device,dtype=torch.long)
    actions=[];rewards=[];components=[];velocities=[];ready_pose=[];goal_distances=[];active=[]
    for _ in range(a.horizon):
        if not bool(live.any()):break
        raw=policy.act_inference(e.obs());reward,done,_,s=e.advance(raw,live);tot+=s
        mask=live[:k].clone();active.append(mask.cpu().numpy());actions.append(raw[:k].cpu().numpy().copy());rewards.append(torch.where(mask,reward[:k],0.).cpu().numpy());components.append(e.reward_parts[:k].cpu().numpy().copy());velocities.append(e.V[:k,e.ov:e.ov+6].cpu().numpy().copy());ready_pose.append((e.audit_pose_ready[:k]&mask).cpu().numpy());goal_distances.append(e.audit_goal_distance[:k].cpu().numpy().copy())
        end=torch.where(live[:k,None],e.Q[:k],end);trace.append(end.clone());reason|=(e.REASON[:k]>0)&live[:k,None];length+=live[:k].long();terminal=torch.where(done[:k]&live[:k],torch.where(e.last_success[:k],1,torch.where(e.last_nf[:k],4,torch.where(e.last_invalid[:k],2,3))),terminal);live&=~done
    e.RECORD_PAIRS.zero_()
    pair_flags=e.PAIRS[:k].cpu().numpy().astype(bool)
    pair_counts=pair_flags.sum(0)
    pairs=[]
    for i,j in np.argwhere(pair_counts>0):
        def named(kind,index):
            return e.mj.mj_id2name(e.m,kind,int(index)) or f'unnamed_{index}'
        gi,gj=named(e.mj.mjtObj.mjOBJ_GEOM,i),named(e.mj.mjtObj.mjOBJ_GEOM,j)
        bi,bj=named(e.mj.mjtObj.mjOBJ_BODY,e.m.geom_bodyid[i]),named(e.mj.mjtObj.mjOBJ_BODY,e.m.geom_bodyid[j])
        pairs.append(dict(geom_a=gi,geom_b=gj,body_a=bi,body_b=bj,episodes=int(pair_counts[i,j])))
    pairs.sort(key=lambda x:-x['episodes'])
    dump(folder/'contact_pairs.json',dict(episodes=k,other_robot_contact_pairs=pairs))
    np.savez_compressed(folder/'trace.npz',qpos=torch.stack(trace).cpu().numpy(),scene=e.scene,dt=e.dt*e.substeps,initial_ready=ready.cpu().numpy(),terminal=terminal.cpu().numpy(),contact_flags=reason.cpu().numpy(),length=length.cpu().numpy(),other_contact_pair_flags=pair_flags)
    np.savez_compressed(folder/'reward_audit.npz',raw_action=np.stack(actions),reward=np.stack(rewards),reward_components=np.stack(components),component_names=np.array(['manipulation','reach_weighted','energy_weighted','drop_cost']),object_velocity=np.stack(velocities),pose_ready_without_velocity=np.stack(ready_pose),goal_distance_m=np.stack(goal_distances),active=np.stack(active))
    # Aggregate only active steps; terminal states kept even for drops.
    rr=np.stack(rewards);parts=np.stack(components);valid=np.stack(active);pr=np.stack(ready_pose)
    rewards_by_terminal={}
    terminal_np=terminal.cpu().numpy();hard_np=(~ready).cpu().numpy()
    for label,mask in [('drop_or_invalid',terminal_np==2),('timeout',terminal_np==3),('success',terminal_np==1),('hard_success',(terminal_np==1)&hard_np)]:
        rewards_by_terminal[label]={'episodes':int(mask.sum()),'mean_episode_return':float(rr[:,mask].sum(0).mean()) if mask.any() else None,'mean_component_return':parts[:,mask,:].sum(0).mean(0).tolist() if mask.any() else None}
    # Conservative contact-free success excludes other-robot contact or self-contact;
    # not a certified hardware safety test, and not the original paper metric.
    clean=(terminal==1)&~reason[:,2]&~reason[:,3]&~reason[:,4]&~reason[:,5]
    v=tot.tolist();return dict(reward_audit={'component_names':['manipulation','reach_weighted','energy_weighted','drop_cost'],'by_terminal':rewards_by_terminal,'hard_ever_pose_ready':int((pr.any(0)&hard_np).sum()),'action_clip_fraction':float((np.abs(np.stack(actions)[valid])>1.).mean()) if valid.any() else None},clean_successes=int(clean.sum()),clean_rescue=int((clean&~ready).sum()),hand_contact_clean_rescue=int((clean&~ready&reason[:,0]).sum()),other_contact_pairs=pairs,other_contact_episodes=int(pair_flags.any(axis=(1,2)).sum()),mean_episode_steps=float(length.float().mean()),episodes=int(v[0]),successes=int(v[1]),contact=int(v[2]),initial_not_ready=int(v[5]),rescue=int(v[6]),invalid=int(v[4]),nonfinite=int(v[3]),**{name:int(v[10+j]) for j,name in enumerate(DIAG)})

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',default='third_party/GOMP');p.add_argument('--checkpoint',default='third_party/CORN_weights/512-32-balanced-SAM-wd-5e-05-920');p.add_argument('--shared',default='outputs/repro_mj/shared');p.add_argument('--out',default='outputs/upstream_mj/gomp_v4');p.add_argument('--device',default='cuda:0');p.add_argument('--phase',choices=['teacher','refine'],default='teacher');p.add_argument('--resume-from');p.add_argument('--no-graph',action='store_true');p.add_argument('--minibatches',type=int,default=4);p.add_argument('--num-grasps',type=int,default=10)
    for k,v in dict(worlds=512,updates=15000,horizon=300,steps=10,eval_every=250,save_every=100,eval_draws=24,pool_size=128,seed=42,eval_pool_attempts=8).items():p.add_argument('--'+k.replace('_','-'),type=int,default=v)
    p.add_argument('--drop-penalty',type=float,default=0.,help='SR5 ablation: raw terminal cost on object drop; 0 preserves original reward');p.add_argument('--collision-mode',choices=['strict','interaction','official'],default='official');p.add_argument('--deep-contact-m',type=float,default=.012);p.add_argument('--eval-only',action='store_true');p.add_argument('--settle-seconds',type=float,default=3.);p.add_argument('--servo-profile',choices=['original','retuned'],default='retuned');p.add_argument('--cpu-workers',type=int,default=2,help='workers per object');p.add_argument('--torch-threads',type=int,default=4);p.add_argument('--eval-pool-count',type=int,default=24);a=p.parse_args();
    if a.eval_only and not a.resume_from:raise ValueError('--eval-only requires --resume-from')
    if not np.isfinite(a.drop_penalty) or a.drop_penalty<0:raise ValueError('drop penalty must be finite and nonnegative')
    if a.deep_contact_m<=0:raise ValueError('--deep-contact-m must be positive')
    cpu=a.device=='cpu'
    if cpu:
        if torch.cuda.is_available():raise RuntimeError('Use CPU shell launcher to hide CUDA')
        torch.set_num_threads(a.torch_threads);torch.set_num_interop_threads(1);sys.modules['flash_attn']=None
    if a.eval_only:a.worlds=max(8,a.eval_draws)
    if a.eval_only:a.phase=torch.load(a.resume_from,map_location='cpu',weights_only=False)['phase']
    if min(a.worlds,a.steps,a.minibatches,a.cpu_workers,a.torch_threads,a.eval_draws)<1:raise ValueError('invalid size')
    if not a.eval_only and a.worlds*a.steps%a.minibatches:raise ValueError('worlds * steps must divide by minibatches')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);shared=Path(a.shared);up=load(a.repo,a.checkpoint);dump(out/'source_manifest.json',up.manifest)
    from tensordict import TensorDict
    from torch.utils.tensorboard import SummaryWriter
    torch.manual_seed(a.seed)
    context=ExitStack()
    if cpu:
        EnvType=cpu_env_class()
        def sync():pass
    else:
        import warp as wp
        wp.init();torch.cuda.set_device(a.device);dev=wp.get_device(a.device);stream=wp.Stream(device=dev);ts=wp.stream_to_torch(stream)
        EnvType=Env
        def sync():wp.synchronize_device(dev)
    def close_env(e):
        if cpu:e.close()
    def clear_cache():
        sync();gc.collect()
        if not cpu:torch.cuda.empty_cache()
    meta=json.loads((shared/'setups/manifest.json').read_text());tr=[o for o,r in meta.items() if r['split']=='train'];ev=[o for o,r in meta.items() if r['split']=='eval'];tb=SummaryWriter(str(out/'tb'));report=dict(status='RUNNING',args=vars(a),updates=[],evals=[],source=up.manifest,notes=['GOMP source actor/PPO/ICP; custom SR5 rollout adapter','Zero padded 7th Franka joint input; no dynamics randomization','First 10 source grasp proposals and their paired mirrors by default; exact upstream reference postprocess','PPO minibatches 4 by default for 4090; official is 1','V4 calibrated servo profile only: original six-dimensional DLS action mapping, upstream PPO and reward unchanged. All collision geometry retained. Other-robot, self, and deep hand contacts are separately logged and excluded from clean success. Clean hand-contact rescue is an extra diagnostic, not a certified safety or grasp metric.']);envs=[];first=0
    report['backend']='native_cpu' if cpu else 'mjwarp_gpu';report['servo_profiles']={};report['reward_variant']='original' if a.drop_penalty==0 else 'SR5_drop_penalty_ablation'
    if a.worlds<len(tr):raise ValueError('worlds must be at least number of train objects')
    if a.eval_draws>a.eval_pool_count:raise ValueError('eval draws exceeds cached pool count')
    def create(o,n,split):
        z=dict(np.load(shared/'setups'/f'{o}.npz'));geo=dict(np.load(shared/f'{o}_geometry.npz'));f=shared/f'{o}_se3.npz'
        if not f.exists():raise FileNotFoundError(f'Need official SE3-DiF output {f}; run existing prepare refs --ref-source se3dif')
        g=np.load(f)['grasps_obj'];assert len(g)%2==0 and len(g)//2>=a.num_grasps;g=np.concatenate([g[:a.num_grasps],g[len(g)//2:len(g)//2+a.num_grasps]]);e=EnvType(NS(**vars(a),envs=n),z,geo,g,up);report['servo_profiles'][o]=e.servo_profile;count=a.pool_size if split=='train' else a.eval_pool_count;path=shared/'pools'/f'upstream_{split}_{o}_{count}_{a.seed}.npz'
        if path.exists():home=np.load(path)['home']
        else:
            if cpu:
                close_env(e);raise FileNotFoundError(f'Existing cached pool required for CPU run: {path}')
            home,_=e.make_pool(z,count,a.seed+zlib.crc32((o+split).encode()),near=False,allow_partial=True,max_attempts=a.eval_pool_attempts);path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,home=home)
        if split=='eval':home=home[:a.eval_draws]
        if len(home):e.set_pool(home,np.empty((0,e.m.nq),np.float32))
        return e,home
    def build():
        for j,o in enumerate(tr):
            e,h=create(o,a.worlds//len(tr)+int(j<a.worlds%len(tr)),'train');assert len(h)>0,o;q,_=e.draw(0.);e.begin_task(q);envs.append(e)
    def obs():return torch.cat([e.obs() for e in envs],dim=0)
    try:
        with context:
            if not cpu:
                context.enter_context(wp.ScopedDevice(dev));context.enter_context(wp.ScopedStream(stream));context.enter_context(torch.cuda.stream(ts))
            if a.eval_only:
                e,h=create(tr[0],a.eval_draws,'eval');assert len(h)>0;envs.append(e);e.begin_task(e.t(np.concatenate([h,np.repeat(h[:1],e.n-len(h),axis=0)])));x=e.obs()
            else:
                build();x=obs()
            policy=up.ac.GeneralManipActorCritic(x,{'policy':['robot_state','object_state'],'critic':['robot_state','object_state']},6,actor_obs_normalization=True,critic_obs_normalization=True,noise_std_type='log',init_noise_std=.5 if a.phase=='refine' else 1.,use_stable_norm=True,use_backbone=True,actor_cfg={},critic_cfg={},backbone_cfg={'train_icp':True,'auto_target':True,'input_position':True,'use_goal_embed':True},obs_norm_info={'empirical':[],'running':['joint_state','last_action','object_state','object_goal','object_init_position'],'fix':{'object_pcd':((.5,0,.15),(.4,.4,.4)),'ee_state':((.5,0,.15,0,0,0,0,0,0),(.4,.4,.4,1,1,1,1,1,1))}}).to(a.device)
            if not a.eval_only:
                alg=up.ppo.GeneralManipPPO(policy,value_loss_coef=4.,use_clipped_value_loss=False,clip_param=.3,entropy_coef=0.,num_learning_epochs=8,num_mini_batches=a.minibatches,learning_rate=3e-4,schedule='adaptive',gamma=.99,lam=.95,desired_kl=.016,max_grad_norm=1.,distill_loss_coef=100.,reward_normalization=True,device=a.device);alg.init_storage('rl',a.worlds,a.steps,x,[6])
            if a.resume_from:
                ck=torch.load(a.resume_from,map_location=a.device,weights_only=False);policy.load_state_dict(ck['model_state_dict']);
                if a.eval_only:pass
                elif float(ck.get('drop_penalty',0.))!=a.drop_penalty:
                    raise ValueError('Training resume requires same drop penalty. Start fresh for controlled ablation.')
                elif ck.get('servo_profile')!=a.servo_profile:
                    raise ValueError('Training resume requires checkpoint from same servo profile. Start fresh for old V1/V3 policy.')
                elif ck['phase']==a.phase:
                    alg.optimizer.load_state_dict(ck['optimizer_state_dict']);first=ck['next_update'];alg.learning_rate=ck.get('learning_rate',3e-4);alg.ret_rms.load_state_dict(ck['ret_rms'])
                elif a.phase=='refine':policy.reset_std()
                else:raise ValueError('phase mismatch')
            if a.eval_only:
                if not a.resume_from:raise ValueError('--eval-only requires --resume-from')
                policy.eval();results={}
                for o in tr+ev:
                    ee,h=create(o,a.eval_draws,'eval');results[o]=evaluate(ee,policy,h,out/'eval_only'/o,ck['next_update'],a);close_env(ee);del ee;clear_cache()
                row={'index':ck['next_update'],'by_object':results}
                for split,ids in [('seen',tr),('heldout',ev)]:
                    n=sum(results[o]['episodes'] for o in ids);su=sum(results[o]['successes'] for o in ids);hard=sum(results[o]['initial_not_ready'] for o in ids);res=sum(results[o]['rescue'] for o in ids);row[split]=dict(episodes=n,successes=su,rate=su/n if n else None,initial_not_ready=hard,rescue=res,rescue_rate=res/hard if hard else None,clean_successes=sum(results[o]['clean_successes'] for o in ids),clean_rescue=sum(results[o]['clean_rescue'] for o in ids),hand_contact_clean_rescue=sum(results[o]['hand_contact_clean_rescue'] for o in ids),other_contact_episodes=sum(results[o]['other_contact_episodes'] for o in ids))
                report['evals'].append(row);report['status']='COMPLETE';print('UPSTREAM_GOMP_V5_EVAL_ONLY',json.dumps(row),flush=True);return
            for i in range(first,first+a.updates):
                start=time.perf_counter();stats=torch.zeros(len(envs),NSTATS,device=a.device);rew=0.;reward_sums=torch.zeros(4,device=a.device)
                policy.train()
                for e in envs:e.schedule(i)
                with torch.no_grad():
                    for _ in range(a.steps):
                        x=obs();raw=alg.act(x);rs=[];ds=[];tsout=[]
                        for j,(e,u) in enumerate(zip(envs,raw.split([e.n for e in envs]))):
                            r,d,t,s=e.advance(u,torch.ones(e.n,dtype=torch.bool,device=a.device));rs.append(r);ds.append(d);tsout.append(t);stats[j]+=s;reward_sums+=e.reward_parts.sum(0)
                            if bool(d.any()):e.reset_task(d)
                        r=torch.cat(rs);d=torch.cat(ds);t=torch.cat(tsout);rew+=float(r.mean());alg.process_env_step(obs(),r,d,{'time_outs':t})
                    alg.compute_returns(obs())
                losses=alg.update();sync();v=stats.sum(0).tolist();row=dict(index=i+1,episodes=int(v[0]),preparation_successes=int(v[1]),contact_episodes=int(v[2]),nonfinite=int(v[3]),invalid=int(v[4]),initial_not_ready=int(v[5]),rescue_preparation=int(v[6]),mean_endpoint_distance_m=v[7]/max(v[0],1),mean_endpoint_shift_m=v[8]/max(v[0],1),mean_tcp_step_m=v[9]/(a.worlds*a.steps),preparation_success_rate=v[1]/max(v[0],1),rescue_preparation_rate=v[6]/max(v[5],1),mean_reward=rew/a.steps,transitions=a.worlds*a.steps,transitions_per_s=a.worlds*a.steps/max(.001,time.perf_counter()-start));row.update({name:int(v[10+j]) for j,name in enumerate(DIAG)});row.update(mean_episode_steps=v[-1]/max(v[0],1));row.update({f'reward/{k}':float(x)/(a.worlds*a.steps) for k,x in zip(('manipulation','reach_weighted','energy_weighted','drop_cost'),reward_sums.tolist())});row.update({f'loss/{k}':float(v) for k,v in losses.items() if v is not None});report['updates'].append(row);print('UPSTREAM_GOMP_UPDATE',json.dumps(row),flush=True)
                for k,v in row.items():tb.add_scalar('train/'+k,v,i+1)
                test=(i+1)%a.eval_every==0 or i==first+a.updates-1
                if test or (i+1)%a.save_every==0:
                    torch.save(dict(model_state_dict=policy.state_dict(),optimizer_state_dict=alg.optimizer.state_dict(),ret_rms=alg.ret_rms.state_dict(),learning_rate=alg.learning_rate,next_update=i+1,phase=a.phase,source=up.manifest,servo_profile=a.servo_profile,drop_penalty=a.drop_penalty),out/'policy.tmp');(out/'policy.tmp').replace(out/'policy.pt');dump(out/'report.json',report)
                if test:
                    # Keep physics worlds resident; separate eval worlds smaller than train worlds.
                    policy.eval();results={}
                    for o in tr+ev:
                        ee,h=create(o,a.eval_draws,'eval');results[o]=evaluate(ee,policy,h,out/f'eval_{i+1:06d}'/o,i+1,a);close_env(ee);del ee;clear_cache()
                    row={'index':i+1,'by_object':results}
                    for split,ids in [('seen',tr),('heldout',ev)]:
                        n=sum(results[o]['episodes'] for o in ids);s=sum(results[o]['successes'] for o in ids);hard=sum(results[o]['initial_not_ready'] for o in ids);res=sum(results[o]['rescue'] for o in ids);row[split]=dict(episodes=n,successes=s,rate=s/n if n else None,initial_not_ready=hard,rescue=res,rescue_rate=res/hard if hard else None,clean_successes=sum(results[o]['clean_successes'] for o in ids),clean_rescue=sum(results[o]['clean_rescue'] for o in ids),hand_contact_clean_rescue=sum(results[o]['hand_contact_clean_rescue'] for o in ids),other_contact_episodes=sum(results[o]['other_contact_episodes'] for o in ids))
                        if n:tb.add_scalar(f'eval/{split}/preparation_success_rate',s/n,i+1)
                    report['evals'].append(row);print('UPSTREAM_GOMP_EVAL',json.dumps(row),flush=True);dump(out/'report.json',report)
            report['status']='COMPLETE'
    except BaseException:report.update(status='FAILED',traceback=traceback.format_exc());raise
    finally:
        for e in envs:close_env(e)
        tb.close();dump(out/'report.json',report)
if __name__=='__main__':main()
