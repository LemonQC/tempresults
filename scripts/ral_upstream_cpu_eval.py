"""CPU-only policy evaluation, using existing V3 environment logic and original actor."""
import argparse,json,gc,os
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch
from ral_upstream_cpu_env import CPUJointEnv
from ral_upstream_gomp_v3 import Env,evaluate
from ral_upstream_gomp_source import load
from ral_upstream_helpers import dump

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

def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',default='third_party/GOMP');p.add_argument('--checkpoint',default='third_party/CORN_weights/512-32-balanced-SAM-wd-5e-05-920');p.add_argument('--shared',default='outputs/repro_mj/shared');p.add_argument('--resume-from',default='outputs/upstream_mj/gomp/policy.pt');p.add_argument('--out',default='outputs/upstream_mj/v3_cpu_audit');p.add_argument('--collision-mode',choices=['official','interaction','strict'],default='official');p.add_argument('--phase',choices=['teacher','refine'],default='teacher');p.add_argument('--deep-contact-m',type=float,default=.012);p.add_argument('--cpu-workers',type=int,default=4);p.add_argument('--torch-threads',type=int,default=4);p.add_argument('--eval-draws',type=int,default=4);p.add_argument('--pool-count',type=int,default=24);p.add_argument('--objects',nargs='+');p.add_argument('--num-grasps',type=int,default=10);p.add_argument('--seed',type=int,default=42);p.add_argument('--horizon',type=int,default=300);p.add_argument('--steps',type=int,default=10);a=p.parse_args();a.device='cpu'
    assert 1<=a.eval_draws<=a.pool_count and a.cpu_workers>=1 and a.torch_threads>=1
    assert not torch.cuda.is_available(), 'CUDA visible; use the supplied CPU shell script'
    torch.set_num_threads(a.torch_threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);shared=Path(a.shared)
    meta=json.loads((shared/'setups/manifest.json').read_text());oids=list(meta) if not a.objects else a.objects
    if any(o not in meta for o in oids):raise ValueError('unknown object id')
    # CPU SDPA even if the GPU server has flash_attn installed: use original loader's import fallback.
    import sys
    sys.modules['flash_attn']=None
    up=load(a.repo,a.checkpoint);dump(out/'source_manifest.json',up.manifest)
    ck=torch.load(a.resume_from,map_location='cpu',weights_only=False);a.phase=ck['phase'];policy=None;results={}
    print('CPU_ONLY',dict(torch=torch.__version__,cuda_available=torch.cuda.is_available(),objects=oids,draws=a.eval_draws),flush=True)
    def report(status):
        row={'index':ck['next_update'],'by_object':results}
        for name,split in [('seen','train'),('heldout','eval')]:
            vals=[r for o,r in results.items() if meta[o]['split']==split];n=sum(r['episodes'] for r in vals);s=sum(r['successes'] for r in vals);h=sum(r['initial_not_ready'] for r in vals);res=sum(r['rescue'] for r in vals)
            row[name]=dict(episodes=n,successes=s,rate=s/n if n else None,initial_not_ready=h,rescue=res,rescue_rate=res/h if h else None)
        dump(out/'report.json',dict(status=status,backend='native_mujoco_cpu',args=vars(a),source=up.manifest,evals=[row]));return row
    try:
        for o in oids:
            z=dict(np.load(shared/'setups'/f'{o}.npz'));geo=dict(np.load(shared/f'{o}_geometry.npz'));g=np.load(shared/f'{o}_se3.npz')['grasps_obj'];assert len(g)%2==0 and len(g)//2>=a.num_grasps
            g=np.concatenate([g[:a.num_grasps],g[len(g)//2:len(g)//2+a.num_grasps]])
            path=shared/'pools'/f'upstream_eval_{o}_{a.pool_count}_{a.seed}.npz'
            if not path.exists():raise FileNotFoundError(f'Existing V3 evaluation pool required: {path}')
            home=np.load(path)['home'][:a.eval_draws];assert len(home)>0,o
            e=CPUEnv(NS(**vars(a),envs=len(home)),z,geo,g,up)
            try:
                e.set_pool(home,np.empty((0,e.m.nq),np.float32));e.begin_task(e.t(home))
                if policy is None:
                    x=e.obs();policy=up.ac.GeneralManipActorCritic(x,{'policy':['robot_state','object_state'],'critic':['robot_state','object_state']},6,actor_obs_normalization=True,critic_obs_normalization=True,noise_std_type='log',init_noise_std=.5 if a.phase=='refine' else 1.,use_stable_norm=True,use_backbone=True,actor_cfg={},critic_cfg={},backbone_cfg={'train_icp':True,'auto_target':True,'input_position':True,'use_goal_embed':True},obs_norm_info={'empirical':[],'running':['joint_state','last_action','object_state','object_goal','object_init_position'],'fix':{'object_pcd':((.5,0,.15),(.4,.4,.4)),'ee_state':((.5,0,.15,0,0,0,0,0,0),(.4,.4,.4,1,1,1,1,1,1))}}).to('cpu')
                    policy.load_state_dict(ck['model_state_dict'],strict=True);policy.eval()
                results[o]=evaluate(e,policy,home,out/'eval_only'/o,ck['next_update'],a);report('RUNNING');print('CPU_OBJECT_RESULT',o,json.dumps(results[o]),flush=True)
            finally:e.close();del e;gc.collect()
    except BaseException:report('FAILED');raise
    print('CPU_EVAL_COMPLETE',json.dumps(report('COMPLETE')),flush=True)
if __name__=='__main__':main()
