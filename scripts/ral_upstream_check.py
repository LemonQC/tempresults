import argparse
import torch
from ral_upstream_gomp_source import load
from tensordict import TensorDict
p=argparse.ArgumentParser();p.add_argument('--repo',default='third_party/GOMP');p.add_argument('--checkpoint',default='third_party/CORN_weights/512-32-balanced-SAM-wd-5e-05-920');p.add_argument('--device',default='cuda:0');a=p.parse_args()
print('TORCH',torch.__version__,'CUDA',torch.version.cuda,flush=True)
up=load(a.repo,a.checkpoint);print('UPSTREAM',up.manifest,flush=True)
d=a.device;n=4
x=TensorDict({'robot_state':{'joint_state':torch.zeros(n,7,2,device=d),'ee_state':torch.rand(n,9,device=d),'last_action':torch.zeros(n,6,device=d)},'object_state':{'object_pcd':torch.rand(n,512,3,device=d),'object_state':torch.rand(n,13,device=d),'object_init_position':torch.zeros(n,2,device=d)}},batch_size=[n],device=d)
net=up.ac.GeneralManipActorCritic(x,{'policy':['robot_state','object_state'],'critic':['robot_state','object_state']},6,actor_obs_normalization=True,critic_obs_normalization=True,noise_std_type='log',init_noise_std=1.,use_stable_norm=True,use_backbone=True,actor_cfg={},critic_cfg={},backbone_cfg={'train_icp':True,'auto_target':True,'input_position':True,'use_goal_embed':True},obs_norm_info={'empirical':[],'running':['joint_state','last_action','object_state','object_goal','object_init_position'],'fix':{'object_pcd':((.5,0,.15),(.4,.4,.4)),'ee_state':((.5,0,.15,0,0,0,0,0,0),(.4,.4,.4,1,1,1,1,1,1))}}).to(d)
alg=up.ppo.GeneralManipPPO(net,num_learning_epochs=1,num_mini_batches=1,reward_normalization=True,device=d);alg.init_storage('rl',n,2,x,[6])
with torch.no_grad():
 for _ in range(2):
  u=alg.act(x.clone());assert u.shape==(n,6) and torch.isfinite(u).all();alg.process_env_step(x.clone(),torch.rand(n,device=d),torch.zeros(n,dtype=torch.bool,device=d),{})
 alg.compute_returns(x.clone())
print('OFFICIAL_PPO_CHECK',alg.update(),flush=True);torch.cuda.synchronize() if d.startswith('cuda') else None
print('UPSTREAM_GOMP_NETWORK_OK (synthetic observations only; not physics validation)',flush=True)
