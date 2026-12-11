"""External RGB-D success PPO: no pose-pair admission or pose-distance reward.
Engineering pilot, single-object worlds, fresh wrist observations for bounded
physical grasp attempts. The direct baseline and PPO share a sampled initial state.
Simulator segmentation is a training frontend, not a real-world capability.
"""
import math
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Normal
from isaaclab.utils.math import matrix_from_quat
from ral_isaac_sr5_control import orientation_error
import json

PROTOCOL="external_rgbd_terminal_grasp_success_v6"

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.point=nn.Sequential(nn.Linear(6,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU())
        self.body=nn.Sequential(nn.Linear(64+20,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh())
        self.mode=nn.Linear(128,1)
        self.action=nn.Linear(128,4)
        self.logstd=nn.Parameter(torch.full((4,),-.5))
        self.critic=nn.Linear(128,1)
    def forward(self,cloud,prop):
        x=self.body(torch.cat((self.point(cloud).amax(1),prop),1))
        return Bernoulli(logits=self.mode(x).squeeze(1)),Normal(self.action(x),self.logstd.clamp(-3.,1.).exp()),self.critic(x).squeeze(1)
    @staticmethod
    def logp(mode,dist,grasp,z):
        return mode.log_prob(grasp)+(1-grasp)*dist.log_prob(z).sum(1)

class Online:
    def __init__(self,a,sim,robot,ctl,ri,o,cameras,dt,rows,corners,api):
        self.a=a;self.sim=sim;self.robot=robot;self.ctl=ctl;self.ri=ri.cpu().tolist()
        self.o=o;self.cameras=cameras;self.dt=dt;self.api=api;self.n=len(rows);self.device=robot.device
        self.ids=[r["object_id"] for r in rows]
        torch.manual_seed(a.seed+219)
        self.model=Policy().to(self.device);self.optim=torch.optim.Adam(self.model.parameters(),lr=a.policy_lr)
        self.updates=0;self.samples=0;self.visual=SimpleNamespace(samples=0);self.screen={}
        self.ckdir=a.out/"online_checkpoints";self.ckdir.mkdir(exist_ok=True)
        self.gen=torch.Generator(device=self.device).manual_seed(a.seed+218)
    def t(self,x):return torch.as_tensor(x,dtype=torch.float32,device=self.device)
    def mask(self,x):return torch.as_tensor(x,dtype=torch.bool,device=self.device)
    def save(self,r):
        p=self.ckdir/f"round_{r:07d}.pt";tmp=p.with_suffix(".tmp")
        torch.save(dict(protocol=PROTOCOL,model=self.model.state_dict(),optimizer=self.optim.state_dict(),updates=self.updates,samples=self.samples,visual_samples=self.visual.samples,generator=self.gen.get_state(),formal_ready=False),tmp)
        tmp.replace(p)
    def load(self,r):self.load_path(self.ckdir/f"round_{r:07d}.pt")
    def load_path(self,p):
        ck=torch.load(p,map_location=self.device,weights_only=False)
        if ck.get("protocol")!=PROTOCOL:raise RuntimeError("Old pose-target PPO checkpoint is incompatible; use a fresh output")
        self.model.load_state_dict(ck["model"]);self.optim.load_state_dict(ck["optimizer"])
        self.updates=ck["updates"];self.samples=ck["samples"];self.visual.samples=ck["visual_samples"];self.gen.set_state(ck["generator"].cpu())
    @torch.no_grad()
    def observe(self,active,k):
        # Only external camera data and robot proprioception enter the policy.
        self.sim.render()
        n=self.n;points=self.a.visual_points;dev=self.device
        cloud=torch.zeros(n,points,6,device=dev);good=torch.zeros(n,dtype=torch.bool,device=dev)
        lo=torch.zeros(n,3,device=dev);hi=lo.clone()
        for i,e in enumerate(self.ri):
            if not bool(active[i]):continue
            cam=self.cameras[e,"external"];cam.update(self.dt,force_recompute=True);d=cam.data
            depth=d.output["distance_to_image_plane"][0].squeeze()
            seg=d.output["instance_id_segmentation_fast"][0].squeeze()
            rgb=d.output["rgb"][0,:,:,:3];info=d.info
            if isinstance(info,list):info=info[0]
            labels=info["instance_id_segmentation_fast"].get("idToLabels",{})
            if isinstance(labels,str):labels=json.loads(labels)
            prefix=f"/World/envs/env_{e:06d}/Object"
            target=torch.zeros_like(seg,dtype=torch.bool)
            for key,v in labels.items():
                if prefix in str(v):target|=seg==int(key)
            yx=torch.nonzero(target&torch.isfinite(depth)&(depth>.03)&(depth<3.),as_tuple=False)
            if len(yx)<32:continue
            y,x=yx.unbind(1);z=depth[y,x];K=d.intrinsic_matrices[0]
            xyz=torch.stack(((x-K[0,2])*z/K[0,0],(y-K[1,2])*z/K[1,1],z),1)
            xyz=xyz@matrix_from_quat(d.quat_w_ros[0]).T+d.pos_w[0]-self.o[i]
            lo[i]=xyz.amin(0);hi[i]=xyz.amax(0)
            j=torch.randint(len(yx),(points,),device=dev,generator=self.gen)
            cloud[i]=torch.cat((xyz[j],rgb[y[j],x[j]].float()/255.),1);good[i]=True
        p,q,_=self.ctl.tcp_pose()
        prop=torch.cat((self.robot.data.joint_pos[:,self.ctl.arm_ids],self.robot.data.joint_vel[:,self.ctl.arm_ids],p-self.o,q,torch.full((n,1),1-k/self.a.horizon,device=dev)),1)
        return cloud,prop,good,lo,hi
    @torch.no_grad()
    def interaction(self,act,requested,lo,hi,folder):
        api=self.api;n=self.n;dev=self.device
        # Continuous contact direction, height, stroke and tangential offset.
        # The same sweep can translate, rotate or tip an object; no flip reward.
        theta=math.pi*act[:,0];d=torch.stack((theta.cos(),theta.sin(),torch.zeros_like(theta)),1)
        tangent=torch.stack((-d[:,1],d[:,0],torch.zeros_like(theta)),1)
        extent=(hi-lo).clamp_min(.005);center=(lo+hi)*.5+self.o
        radius=(extent[:,:2]*.5*d[:,:2].abs()).sum(1)
        near=center-d*(radius+.065)[:,None]
        near[:,2]=(lo[:,2]+extent[:,2]*(.50+.35*act[:,1])).clamp(.024,.23) # allow low-profile objects; tensor clearance still enforced
        high=near.clone();high[:,2]=torch.maximum(hi[:,2]+.10,torch.full_like(theta,.25)).clamp_max(.38)
        stroke=.04+.07*(act[:,2]+1)/2
        end=near+d*(radius*2+stroke)[:,None]+tangent*(.03*act[:,3])[:,None]
        end[:,0]=torch.maximum(torch.minimum(end[:,0],self.o[:,0]+.95),self.o[:,0]+.22)
        end[:,1]=torch.maximum(torch.minimum(end[:,1],self.o[:,1]+.28),self.o[:,1]-.28)
        before=api.world_pose();stages=[]
        api.jaw(0.,requested)
        for _ in range(80):api.physics()
        live,z=api.phase("ppo_high",high,api.down,requested,90);stages.append(z)
        live,z=api.phase("ppo_contact",near,api.down,live,75);stages.append(z)
        live,z=api.phase("ppo_sweep",end,api.down,live,110);stages.append(z)
        completed=live.clone()
        p,q,_=self.ctl.tcp_pose();ret=p.clone();ret[:,2]=torch.maximum(ret[:,2],torch.full_like(theta,.29))
        # Attempt recovery even after a rejected contact/sweep; safety checks
        # are still performed by the shared tensor executor.
        live,z=api.phase("ppo_retreat",ret,q.clone(),requested,75);stages.append(z)
        live,z=api.phase("ppo_home",api.home_p,api.down,live,100);stages.append(z)
        api.jaw(.04)
        settled,report=api.wait_settled(live)
        after=api.local_pose()
        inside=torch.isfinite(after).all(1)&(after[:,0]>.17)&(after[:,0]<1.12)&(after[:,1].abs()<.34)&(after[:,2]>-.04)
        lost=requested&~inside
        ok=requested&completed&settled&inside
        api.write(folder,dict(stages=stages,settling=report,contact_start_local=(near-self.o).cpu().tolist(),sweep_end_local=(end-self.o).cpu().tolist(),approach_direction=d.cpu().tolist(),completed=completed.cpu().tolist(),ready=ok.cpu().tolist(),lost=lost.cpu().tolist(),shift_m=(api.world_pose()[:,:3]-before[:,:3]).norm(dim=1).cpu().tolist(),rotation_rad=orientation_error(api.world_pose()[:,3:7],before[:,3:7]).norm(dim=1).cpu().tolist()))
        return ok,lost
    def train(self,r,records,folder,rng,policy_mode="ppo"):
        if policy_mode not in ("ppo","random"):raise ValueError("Unknown policy mode")
        learning=policy_mode=="ppo"
        # Separate RNG for the random control, including observation sampling.
        old_gen=self.gen
        if not learning:self.gen=torch.Generator(device=self.device).manual_seed(self.a.seed+10007*r+931)
        a=self.a;api=self.api;n=self.n;dev=self.device
        by={b["env"]:b for b in records if b["source"]=="random_drop"}
        selected=[by.get(e) for e in self.ri]
        requested=self.mask([b is not None for b in selected])
        if not bool(requested.any()):
            self.gen=old_gen
            return [],None
        folder.mkdir(parents=True,exist_ok=True)
        pattern="*_random_interaction/video_metadata.json" if a.interaction_collect_only else "*_ppo/video_metadata.json"
        if (learning or a.interaction_collect_only) and api.case.enabled and len(list(api.case.root.glob(pattern)))<a.case_ppo_rounds:
            api.case.start(folder.name,torch.where(requested)[0].cpu().tolist())
        init=api.world_pose()
        for i,b in enumerate(selected):
            if b is not None:init[i]=self.t(b["pose_local"]);init[i,:3]+=self.o[i]
        # Independent matched episode initialization, not an interaction.
        api.reset(init,settle=80);ready,report=api.wait_settled(requested);now=api.world_pose()
        ready&=((now[:,:3]-init[:,:3]).norm(dim=1)<.003)&(orientation_error(now[:,3:7],init[:,3:7]).norm(dim=1)<math.radians(3))
        api.write(folder/"initial_settling.json",dict(settling=report,replay_ok=ready.cpu().tolist(),state_ids=[b["state_id"] if b else None for b in selected]))
        active=ready.clone();pending=torch.zeros_like(active);lost=torch.zeros_like(active);unknown=torch.zeros_like(active)
        interaction_count=torch.zeros(n,dtype=torch.long,device=dev);last_step=torch.full((n,),-1,dtype=torch.long,device=dev)
        buf=[]
        action_log=[]
        transitions=[]
        control_failure=torch.zeros_like(active)
        random_steps=torch.randint(1,a.horizon+1,(n,),device=dev,generator=self.gen) if not learning else None
        for k in range(a.horizon):
            if not bool(active.any()):break
            with torch.no_grad():
                cloud,prop,visible,lo,hi=self.observe(active,k)
                unknown|=active&~visible;active&=visible
                if not bool(active.any()):break
                m=active.clone();mode,d,val=self.model(cloud,prop)
                if learning:
                    g=(torch.rand(n,device=dev,generator=self.gen)<mode.probs).float()
                    z=d.loc+d.scale*torch.randn(d.loc.shape,device=dev,generator=self.gen)
                    act=z.tanh()
                else:
                    g=(k>=random_steps).float()
                    act=torch.rand((n,4),device=dev,generator=self.gen)*2-1
                    z=torch.atanh(act.clamp(-.9999,.9999))
                lp=self.model.logp(mode,d,g,z)
                grasp=m&g.bool();interact=m&~g.bool()
                pending|=grasp;last_step[m]=k
                reward=-.01*interact.float();interaction_count+=interact.long()
                if bool(interact.any()):
                    ok,failed_out=self.interaction(act,interact,lo,hi,folder/f"interaction_{k:02d}.json")
                    lost|=failed_out;control_failure|=interact&~ok&~failed_out;active=ok
                    if a.interaction_collect_only:
                        # Keep every attempted transition, even if motion or sensing failed.
                        after_cloud,after_prop,after_visible,_,_=self.observe(ok,k+1)
                        ids=torch.where(interact)[0]
                        detail=json.loads((folder/f"interaction_{k:02d}.json").read_text())
                        ii=ids.cpu().numpy()
                        transitions.append(dict(env_index=ii,step=np.full(len(ids),k),shift_m=np.asarray(detail["shift_m"],dtype=np.float32)[ii],rotation_rad=np.asarray(detail["rotation_rad"],dtype=np.float32)[ii],contact_start_local=np.asarray(detail["contact_start_local"],dtype=np.float32)[ii],sweep_end_local=np.asarray(detail["sweep_end_local"],dtype=np.float32)[ii],motion_completed=np.asarray(detail["completed"],dtype=bool)[ii],cloud=cloud[ids].cpu().numpy().astype(np.float16),prop=prop[ids].cpu().numpy(),action=act[ids].cpu().numpy(),next_cloud=after_cloud[ids].cpu().numpy().astype(np.float16),next_prop=after_prop[ids].cpu().numpy(),next_visible=after_visible[ids].cpu().numpy(),motion_ready=ok[ids].cpu().numpy(),lost=failed_out[ids].cpu().numpy()))
                else:active=torch.zeros_like(active)
                action_log.append(dict(step=k,env_ids=self.ri,active=m.cpu().tolist(),grasp=grasp.cpu().tolist(),interaction=interact.cpu().tolist(),action=act.cpu().tolist()))
                buf.append(dict(cloud=cloud,prop=prop,g=g,z=z,lp=lp,val=val,reward=reward,mask=m,cont=active.clone()))
        # A grasp is the terminal task action; at budget expiry try it once.
        pending|=active
        with torch.no_grad():
            settled,report=api.wait_settled(pending);control_failure|=pending&~settled
            children,_=api.evaluate(folder,settled,"ppo_terminal",[b["state_id"] if b else None for b in selected],a.seed+r*1000,report)
        found={b["env"]:b for b in children}
        success=self.mask([e in found and found[e].get("episode_physical_success",found[e]["physical_success"]) for e in self.ri])&ready
        known=self.mask([e in found and found[e].get("episode_known",found[e]["label"] in ("POSITIVE","HARD_BOUNDED","NO_ELIGIBLE_CANDIDATE")) for e in self.ri])
        task_observed=self.mask([e in found and found[e].get("episode_task_observed",found[e].get("episode_known",False)) for e in self.ri])
        unknown|=settled&~task_observed
        eligible=ready&(task_observed|lost|control_failure)&~unknown
        if buf:
            for k,b in enumerate(buf):
                terminal=last_step==k
                b["reward"]+=terminal.float()*(10.*success.float()-1.*lost.float())
            rews=torch.stack([b["reward"] for b in buf]);vals=torch.stack([b["val"] for b in buf])
            adv=torch.zeros_like(rews);gae=torch.zeros(n,device=dev)
            for k in reversed(range(len(buf))):
                cont=buf[k]["cont"].float() if k+1<len(buf) else torch.zeros_like(gae)
                nv=vals[k+1] if k+1<len(buf) else torch.zeros_like(gae)
                gae=rews[k]+.99*nv*cont-vals[k]+.99*.95*cont*gae;adv[k]=gae
            returns=(adv+vals).flatten();adv=adv.flatten()
            mask=torch.stack([b["mask"] for b in buf])&eligible[None]
            ix=torch.where(mask.flatten())[0]
            if len(ix)>1:adv=(adv-adv[ix].mean())/adv[ix].std(unbiased=False).clamp_min(1e-6)
            stack=lambda key:torch.cat([b[key] for b in buf])
            cloud,prop,g,z,lp=map(stack,("cloud","prop","g","z","lp"))
            losses=[]
            if len(ix) and learning:
                with torch.enable_grad():
                    for _ in range(4):
                        for j in ix[torch.randperm(len(ix),device=dev,generator=self.gen)].split(64):
                            mode,d,v=self.model(cloud[j],prop[j])
                            ratio=(self.model.logp(mode,d,g[j],z[j])-lp[j]).clamp(-20,20).exp()
                            entropy=mode.entropy()+(1-mode.probs)*d.entropy().sum(1)
                            loss=-torch.minimum(ratio*adv[j],ratio.clamp(.8,1.2)*adv[j]).mean()+.5*(v-returns[j]).square().mean()-.001*entropy.mean()
                            if not torch.isfinite(loss):raise RuntimeError("Nonfinite PPO loss")
                            self.optim.zero_grad();loss.backward();nn.utils.clip_grad_norm_(self.model.parameters(),.5);self.optim.step();losses.append(float(loss.detach()))
                self.updates+=1;self.samples+=int(len(ix));self.visual.samples+=int(len(ix))
            count=int(len(ix)) if learning else 0
            if a.visual_archive=="all" and len(ix) and not a.interaction_collect_only:
                # Store on-policy observations locally, not in GitHub. Random
                # controls are never fed to PPO as off-policy samples.
                np.savez_compressed(folder/"rollout_samples.npz",cloud=cloud[ix].cpu().numpy().astype(np.float16),prop=prop[ix].cpu().numpy(),grasp=g[ix].cpu().numpy(),latent_action=z[ix].cpu().numpy(),returns=returns[ix].cpu().numpy(),env_index=(ix%n).cpu().numpy(),decision_index=(ix//n).cpu().numpy(),policy_mode=policy_mode)
        else:losses=[];count=0
        direct=self.mask([bool(b and b.get("episode_physical_success",b["physical_success"])) for b in selected])
        direct_known=self.mask([bool(b and b.get("episode_known",b["label"] in ("POSITIVE","HARD_BOUNDED","NO_ELIGIBLE_CANDIDATE"))) for b in selected])
        paired=ready&direct_known&known&~unknown
        end_to_end=ready
        direct_task=self.mask([bool(b and b.get("episode_task_observed",b.get("episode_known",False))) for b in selected])
        observed_pair=ready&direct_task&eligible
        rec=dict(protocol=PROTOCOL,policy_mode=policy_mode,training=learning,round=r,updates=self.updates,ppo_samples=count,cumulative_ppo_samples=self.samples,visual_samples_this_update=count,archived_visual_samples_this_update=(int(len(ix)) if buf and a.visual_archive=="all" and not a.interaction_collect_only else 0),requested_rollouts=int(requested.sum()),valid_rollouts=int(ready.sum()),initial_reset_fail=int((requested&~ready).sum()),physical_success=int(success.sum()),direct_baseline_success=int((direct&ready).sum()),eligible_rollouts=int(eligible.sum()),terminal_unknown=int((ready&~eligible).sum()),paired_known=int(paired.sum()),paired_direct_success=int((paired&direct).sum()),paired_ppo_success=int((paired&success).sum()),rescued=int((paired&~direct&success).sum()),regressed=int((paired&direct&~success).sum()),interaction_success=int((success&(interaction_count>0)).sum()),interaction_rescued=int((observed_pair&~direct&success&(interaction_count>0)).sum()),interaction_trials=int((ready&(interaction_count>0)).sum()),control_failures=int(control_failure.sum()),paired_end_to_end=int(end_to_end.sum()),paired_end_to_end_direct=int((end_to_end&direct).sum()),paired_end_to_end_policy=int((end_to_end&success).sum()),paired_observed=int(observed_pair.sum()),paired_observed_direct=int((observed_pair&direct).sum()),paired_observed_policy=int((observed_pair&success).sum()),direct_choice=int((ready&pending&(interaction_count==0)).sum()),interaction_attempts=int(interaction_count.sum()),object_lost=int(lost.sum()),loss=float(np.mean(losses)) if losses else None,formal_ready=False)
        api.write(folder/"ppo_update.json",rec)
        api.write(folder/"episode_outcomes.json",dict(policy_mode=policy_mode,object_ids=self.ids,env_ids=self.ri,initial_state_ids=[b["state_id"] if b else None for b in selected],requested=requested.cpu().tolist(),ready=ready.cpu().tolist(),direct_baseline_success=direct.cpu().tolist(),direct_baseline_known=direct_known.cpu().tolist(),ppo_success=success.cpu().tolist(),eligible=eligible.cpu().tolist(),terminal_known=known.cpu().tolist(),task_observed=task_observed.cpu().tolist(),control_failure=control_failure.cpu().tolist(),unknown=unknown.cpu().tolist(),interaction_count=interaction_count.cpu().tolist(),lost=lost.cpu().tolist()))
        api.write(folder/"decision_actions.json",dict(policy_mode=policy_mode,actions=action_log))
        if a.interaction_collect_only and transitions:
            archive={k:np.concatenate([x[k] for x in transitions],axis=0) for k in transitions[0]}
            ids=archive["env_index"]
            archive.update(object_id=np.asarray(self.ids)[ids],initial_state_id=np.asarray([b["state_id"] if b else "" for b in selected])[ids],terminal_success=success.cpu().numpy()[ids],terminal_known=known.cpu().numpy()[ids],terminal_task_observed=task_observed.cpu().numpy()[ids],direct_success=direct.cpu().numpy()[ids],direct_known=direct_known.cpu().numpy()[ids],episode_eligible=eligible.cpu().numpy()[ids])
            valid=archive["motion_ready"]&archive["next_visible"]&~archive["lost"]
            changed=valid&((archive["shift_m"]>=.005)|(archive["rotation_rad"]>=math.radians(5)))
            archive.update(valid_transition=valid,meaningful_motion=changed,strict_paired_label=archive["direct_known"]&archive["terminal_known"],usable_terminal_label=archive["terminal_task_observed"])
            tmp=folder/"interaction_transitions.tmp.npz"
            np.savez_compressed(tmp,**archive);tmp.replace(folder/"interaction_transitions.npz")
            api.write(folder/"interaction_archive_summary.json",dict(transitions=len(ids),motion_completed=int(archive["motion_completed"].sum()),motion_ready=int(archive["motion_ready"].sum()),next_visible=int(archive["next_visible"].sum()),valid_transitions=int(valid.sum()),meaningful_motion=int(changed.sum()),valid_terminal_labeled=int((valid&archive["usable_terminal_label"]).sum()),valid_strict_paired=int((valid&archive["strict_paired_label"]).sum()),lost=int(archive["lost"].sum()),terminal_success_transitions=int(archive["terminal_success"].sum()),bytes=(folder/"interaction_transitions.npz").stat().st_size,note="Terminal labels apply to entire episode, not individual causal action. Invalid transitions retained with masks; no forced graspability labels.",training=False))
        print("RAL_SUCCESS_PPO_UPDATE" if learning else "RAL_RANDOM_INTERACTION_CONTROL",rec,flush=True)
        self.gen=old_gen
        return children,rec
