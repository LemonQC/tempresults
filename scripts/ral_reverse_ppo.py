#!/usr/bin/env python3
"""Goal-conditioned PPO pilot on the existing SR5 MJWarp JointEnv V4.

Compare random initialization and physical reverse initialization with identical
architecture, goal distribution, action space, reward and held-out evaluation.
Privileged object state is used for the first feasibility pilot; not vision policy.
Pose success is not physical grasp success; use ral_reverse_verify.py afterwards.
"""
import argparse
from pathlib import Path
import json
from collections import deque
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from ral_upstream_env_v4 import JointEnv, quatmat
from ral_reverse_bank import model_signature, pose_gap
from ral_sr5_v9_grasp_audit import dump, serial

class ActorCritic(nn.Module):
    def __init__(self,n):
        super().__init__()
        def net(k):
            return nn.Sequential(nn.Linear(n,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,k))
        self.actor=net(6)
        self.critic=net(1)
        self.logstd=nn.Parameter(torch.full((6,),-.7))
        nn.init.orthogonal_(self.actor[-1].weight,.01);nn.init.zeros_(self.actor[-1].bias)
    def distribution(self,x):
        return Normal(self.actor(x),self.logstd.clamp(-3.,1.).exp().expand(x.shape[0],-1))
    def value(self,x):
        return self.critic(x).squeeze(-1)
    @staticmethod
    def logp(dist,z):
        # Exact change-of-variables correction for tanh-squashed actions.
        return (dist.log_prob(z)-2*(np.log(2.)-z-torch.nn.functional.softplus(-2*z))).sum(-1)
    def sample(self,x,deterministic=False):
        d=self.distribution(x)
        z=d.mean if deterministic else d.sample()
        return z,z.tanh(),self.logp(d,z),self.value(x)

class Task:
    def __init__(self,a,z,bank_config):
        self.a=a
        self.e=JointEnv(a,z);e=self.e
        self.n=e.n;self.device=e.device;self.free=e.free
        if model_signature(e.m)!=str(z["signature"].item()):
            raise RuntimeError("CPU bank / GPU model signature mismatch; do not mix physics")
        self.pos_tol=float(bank_config["pos_tol"])
        self.rot_tol=float(bank_config["rot_tol"])
        self.rot_rad=np.radians(self.rot_tol)
        self.dt=e.dt*e.substeps
        self.all=torch.ones(self.n,dtype=torch.bool,device=e.device)
        self.goal=e.t(np.repeat(z["goals"][:1],self.n,axis=0))
        self.origin=e.t(np.zeros((self.n,3)))
        self.age=torch.zeros(self.n,dtype=torch.long,device=e.device)
        self.hold=torch.zeros_like(self.age)
        self.touch=torch.zeros_like(self.all)
        self.last=e.t(np.zeros((self.n,6)))
        self.rng=np.random.default_rng(a.seed+19)
        self.z=z
    def gap(self,q,goal):
        p=(q[:,self.free:self.free+3]-goal[:,self.free:self.free+3]).norm(dim=1)
        q1=q[:,self.free+3:self.free+7];q2=goal[:,self.free+3:self.free+7]
        q1=q1/q1.norm(dim=1,keepdim=True).clamp_min(1e-8)
        q2=q2/q2.norm(dim=1,keepdim=True).clamp_min(1e-8)
        r=2*torch.acos((q1*q2).sum(1).abs().clamp(0.,1.))
        return p,r
    @torch.no_grad()
    def gate(self,arr):
        """CPU stable states are still checked on the actual GPU backend.
        JointEnv.reset deliberately resets velocities; no object edits during rollout.
        """
        e=self.e
        good=[];records=[]
        for offset in range(0,len(arr),self.n):
            x=arr[offset:offset+self.n];k=len(x)
            pad=np.concatenate([x,np.repeat(x[:1],self.n-k,axis=0)])
            initial=e.t(pad)
            e.reset(self.all,initial)
            live=self.all.clone();e.jaw_target.zero_()
            # Track maximum deviation over the full passive two-second interval.
            max_p=torch.zeros(self.n,device=e.device)
            max_r=max_p.clone()
            max_lin=max_p.clone();max_ang=max_p.clone()
            for i in range(int(np.ceil(2./self.dt))):
                nf,col,_,_=e.physics(initial[:,e.qa],e.substeps//e.chunk,live,allow=False)
                live&=~(nf|col);live&=e.inside()
                p,r=self.gap(e.Q,initial)
                max_p=torch.maximum(max_p,p);max_r=torch.maximum(max_r,r)
                if i*self.dt>=1.5:
                    v=e.V[:,e.ov:e.ov+6]
                    max_lin=torch.maximum(max_lin,v[:,:3].norm(dim=1))
                    max_ang=torch.maximum(max_ang,v[:,3:].norm(dim=1))
            ok=live&(max_p<=.003)&(max_r<=np.radians(3.))&(max_lin<.015)&(max_ang<.10)
            for j in range(k):
                rec=dict(index=offset+j,accepted=bool(ok[j].item()),max_position_m=float(max_p[j].item()),
                         max_angle_deg=float(np.degrees(max_r[j].item())),max_linear=float(max_lin[j].item()),
                         max_angular=float(max_ang[j].item()))
                records.append(rec)
                if rec["accepted"]:good.append(offset+j)
        return np.array(good,dtype=int),records

    def prepare(self,out):
        z=self.z;records={};idx={}
        for key in ("goals","random_pool","reverse_pool","eval_pool"):
            idx[key],records[key]=self.gate(z[key])
        # Same goal distribution in BOTH modes. Drop only goals for which a
        # reverse start and an independent random start exist under GPU gate.
        eligible=[];self.reverse_choices={};self.random_choices={}
        for g in idx["goals"]:
            rv=np.array([i for i in idx["reverse_pool"] if z["goal_ids"][i]==g],dtype=int)
            rr=np.array([i for i in idx["random_pool"]
                         if self.not_goal(z["random_pool"][i],z["goals"][g])],dtype=int)
            if len(rv) and len(rr):
                eligible.append(int(g));self.reverse_choices[int(g)]=rv;self.random_choices[int(g)]=rr
        self.eligible=np.asarray(eligible,dtype=int)
        # Deterministic held-out pairing; same across both training modes/seeds.
        rng=np.random.default_rng(80437)
        self.eval_pairs=[]
        for i in idx["eval_pool"]:
            possible=[g for g in eligible if self.not_goal(z["eval_pool"][i],z["goals"][g])]
            if possible:self.eval_pairs.append((int(i),int(rng.choice(possible))))
        report=dict(eligible_goal_ids=eligible,pool_accepted={k:len(v) for k,v in idx.items()},
                    evaluation_pairs=self.eval_pairs,checks=records,
                    status="READY" if eligible and self.eval_pairs else "GPU_GATE_FAILED")
        dump(out/"gpu_gate.json",report)
        print("REVERSE_GPU_GATE",json.dumps({k:v for k,v in report.items() if k!="checks"}),flush=True)
        if not eligible or not self.eval_pairs:
            raise RuntimeError("GPU passive gate / common goal bank insufficient; see gpu_gate.json")
    def not_goal(self,x,g):
        p,r=pose_gap(x,g,self.free)
        return p>self.pos_tol or r>self.rot_tol

    def sample(self,k,progress):
        z=self.z
        ids=self.rng.choice(self.eligible,size=k)
        xs=[]
        for g in ids:
            g=int(g)
            use_reverse=self.a.mode=="reverse" and self.rng.random()<self.a.reverse_fraction
            if use_reverse:
                ix=self.reverse_choices[g]
                # Expand the difficulty percentile monotonically; keep some
                # easier states throughout training. No reverse action labels.
                sort=ix[np.argsort(z["reverse_difficulty"][ix])]
                count=max(1,int(np.ceil(len(sort)*min(1.,.25+1.5*progress))))
                xs.append(z["reverse_pool"][self.rng.choice(sort[:count])])
            else:xs.append(z["random_pool"][self.rng.choice(self.random_choices[g])])
        return np.asarray(xs),z["goals"][ids]
    def reset(self,mask,x,g):
        e=self.e
        if not bool(mask.any()):return
        e.reset(mask,x)
        self.goal.copy_(torch.where(mask[:,None],g,self.goal))
        self.origin.copy_(torch.where(mask[:,None],e.object_pos(),self.origin))
        self.age.masked_fill_(mask,0);self.hold.masked_fill_(mask,0)
        self.touch.masked_fill_(mask,False);self.last.masked_fill_(mask[:,None],0.)
        # Jaw closure occurs at home in the first control interval, as in V5.
        e.jaw_target.masked_fill_(mask[:,None],0.)
    def reset_training(self,mask,progress):
        k=int(mask.sum().item())
        if not k:return
        x,g=self.sample(k,progress)
        xx=self.e.Q.clone();gg=self.goal.clone()
        xx[mask]=self.e.t(x);gg[mask]=self.e.t(g)
        self.reset(mask,xx,gg)
    def obs(self):
        e=self.e;q=e.Q[:,e.qa];p,R,_=e.chain.fk(q)
        oq=e.Q[:,self.free+3:self.free+7];gq=self.goal[:,self.free+3:self.free+7]
        op=e.object_pos();gp=self.goal[:,self.free:self.free+3]
        rot=quatmat(oq);grot=quatmat(gq)
        x=torch.cat((q/np.pi,e.V[:,e.va]/3.,p/.5,R.flatten(1),
            op/.5,(op-p)/.3,(gp-op)/.2,rot.flatten(1),grot.flatten(1),
            e.V[:,e.ov:self.e.ov+6],self.last,self.touch[:,None].float(),
            self.hold[:,None].float()/max(1.,.5/self.dt),self.age[:,None].float()/self.a.horizon),1)
        return torch.nan_to_num(x,nan=0.,posinf=10.,neginf=-10.).clamp(-10,10)
    def potential(self):
        e=self.e
        p,r=self.gap(e.Q,self.goal)
        tcp,_,_=e.chain.fk(e.Q[:,e.qa])
        reach=(tcp-e.object_pos()).norm(dim=1)
        return -p/.10-r/np.pi-.25*reach/.20
    @torch.no_grad()
    def step(self,u,live):
        e=self.e
        old=self.potential()
        q=e.Q[:,e.qa].clone();_,_,J=e.chain.fk(q)
        delta=torch.cat((u[:,:3]*self.a.pos_step,u[:,3:]*self.a.rot_step),1)
        W=e.t([1,1,1,.25,.25,.25])
        JW=J*W[None,:,None]
        mat=JW@JW.transpose(-1,-2)+.025**2*e.chain.I6
        sol=torch.linalg.solve_ex(mat,(delta*W)[...,None],check_errors=False).result
        dq=torch.nan_to_num((JW.transpose(-1,-2)@sol).squeeze(-1)).clamp(-.15,.15)
        ref=(q+dq).maximum(e.chain.lo).minimum(e.chain.hi)
        e.jaw_target.zero_()
        nf,col,touch,_=e.physics(ref,e.substeps//e.chunk,live)
        self.touch|=touch&live;self.age+=live.long()
        self.last.copy_(torch.where(live[:,None],u,self.last))
        p,r=self.gap(e.Q,self.goal)
        v=e.V[:,e.ov:e.ov+6]
        invalid=live&(nf|col|~e.inside()|~e.finite())
        ready=live&~invalid&(p<=self.pos_tol)&(r<=self.rot_rad)&(v[:,:3].norm(dim=1)<.015)&(v[:,3:].norm(dim=1)<.10)&self.touch
        self.hold.copy_(torch.where(ready,self.hold+1,torch.zeros_like(self.hold)))
        success=ready&(self.hold>=int(np.ceil(.5/self.dt)))
        timeout=live&~invalid&~success&(self.age>=self.a.horizon)
        done=invalid|success|timeout
        reward=(self.potential()-old).clamp(-2.,2.)-.01-.005*u.square().sum(1)
        reward=torch.where(invalid,-4.,reward+5.*success.float())
        reward=torch.where(live,torch.nan_to_num(reward,nan=-4.),0.)
        return reward,done,success,invalid,timeout

@torch.no_grad()
def evaluate(task,net,out):
    e=task.e;z=task.z;results=[];end_q=[];start_q=[];goal_q=[]
    for k in range(0,len(task.eval_pairs),task.n):
        batch=task.eval_pairs[k:k+task.n];n=len(batch)
        padded=batch+[batch[0]]*(task.n-n)
        x=np.asarray([z["eval_pool"][i] for i,g in padded])
        g=np.asarray([z["goals"][g] for i,g in padded])
        task.reset(task.all,e.t(x),e.t(g))
        active=torch.arange(task.n,device=e.device)<n
        total=torch.zeros(task.n,device=e.device)
        rows=[None]*n
        for _ in range(task.a.horizon):
            _,u,_,_=net.sample(task.obs(),deterministic=True)
            r,done,succ,invalid,timeout=task.step(u,active)
            total+=r
            for j in (done&active).nonzero().flatten().tolist():
                p,ang=task.gap(e.Q,task.goal)
                idx,gid=batch[j]
                row=dict(eval_index=idx,goal_id=gid,goal_reached=bool(succ[j].item()),
                         invalid=bool(invalid[j].item()),timeout=bool(timeout[j].item()),
                         touched=bool(task.touch[j].item()),steps=int(task.age[j].item()),
                         reward=float(total[j].item()),position_error_m=float(p[j].item()),
                         rotation_error_deg=float(np.degrees(ang[j].item())))
                rows[j]=(row,e.Q[j].detach().cpu().numpy().copy(),x[j],g[j])
            active&=~done
            if not bool(active.any()):break
        if any(x is None for x in rows):raise RuntimeError("evaluation incomplete")
        for row,q,x,g in rows:
            results.append(row);end_q.append(q);start_q.append(x);goal_q.append(g)
    np.savez_compressed(out/"eval_poses.npz",start_qpos=start_q,end_qpos=end_q,goal_qpos=goal_q)
    report=dict(protocol="held_out_goal_pose_evaluation_not_physical_grasp",
                episodes=len(results),goal_reached=sum(x["goal_reached"] for x in results),
                invalid=sum(x["invalid"] for x in results),results=results)
    dump(out/"eval_summary.json",report)
    print("REVERSE_EVAL",json.dumps({k:v for k,v in report.items() if k!="results"}),flush=True)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank",required=True,type=Path)
    p.add_argument("--mode",required=True,choices=["random","reverse"])
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--seed",type=int,default=31)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--envs",type=int,default=32)
    p.add_argument("--updates",type=int,default=100)
    p.add_argument("--steps",type=int,default=32)
    p.add_argument("--horizon",type=int,default=100)
    p.add_argument("--epochs",type=int,default=4)
    p.add_argument("--minibatch",type=int,default=256)
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--reverse-fraction",type=float,default=.8)
    p.add_argument("--pos-step",type=float,default=.03)
    p.add_argument("--rot-step",type=float,default=.08)
    p.add_argument("--servo-profile",choices=["retuned"],default="retuned")
    p.add_argument("--collision-mode",choices=["interaction","official","strict"],default="interaction")
    p.add_argument("--deep-contact-m",type=float,default=.008)
    p.add_argument("--no-graph",action="store_true")
    p.add_argument("--gate-only",action="store_true")
    a=p.parse_args()
    if not 0<=a.reverse_fraction<=1 or min(a.envs,a.updates,a.steps,a.horizon,a.epochs,a.minibatch)<1:
        p.error("invalid training parameters")
    a.out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(a.seed);np.random.seed(a.seed)
    cfg=json.loads((a.bank.parent.parent/"config.json").read_text())
    with np.load(a.bank,allow_pickle=False) as f:z={k:f[k] for k in f.files}
    if not all(len(z[k]) for k in ("goals","random_pool","reverse_pool","eval_pool")):
        raise RuntimeError("Incomplete bank; no training from empty or synthetic placeholders")
    dump(a.out/"config.json",{**vars(a),"out":str(a.out),"bank":str(a.bank),"bank_config":cfg,
                           "model_signature":str(z["signature"].item())})
    task=Task(a,z,cfg);e=task.e
    task.prepare(a.out)
    if a.gate_only:return 0
    task.reset_training(task.all,0.)
    net=ActorCritic(task.obs().shape[1]).to(e.device)
    opt=torch.optim.Adam(net.parameters(),lr=a.lr,eps=1e-5)
    gamma=.99;lam=.95;history=[];recent=deque(maxlen=100)
    running=torch.zeros(a.envs,device=e.device)
    for update in range(a.updates):
        X=[];Z=[];L=[];V=[];R=[];D=[]
        n_done=n_success=n_invalid=n_touch=0
        progress=update/max(1,a.updates-1)
        for _ in range(a.steps):
            with torch.no_grad():
                x=task.obs();z0,u,lp,val=net.sample(x)
                r,done,success,invalid,timeout=task.step(u,task.all)
                running+=r
                n_done+=int(done.sum());n_success+=int(success.sum());n_invalid+=int(invalid.sum())
                n_touch+=int((done&task.touch).sum())
                recent.extend(running[done].tolist());running.masked_fill_(done,0.)
                X.append(x);Z.append(z0);L.append(lp);V.append(val);R.append(r);D.append(done)
                task.reset_training(done,progress)
        with torch.no_grad():
            last=net.value(task.obs());adv=torch.zeros_like(last);A=[]
            # Finite-horizon task: timeout is terminal; no cross-episode bootstrap.
            for t in reversed(range(a.steps)):
                cont=(~D[t]).float()
                nextv=last if t==a.steps-1 else V[t+1]
                delta=R[t]+gamma*nextv*cont-V[t]
                adv=delta+gamma*lam*cont*adv;A.append(adv)
            A=torch.stack(A[::-1]);ret=A+torch.stack(V)
            adv=A.flatten();adv=(adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
            x=torch.cat(X);z0=torch.cat(Z);oldlp=torch.cat(L);returns=ret.flatten()
        losses=[]
        for _ in range(a.epochs):
            for ids in torch.randperm(len(x),device=e.device).split(a.minibatch):
                d=net.distribution(x[ids]);new=net.logp(d,z0[ids])
                ratio=(new-oldlp[ids]).clamp(-20.,20.).exp()
                actor=-torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids]).mean()
                critic=.5*(net.value(x[ids])-returns[ids]).square().mean()
                # Entropy proxy of unsquashed Gaussian; same for both modes.
                entropy=d.entropy().sum(-1).mean()
                loss=actor+.5*critic-.002*entropy
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),.5);opt.step()
                losses.append(float(loss.detach()))
        row=dict(update=update,transitions=(update+1)*a.envs*a.steps,episodes=n_done,
                 goal_reached=n_success,invalid=n_invalid,episodes_touched=n_touch,
                 mean_episode_reward=float(np.mean(recent)) if recent else None,
                 mean_loss=float(np.mean(losses)))
        history.append(row);print("REVERSE_PPO",json.dumps(row),flush=True)
        dump(a.out/"training_history.json",history)
        if (update+1)%20==0 or update+1==a.updates:
            torch.save(dict(model=net.state_dict(),obs_dim=x.shape[1],update=update),
                       a.out/"policy.pt")
    evaluate(task,net,a.out)
    return 0
if __name__=="__main__":
    raise SystemExit(main())
