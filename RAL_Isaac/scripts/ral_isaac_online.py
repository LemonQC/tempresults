"""Online collection + shared PPO + dual RGB-D student (development pilot)."""
import math,time
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from ral_isaac_sr5_control import quat_apply,quat_inv,quat_mul,orientation_error
from ral_isaac_visual_student import VisualRollout

class AC(nn.Module):
    def __init__(self,d):
        super().__init__()
        def net(k):return nn.Sequential(nn.Linear(d,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,k))
        self.actor=net(6);self.critic=net(1);self.logstd=nn.Parameter(torch.full((6,),-.5))
        nn.init.orthogonal_(self.actor[-1].weight,.01);nn.init.zeros_(self.actor[-1].bias)
    def dist(self,x):return Normal(self.actor(x),self.logstd.clamp(-3.,1.).exp().expand(x.shape[0],-1))
    def value(self,x):return self.critic(x).squeeze(-1)
    @staticmethod
    def logp(d,z):return (d.log_prob(z)-2*(math.log(2.)-z-torch.nn.functional.softplus(-2*z))).sum(-1)

class Online:
    def __init__(self,a,sim,robot,ctl,ri,o,cameras,dt,rows,corners,api):
        self.a=a;self.robot=robot;self.ctl=ctl;self.ri=ri.cpu().tolist();self.o=o
        self.rows=rows;self.corners=corners;self.api=api;self.n=len(rows);self.device=robot.device
        self.ids=[r["object_id"] for r in rows]
        self.visual=VisualRollout(a,sim,robot,ctl,ri,o,cameras,dt)
        self.model=AC(self.obs(torch.zeros((self.n,6),device=self.device)).shape[1]).to(self.device)
        self.optim=torch.optim.Adam(self.model.parameters(),lr=a.policy_lr)
        self.updates=0;self.samples=0
        self.ckdir=a.out/"online_checkpoints";self.ckdir.mkdir(exist_ok=True)
    def t(self,x):return torch.as_tensor(x,dtype=torch.float32,device=self.device)
    def gravity(self,q):return quat_apply(quat_inv(q),self.t([0.,0.,1.]).expand(q.shape[0],-1))
    def obs(self,last):
        x=self.api.local_pose();p,q,_=self.ctl.tcp_pose()
        extent=self.corners.amax(1)-self.corners.amin(1)
        z=torch.cat((x[:,:3],self.gravity(x[:,3:7]),x[:,3:7],self.api.velocity(),p-self.o,p-x[:,:3]-self.o,q,
            self.robot.data.joint_pos[:,self.ctl.arm_ids],self.robot.data.joint_vel[:,self.ctl.arm_ids],extent,last),1)
        return torch.nan_to_num(z,nan=0.,posinf=0.,neginf=0.).clamp(-10.,10.)
    def load(self,r):
        ck=torch.load(self.ckdir/f"round_{r:07d}.pt",map_location=self.device,weights_only=False)
        self.model.load_state_dict(ck["model"]);self.optim.load_state_dict(ck["optimizer"]);self.visual.restore(ck)
        self.updates=ck["updates"];self.samples=ck["samples"]
    def save(self,r):
        path=self.ckdir/f"round_{r:07d}.pt";tmp=path.with_suffix(".tmp")
        torch.save(dict(model=self.model.state_dict(),optimizer=self.optim.state_dict(),updates=self.updates,samples=self.samples,
            **self.visual.checkpoint()),tmp);tmp.replace(path)
    def distance(self,x,goals):
        out=torch.zeros(self.n,device=self.device);g=self.gravity(x[:,3:7])
        for idx,q in goals.values():
            sup=(g[idx,None]-self.gravity(q)[None]).norm(dim=-1)
            rot=2*torch.acos((x[idx,3:7]@q.T).abs().clamp(0.,1.))/math.pi
            out[idx]=(sup+.15*rot).amin(1)
        return out
    def train(self,r,records,folder,rng):
        a=self.a;api=self.api;n=self.n;dev=self.device
        pos={};hard={}
        for b in records:
            if b["label"]=="POSITIVE":pos.setdefault(b["object_id"],[]).append(b)
            elif b["label"] in ("HARD_BOUNDED","NO_ELIGIBLE_CANDIDATE"):hard.setdefault(b["object_id"],[]).append(b)
        goals={}
        for oid,items in pos.items():
            idx=torch.tensor([i for i,x in enumerate(self.ids) if x==oid],dtype=torch.long,device=dev)
            if not len(idx):continue
            unique={}
            for b in items:
                q=np.asarray(b["pose_local"][3:7]);q=q if q[np.argmax(abs(q))]>=0 else -q
                unique.setdefault(tuple(np.rint(q/.045).astype(int)),b)
            goals[oid]=(idx,self.t([b["pose_local"][3:7] for b in unique.values()]))
        selected=[]
        for oid in self.ids:
            pool=hard.get(oid,[])
            selected.append(pool[int(rng.integers(len(pool)))] if pool and oid in goals and len(goals[oid][1])>=a.min_positive else None)
        requested=torch.tensor([b is not None for b in selected],device=dev)
        if not bool(requested.any()):
            print("RAL_ONLINE_WARMUP",r,"positive",sum(map(len,pos.values())),"difficult",sum(map(len,hard.values())),flush=True)
            return [],None
        folder.mkdir(parents=True,exist_ok=True)
        init=api.world_pose()
        for i,b in enumerate(selected):
            if b:
                init[i]=self.t(b["pose_local"]);init[i,:3]+=self.o[i]
        api.reset(init,settle=80);ready,settle=api.wait_settled(requested)
        now=api.world_pose()
        ready&=((now[:,:3]-init[:,:3]).norm(dim=1)<.003)&(orientation_error(now[:,3:7],init[:,3:7]).norm(dim=1)<math.radians(3))
        api.write(folder/"initial_settling.json",dict(settling=settle,replay_ok=ready.cpu().tolist(),state_ids=[b["state_id"] if b else None for b in selected]))
        start=api.world_pose();mn,mx=api.bounds(start);near=(mn+mx)*.5
        side=self.t(rng.choice([-1.,1.],size=n));near[:,1]=torch.where(side>0,mn[:,1]-.036,mx[:,1]+.036)
        near[:,2]=torch.maximum(mx[:,2]-.018,torch.full_like(side,.055))
        high=near.clone();high[:,2]=torch.maximum(mx[:,2]+.11,torch.full_like(side,.25))
        api.jaw(0.,ready)
        for _ in range(80):api.physics()
        ready,d1=api.phase("online_setup_high",high,api.down,ready,80)
        ready,d2=api.phase("online_setup_near",near,api.down,ready,70)
        now=api.world_pose()
        ready&=((now[:,:3]-start[:,:3]).norm(dim=1)<.008)&(orientation_error(now[:,3:7],start[:,3:7]).norm(dim=1)<.1)
        api.write(folder/"setup.json",dict(stages=[d1,d2],valid=ready.cpu().tolist()))
        if not bool(ready.any()):print("RAL_ONLINE_SETUP_REVIEW",r,flush=True);return [],None
        alive=ready.clone();last=torch.zeros((n,6),device=dev)
        buf=[];frames=[];teacher=[];executed=[];supervision=[]
        for k in range(a.horizon):
            with torch.no_grad():
                ob=self.obs(last);d=self.model.dist(ob);z=d.sample();act=z.tanh();lp=self.model.logp(d,z);val=self.model.value(ob)
                frames.append(self.visual.capture(last));teacher.append(d.mean.tanh().clone());executed.append(act.clone());supervision.append(ob.clone())
                p,q,_=self.ctl.tcp_pose();prev=api.local_pose();old=self.distance(prev,goals)
                gp=p+act[:,:3]*.018;rv=act[:,3:]*.12;angle=rv.norm(dim=1,keepdim=True)
                dq=torch.cat((torch.cos(angle/2),rv*torch.sin(angle/2)/angle.clamp_min(1e-8)),1);gq=quat_mul(dq,q)
                gp[:,0]=torch.maximum(torch.minimum(gp[:,0],self.o[:,0]+1.05),self.o[:,0]+.20)
                gp[:,1]=torch.maximum(torch.minimum(gp[:,1],self.o[:,1]+.32),self.o[:,1]-.32)
                gp[:,2]=gp[:,2].clamp(.04,.30);gp[:,2]+=(.006-api.clearance(gp,gq)).clamp_min(0.)
                mask=alive.clone();alive=api.servo(gp,gq,alive,a.substeps)
                new=api.local_pose();inside=torch.isfinite(new).all(1)&(new[:,0]>.17)&(new[:,0]<1.12)&(new[:,1].abs()<.34)&(new[:,2]>-.04)
                alive&=inside
                reward=1.5*(old-self.distance(new,goals))-.005*act.square().sum(1)
                reward=torch.where(mask,torch.nan_to_num(reward,nan=-2.)-2.*(~alive).float(),torch.zeros_like(reward))
                buf.append((ob,z,lp,val,reward,mask,alive.clone()));last=act
        # Never reset object pose between exploration and terminal observation.
        p,q,_=self.ctl.tcp_pose();up=p.clone();up[:,2]=torch.maximum(p[:,2],torch.full_like(p[:,2],.29))
        alive,dr=api.phase("online_retreat",up,q.clone(),alive,80)
        alive,dh=api.phase("online_home",api.home_p,api.down,alive,100)
        api.jaw(.04);settled,report=api.wait_settled(alive)
        terminal=self.visual.capture(last)
        api.write(folder/"terminal_retreat.json",dict(stages=[dr,dh],settling=report))
        children,_=api.evaluate(folder,settled,"ppo_terminal",[b["state_id"] if b else None for b in selected],a.seed+r*1000+999,report)
        found={b["env"]:b for b in children}
        success=torch.tensor([e in found and found[e]["label"]=="POSITIVE" for e in self.ri],device=dev)&ready
        known=torch.tensor([e in found and found[e]["label"] in ("POSITIVE","HARD_BOUNDED","NO_ELIGIBLE_CANDIDATE") for e in self.ri],device=dev)
        # Exclude unknown terminal execution from PPO and student updates for
        # whole episodes, rather than assigning a false grasp-negative.
        eligible=ready&(known|~buf[-1][6])
        buf[-1][4].add_(10.*success.float())
        rews=torch.stack([b[4] for b in buf]);vals=torch.stack([b[3] for b in buf]);adv=torch.zeros_like(rews);gae=torch.zeros(n,device=dev)
        for k in reversed(range(a.horizon)):
            cont=buf[k][6].float() if k+1<a.horizon else torch.zeros_like(gae)
            nv=vals[k+1] if k+1<a.horizon else torch.zeros_like(gae)
            gae=rews[k]+.99*nv*cont-vals[k]+.99*.95*cont*gae;adv[k]=gae
        returns=(adv+vals).flatten();adv=adv.flatten()
        ob=torch.cat([b[0] for b in buf]);lat=torch.cat([b[1] for b in buf]);lp0=torch.cat([b[2] for b in buf])
        mask=torch.stack([b[5] for b in buf])&eligible[None];idx=torch.where(mask.flatten())[0]
        if len(idx)>1:adv=(adv-adv[idx].mean())/adv[idx].std(unbiased=False).clamp_min(1e-6)
        losses=[];vis={}
        if len(idx):
            with torch.enable_grad():
                for _ in range(4):
                    for ix in idx[torch.randperm(len(idx),device=dev)].split(256):
                        d=self.model.dist(ob[ix]);ratio=(self.model.logp(d,lat[ix])-lp0[ix]).clamp(-20,20).exp()
                        loss=-torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix]).mean()+.5*(self.model.value(ob[ix])-returns[ix]).square().mean()-.001*d.entropy().sum(1).mean()
                        if not torch.isfinite(loss):raise RuntimeError("Nonfinite PPO loss")
                        self.optim.zero_grad();loss.backward();nn.utils.clip_grad_norm_(self.model.parameters(),.5);self.optim.step();losses.append(float(loss.detach()))
                shard=self.visual.folder/f"update_{r:07d}.npz"
                if shard.exists():shard.rename(shard.with_name(shard.stem+f".orphan_{time.time_ns()}.npz"))
                if bool((mask&torch.stack([f["valid"].any(-1) for f in frames])).any()):
                    vis=self.visual.train_archive(r,frames,teacher,executed,rews,mask,success,self.ids,[b["source"] if b else "inactive" for b in selected],torch.stack(supervision),terminal)
            self.updates+=1;self.samples+=len(idx)
        rec=dict(round=r,updates=self.updates,ppo_samples=int(len(idx)),cumulative_ppo_samples=self.samples,valid_rollouts=int(ready.sum()),physical_success=int(success.sum()),
            terminal_unknown=int((ready&~known).sum()),eligible_rollouts=int(eligible.sum()),loss=float(np.mean(losses)) if losses else None,
            goal_bins={oid:len(q) for oid,(_,q) in goals.items()},**vis)
        api.write(folder/"ppo_update.json",rec)
        print("RAL_ONLINE_UPDATE",rec,flush=True)
        return children,rec
