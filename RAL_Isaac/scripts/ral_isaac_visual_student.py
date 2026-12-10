"""Dual-view RGB-D point encoder and teacher-supervised student pilot.
Uses only rendered point coordinates/colors, camera calibration and robot
proprioception at inference. Simulator segmentation is privileged; deployment
requires a real target segmentation frontend. No CAD cloud substitution.
"""
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from isaaclab.utils.math import matrix_from_quat

class Student(nn.Module):
    def __init__(self,prop_dim=25):
        super().__init__()
        self.point=nn.Sequential(nn.Linear(6,32),nn.ReLU(),nn.Linear(32,64),nn.ReLU(),nn.Linear(64,96),nn.ReLU())
        self.embed=nn.Sequential(nn.Linear(192+prop_dim+2,128),nn.LayerNorm(128),nn.Tanh())
        self.gru=nn.GRU(128,128,num_layers=2)
        self.action=nn.Linear(128,6)
        self.gravity=nn.Linear(128,3)
    def forward(self,cloud,valid,prop,h=None):
        # T,B,2,P,6; per-view encodings preserve complementary viewpoints.
        x=self.point(cloud).amax(dim=-2)*valid[...,None].float()
        x=self.embed(torch.cat((x.flatten(-2),prop,valid.float()),-1))
        x,h=self.gru(x,h)
        return self.action(x).tanh(),self.gravity(x),h

class VisualRollout:
    def __init__(self,a,sim,robot,ctl,ri,o,cameras,dt):
        self.a=a;self.sim=sim;self.robot=robot;self.ctl=ctl
        self.ri=ri.cpu().tolist();self.o=o;self.cameras=cameras;self.dt=dt
        self.device=robot.device;self.n=len(self.ri)
        self.points=a.visual_points
        if self.points<32:raise ValueError("Too few visual points")
        self.model=Student().to(self.device)
        self.optim=torch.optim.Adam(self.model.parameters(),lr=3e-4)
        self.samples=0;self.dual_samples=0
        self.folder=a.out/"visual_shards";self.folder.mkdir(exist_ok=True)
        self.generator=torch.Generator(device=self.device).manual_seed(a.seed+818)
    @torch.no_grad()
    def capture(self,last):
        self.sim.render()
        n=self.n;p,q,_=self.ctl.tcp_pose()
        # Only robot proprioception (including FK from joint state) and previous
        # commanded action. No object state or simulator force in student input.
        prop=torch.cat((self.robot.data.joint_pos[:,self.ctl.arm_ids],
                       self.robot.data.joint_vel[:,self.ctl.arm_ids],
                       p-self.o,q,last),-1)
        cloud=torch.zeros((n,2,self.points,6),device=self.device)
        valid=torch.zeros((n,2),dtype=torch.bool,device=self.device)
        counts=torch.zeros((n,2),dtype=torch.long,device=self.device)
        intr=torch.zeros((n,2,3,3),device=self.device)
        extr=torch.zeros((n,2,7),device=self.device)
        for i,env in enumerate(self.ri):
            prefix=f"/World/envs/env_{env:06d}/Object"
            for v,name in enumerate(("external","wrist")):
                cam=self.cameras[env,name]
                cam.update(self.dt,force_recompute=True);d=cam.data
                depth=d.output["distance_to_image_plane"][0].squeeze()
                seg=d.output["instance_id_segmentation_fast"][0].squeeze()
                rgb=d.output["rgb"][0,:,:,:3]
                info=d.info
                if isinstance(info,list):info=info[0]
                labels=info["instance_id_segmentation_fast"].get("idToLabels",{})
                if isinstance(labels,str):labels=json.loads(labels)
                ids=[int(k) for k,x in labels.items() if prefix in str(x)]
                K=d.intrinsic_matrices[0];pos=d.pos_w[0];rot=d.quat_w_ros[0]
                intr[i,v]=K;extr[i,v]=torch.cat((pos-self.o[i],rot))
                mask=torch.isfinite(depth)&(depth>.03)&(depth<3.)
                target=torch.zeros_like(mask)
                for k in ids:target|=seg==k
                yx=torch.nonzero(mask&target,as_tuple=False)
                count=len(yx);counts[i,v]=count
                if count<16:continue
                ix=torch.randint(count,(self.points,),device=self.device,generator=self.generator)
                y,x=yx[ix].unbind(1);z=depth[y,x]
                xyz=torch.stack(((x-K[0,2])*z/K[0,0],(y-K[1,2])*z/K[1,1],z),1)
                xyz=xyz@matrix_from_quat(rot).T+pos-self.o[i]
                color=rgb[y,x].float()/255.
                cloud[i,v]=torch.cat((xyz,color),1)
                valid[i,v]=True
        return dict(cloud=cloud,valid=valid,counts=counts,prop=prop,intr=intr,extr=extr)
    def restore(self,ck):
        self.model.load_state_dict(ck["visual_model"])
        self.optim.load_state_dict(ck["visual_optimizer"])
        self.samples=ck.get("visual_samples",0);self.dual_samples=ck.get("dual_samples",0)
    def checkpoint(self):
        return dict(visual_model=self.model.state_dict(),visual_optimizer=self.optim.state_dict(),
                    visual_samples=self.samples,dual_samples=self.dual_samples)
    def train_archive(self,upd,frames,teacher,executed,reward,alive,success,object_id,start_kind,object_state,terminal,observed=None):
        data={k:torch.stack([f[k] for f in frames]) for k in frames[0]}
        target=torch.stack(teacher)
        # alive mask is teacher rollout eligibility, not segmentation mask.
        keep=alive&data["valid"].any(-1)
        valid_count=int(keep.sum());dual_count=int((alive&data["valid"].all(-1)).sum())
        if observed is None:observed=alive
        archived_count=int((observed&data["valid"].any(-1)).sum()) if self.a.visual_archive=="all" else 0
        self.samples+=valid_count;self.dual_samples+=dual_count
        losses=[]
        # Sequence chunks limit peak memory on 4090. Hidden state is carried
        # through chunks, detached for truncated BPTT; reset per episode.
        for epoch in range(2 if valid_count else 0):
            h=None
            for start in range(0,len(frames),8):
                sl=slice(start,start+8)
                pred,g,h=self.model(data["cloud"][sl],data["valid"][sl],data["prop"][sl],h)
                m=keep[sl]
                if bool(m.any()):
                    loss=(pred[m]-target[sl][m]).square().mean()
                    # Auxiliary object gravity supervision is available only
                    # during training; never an input to the student.
                    loss+=.1*(g[m]-object_state[sl,:,3:6][m]).square().mean()
                    self.optim.zero_grad();loss.backward();nn.utils.clip_grad_norm_(self.model.parameters(),1.);self.optim.step()
                    losses.append(float(loss.detach()))
                h=h.detach()
        if self.a.visual_archive=="all":
            # Float16 sampled XYZ/RGB, full precision proprio/extrinsics.
            # These are synchronized rendered observations, not complete RGB-D.
            path=self.folder/f"update_{upd:07d}.npz"
            if path.exists():raise RuntimeError("Refuse overwrite visual shard: "+str(path))
            tmp=path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,cloud=data["cloud"].half().cpu().numpy(),
                valid=data["valid"].cpu().numpy(),counts=data["counts"].cpu().numpy(),
                prop=data["prop"].cpu().numpy(),intrinsics=data["intr"].cpu().numpy(),
                camera_pose_ros_local=data["extr"].cpu().numpy(),
                teacher_action=target.cpu().numpy(),executed_action=torch.stack(executed).cpu().numpy(),reward=reward.cpu().numpy(),
                terminal_cloud=terminal["cloud"].half().cpu().numpy(),terminal_valid=terminal["valid"].cpu().numpy(),terminal_prop=terminal["prop"].cpu().numpy(),terminal_intrinsics=terminal["intr"].cpu().numpy(),terminal_camera_pose_ros_local=terminal["extr"].cpu().numpy(),
                rollout_valid=alive.cpu().numpy(),rollout_observed=observed.cpu().numpy(),terminal_physical_success=success.cpu().numpy(),
                privileged_supervision=object_state.cpu().numpy(),object_id=np.array(object_id),
                initial_kind=np.asarray(start_kind),update=np.array(upd),env_ids=np.asarray(self.ri))
            tmp.replace(path)
        return dict(visual_samples_this_update=valid_count,archived_visual_samples_this_update=archived_count,dual_view_samples_this_update=dual_count,
                    cumulative_visual_samples=self.samples,cumulative_dual_view_samples=self.dual_samples,
                    student_loss=float(np.mean(losses)) if losses else None,
                    student_mode="teacher_rollout_distillation_pilot")
