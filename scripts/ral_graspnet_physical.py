#!/usr/bin/env python3
"""GraspNet-1Billion baseline -> SR5 physical Top-K evaluator.

Use rendered metric RGB-D from named MuJoCo cameras and simulator target
segmentation (explicitly privileged segmentation, not CAD point sampling).
No geometry-generated fallback grasps. Network input uses target-only points;
collision filter sees target + nearby scene. GraspNet x=approach, y=closing,
z=height. Align predicted fingertip plane to actual SR5 fingertip plane.
"""
import hashlib
from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from scipy.spatial import cKDTree
from ral_reverse_bank import GoalAudit
from ral_sr5_v9_grasp_audit import dump
from ral_sr5_v10_local_grasp import corners, transform

PROVIDER="graspnet_topk_rgbd_physical_sr5_v1"

class GraspNetProvider:
    def __init__(self,args):
        import torch
        self.torch=torch
        self.args=args
        root=Path(args.graspnet_root).expanduser().resolve()
        ck=Path(args.graspnet_checkpoint).expanduser().resolve()
        if not (root/"models/graspnet.py").is_file() or not ck.is_file():
            raise RuntimeError("Set --graspnet-root to installed graspnet-baseline and --graspnet-checkpoint to existing trained weights")
        for sub in ("","models","utils","dataset","pointnet2","knn"):
            sys.path.insert(0,str(root/sub))
        from graspnet import GraspNet,pred_decode
        from graspnetAPI import GraspGroup
        from collision_detector import ModelFreeCollisionDetector
        self.decode=pred_decode;self.group=GraspGroup;self.detector=ModelFreeCollisionDetector
        self.device=torch.device(args.graspnet_device)
        if self.device.type!="cuda" or not torch.cuda.is_available():
            raise RuntimeError("Existing GraspNet CUDA extensions require available CUDA")
        self.net=GraspNet(input_feature_dim=0,num_view=300,num_angle=12,num_depth=4,
             cylinder_radius=.05,hmin=-.02,hmax_list=[.01,.02,.03,.04],is_training=False).to(self.device)
        # Local trusted, previously downloaded GraspNet checkpoint.
        try:weights=torch.load(ck,map_location="cpu",weights_only=True)
        except TypeError:weights=torch.load(ck,map_location="cpu")
        self.net.load_state_dict(weights["model_state_dict"],strict=True)
        self.net.eval().requires_grad_(False)
        del weights
        self.identity=dict(provider=PROVIDER,checkpoint=str(ck),root=str(root),
             checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),
             num_points=args.graspnet_points,top_k=args.grasp_budget,
             collision_threshold=args.graspnet_collision_thresh,voxel_size=.005,
             input="rendered_target_segmentation",postprocess="width_filter_nms_collision_sort")
        print("RAL_GRASPNET_READY",self.identity,flush=True)

    def predict(self,target,context,seed):
        # All inputs in the same reference camera frame (x right,y down,z forward).
        rng=np.random.default_rng(seed)
        n=self.args.graspnet_points
        if len(target)<128:raise RuntimeError("insufficient rendered target points")
        ids=rng.choice(len(target),n,replace=len(target)<n)
        if len(target)<n:
            ids=np.r_[np.arange(len(target)),rng.choice(len(target),n-len(target),replace=True)]
            rng.shuffle(ids)
        x=self.torch.as_tensor(target[ids][None],dtype=self.torch.float32,device=self.device)
        with self.torch.inference_mode():
            ep=self.net({"point_clouds":x})
            pred=self.decode(ep)[0].detach().cpu().numpy()
        if pred.ndim!=2 or pred.shape[1]!=17 or not np.isfinite(pred).all():
            raise RuntimeError("invalid GraspNet prediction array")
        report=dict(raw_count=len(pred))
        if not len(pred):return np.empty((0,17)),report
        # Width feasibility for the actual 80 mm SR5 jaw, reserve 4 mm margin.
        keep=(pred[:,1]>.001)&(pred[:,1]<=.076)
        pred=pred[keep];report["width_eligible"]=len(pred)
        if not len(pred):return pred,report
        # Ensure the predicted center lies near target observations.
        dist,_=cKDTree(target).query(pred[:,13:16])
        pred=pred[dist<=.012];report["target_eligible"]=len(pred)
        if not len(pred):return pred,report
        gg=self.group(pred).nms().sort_by_score()
        report["after_nms"]=len(gg)
        if self.args.graspnet_collision_thresh>0 and len(gg):
            # Batch collision checks to cap host RAM for dense RGB-D.
            det=self.detector(context,voxel_size=.005)
            chunks=[]
            for i in range(0,len(gg),64):
                part=gg[i:i+64]
                hit=det.detect(part,approach_dist=.05,collision_thresh=self.args.graspnet_collision_thresh)
                chunks.append(part[~hit].grasp_group_array)
            gg=self.group(np.concatenate(chunks,axis=0)).sort_by_score()
        report["after_collision"]=len(gg)
        selected=gg[:self.args.grasp_budget].grasp_group_array.copy()
        report["selected_count"]=len(selected)
        return selected,report

class GraspNetAudit(GoalAudit):
    def __init__(self,scene,args,provider):
        super().__init__(scene,args)
        self.provider=provider
        self.render=None
        m,d=self.m,self.d
        names=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_CAMERA,i) for i in range(m.ncam)]
        if args.cameras:
            self.cameras=list(args.cameras)
            if any(n not in names for n in self.cameras):
                raise RuntimeError("Requested camera missing. Available: "+str(names))
        else:
            ext=next((n for n in names if n and ("external" in n.lower() or "front" in n.lower())),None)
            wrist=next((n for n in names if n and any(x in n.lower() for x in ("wrist","hand","eye_in_hand","eih","ee_cam"))),None)
            self.cameras=list(dict.fromkeys([n for n in (ext,wrist) if n]))
            if len(self.cameras)<2:
                self.cameras+= [n for n in names if n and n not in self.cameras][:2-len(self.cameras)]
        if not self.cameras:raise RuntimeError("No named RGB-D cameras in scene; add cameras or select camera-enabled scene")
        if len(self.cameras)>2:raise RuntimeError("select at most two named cameras")
        print("RAL_GRASPNET_CAMERAS",str(scene),dict(available=names,selected=self.cameras),flush=True)
        # Calibrate TCP to actual fingertip plane from the compiled collision
        # finger boxes. self.local columns are closing,height,approach in TCP.
        Rt=d.site_xmat[self.site].reshape(3,3)
        origin=d.site_xpos[self.site].copy()
        pts=np.concatenate([transform(d,int(g),corners(m,int(g))) for g in self.f])
        local=(pts-origin)@Rt
        approach=self.local[:,2]
        self.tip_offset=self.offset+approach*(float((local@approach).max())-float(self.offset@approach))
        self.tip_calibration=dict(tcp_to_finger_center_m=self.offset,
             tcp_to_fingertip_plane_m=self.tip_offset,local_frame=self.local)
        print("RAL_GRASPNET_TCP",self.tip_calibration,flush=True)

    def close_renderer(self):
        if self.render is not None:
            self.render.close();self.render=None

    def observe(self,folder):
        m,d=self.m,self.d;args=self.args
        w,h=args.camera_width,args.camera_height
        if self.render is None:
            m.vis.global_.offwidth=max(m.vis.global_.offwidth,w)
            m.vis.global_.offheight=max(m.vis.global_.offheight,h)
            self.render=mj.Renderer(m,height=h,width=w)
        r=self.render
        target=[];context=[];views=[]
        ref=None
        # Reference frame is the first camera with an actual target observation.
        u,v=np.meshgrid(np.arange(w)+.5,np.arange(h)+.5)
        for name in self.cameras:
            cid=mj.mj_name2id(m,mj.mjtObj.mjOBJ_CAMERA,name)
            if hasattr(m,"cam_orthographic") and m.cam_orthographic[cid]:
                raise RuntimeError("Orthographic RGB-D camera unsupported")
            if hasattr(m,"cam_projection") and int(m.cam_projection[cid])!=0:
                raise RuntimeError("Non-perspective RGB-D camera unsupported")
            r.disable_depth_rendering();r.disable_segmentation_rendering()
            r.update_scene(d,camera=cid)
            rgb=r.render().copy()
            r.enable_depth_rendering();depth=r.render().copy();r.disable_depth_rendering()
            r.enable_segmentation_rendering();seg=r.render().copy();r.disable_segmentation_rendering()
            # Use actual rendered frustum (supports non-default focal lengths).
            gl0,gl1=r.scene.camera[0],r.scene.camera[1]
            near=float(gl0.frustum_near)
            top=float(gl0.frustum_top);bot=float(gl0.frustum_bottom)
            fy=h*near/(top-bot);fx=fy
            cy=h*top/(top-bot)
            # MuJoCo camera frustum_center is horizontal center at near plane.
            cx=w/2.-float(gl0.frustum_center)*fx/near
            if not np.isfinite([fx,fy,cx,cy]).all() or fx<=0:
                raise RuntimeError("invalid RGB-D camera intrinsics")
            if seg.ndim!=3 or seg.shape[-1]!=2:raise RuntimeError("invalid segmentation output")
            pos=d.cam_xpos[cid].copy()
            R=d.cam_xmat[cid].reshape(3,3).copy()@np.diag([1.,-1.,-1.])
            xyz=np.stack(((u-cx)*depth/fx,(v-cy)*depth/fy,depth),axis=-1)
            valid=np.isfinite(depth)&(depth>.05)&(depth<3.)
            world=xyz@R.T+pos
            geom=(seg[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM))
            target_mask=valid&geom&(seg[:,:,0]==self.tg)
            pc=world[target_mask]
            # Reject obvious camera coordinate errors using target AABB only
            # as a diagnostic; it is not used to manufacture target points.
            if len(pc):
                surface=transform(d,self.tg,self.vertices)
                lo=surface.min(0)-.02;hi=surface.max(0)+.02
                coverage=float(((pc>=lo)&(pc<=hi)).all(1).mean())
                if coverage<.95:
                    raise RuntimeError(f"RGB-D frame alignment failed {name}: {coverage:.3f}")
                if ref is None:ref=(pos,R)
                target.append(pc)
            else:coverage=None
            table=d.geom_xpos[self.table]
            half=m.geom_size[self.table]
            crop=valid&geom&((np.abs(world[:,:,:2]-table[:2])<=half[:2]+.05).all(2))
            crop&=(world[:,:,2]>=table[2]-.01)&(world[:,:,2]<=table[2]+half[2]+.40)
            context.append(world[crop][::2])
            views.append(dict(camera=name,visible_target_points=len(pc),aabb_alignment=coverage,
                intrinsics=[fx,fy,cx,cy],camera_to_world_R=R,camera_position_world=pos))
            np.savez_compressed(folder/(name.replace("/","_")+"_rgbd.npz"),rgb=rgb,depth_m=depth,
                segmentation=seg,intrinsics=np.array([fx,fy,cx,cy]),camera_to_world_R=R,camera_position_world=pos)
        dump(folder/"observation.json",dict(views=views))
        if ref is None:raise RuntimeError("target is not visible in selected cameras")
        origin,R=ref
        cloud=(np.concatenate(target)-origin)@R
        scene=(np.concatenate(context)-origin)@R
        if len(cloud)<128 or len(scene)<128:raise RuntimeError("insufficient RGB-D observations")
        np.savez_compressed(folder/"pointcloud.npz",target_camera=cloud.astype(np.float32),
             scene_camera=scene.astype(np.float32),camera_to_world_R=R,camera_position_world=origin)
        return cloud,scene,origin,R,views

    def physical_candidate(self,g,origin,Rcam):
        # graspnetAPI 17 fields: score,width,height,depth,R(9),T(3),object ID.
        approach_R=Rcam@g[4:13].reshape(3,3)
        if abs(np.linalg.det(approach_R)-1.)>.01 or np.max(np.abs(approach_R.T@approach_R-np.eye(3)))>.01:
            raise RuntimeError("invalid 6DoF candidate rotation")
        trans=origin+Rcam@g[13:16]
        approach=approach_R[:,0]
        # Convert GraspNet (approach,closing,height) -> actual TCP basis.
        frame=approach_R[:,[1,2,0]]
        R=frame@self.local.T
        tip=trans+float(g[3])*approach
        tcp=tip-R@self.tip_offset
        q=self.home.copy();solutions={};ik={}
        goals=[("pregrasp",tcp-.10*approach),("approach",tcp),("lift",tcp+np.array([0.,0.,.10]))]
        rec=dict(score=float(g[0]),width_m=float(g[1]),height_m=float(g[2]),depth_m=float(g[3]),
             grasp_translation_world=trans,grasp_rotation_world=approach_R,
             tcp_target_world=tcp,tcp_rotation_world=R,fingertip_target_world=tip,
             tcp_calibration=self.tip_calibration,ik=ik,trace=[])
        def finish(status,stats=None):
            rec.update(status=status,success=status=="PHYSICAL_GRASP_SUCCESS",
                       final_lift_m=float(self.d.xpos[self.obj,2]-stats["start_z"]) if stats else 0.)
            if stats:rec.update({k:v for k,v in stats.items() if k!="other_pairs"},
                                other_pairs=sorted(stats["other_pairs"]),contact_diagnostics=self.active_diag)
            self.active_diag=None;self.stage=None
            return rec
        reason,trace,stats=self.fresh()
        self.mode="ramp";self.active_diag={};rec["trace"]=trace
        if reason:return finish(reason,stats)
        for name,p in goals:
            q,pe,re,ok=self.ik(p,R,q)
            ik[name]=dict(position_error_m=pe,rotation_error_rad=re,accepted=ok)
            if not ok:return finish("IK_FAILED_"+name.upper(),stats)
            solutions[name]=q.copy()
        for name,jaw,sec in (("pregrasp",.04,2.5),("approach",.04,1.5),
                            ("close",0.,1.),("lift",0.,2.),("hold",0.,1.)):
            q=solutions["approach" if name=="close" else "lift" if name=="hold" else name]
            reason=self.move(name,q,jaw,sec,trace,stats)
            if reason:return finish(reason,stats)
            # Reject collisions involving arm links, except palm/object contact.
            palm_name=mj.mj_id2name(self.m,mj.mjtObj.mjOBJ_GEOM,self.palm)
            obj_name=mj.mj_id2name(self.m,mj.mjtObj.mjOBJ_GEOM,self.tg)
            if any(set(pair)!={palm_name,obj_name} for pair in stats["other_pairs"]):
                return finish("UNEXPECTED_ROBOT_CONTACT",stats)
            if name=="close" and not self.contacts(self.d)[0]:
                return finish("NO_SUSTAINED_BILATERAL_CONTACT",stats)
        if (stats["max_hold_run"]*self.dt>=.5 and
            self.d.xpos[self.obj,2]-stats["start_z"]>=.06 and self.contacts(self.d)[0]):
            return finish("PHYSICAL_GRASP_SUCCESS",stats)
        return finish("LIFT_OR_HOLD_FAILED",stats)

    def evaluate_grasp(self,state,folder):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        self.restore(state);self.branch_state=state
        try:
            target,context,origin,R,views=self.observe(folder)
            seed=int.from_bytes(hashlib.sha256(np.asarray(self.d.qpos,dtype=np.float64).tobytes()).digest()[:4],"little")
            candidates,report=self.provider.predict(target,context,seed)
            trials=[]
            for i,g in enumerate(candidates):
                # Each attempt starts from the exact same integration state.
                self.restore(state)
                try:rec=self.physical_candidate(g,origin,R)
                except Exception as exc:
                    rec=dict(status="AUDIT_ERROR",success=False,final_lift_m=0.,error=str(exc))
                rec["proposal"]=dict(score=float(g[0]),width_m=float(g[1]),height_m=float(g[2]),
                    depth_m=float(g[3]),rotation_camera=g[4:13].reshape(3,3),translation_camera=g[13:16])
                fn=folder/f"top_{i+1:02d}.json";dump(fn,rec)
                trials.append(dict(rank=i+1,yaw_index=-1,candidate_index=i,kind="graspnet_6d",
                    score=float(g[0]),status=rec["status"],success=rec["success"],
                    final_lift_m=rec["final_lift_m"],trace_file=str(fn)))
                if rec["success"]:break
            success=any(t["success"] for t in trials)
            unknown=not success and any(any(s in t["status"] for s in ("AUDIT_ERROR","TRACKING_FAILED","NONFINITE")) for t in trials)
            status="SUCCESS" if success else "UNKNOWN_EXECUTION" if unknown else "NO_CANDIDATE" if not len(candidates) else "BOUNDED_EVALUATOR_FAILED"
            res=dict(label=1 if success else -1 if unknown else 0,status=status,
                provider=PROVIDER,available_candidates=len(candidates),executed=len(trials),
                budget=self.args.grasp_budget,proposal_counts=report,views=views,trials=trials)
            dump(folder/"grasp_summary.json",res)
            print("RAL_GRASPNET_GRASP",dict(status=status,counts=report,attempts=len(trials)),flush=True)
            return res
        finally:
            self.branch_state=None;self.active_diag=None;self.stage=None;self.restore(state)
