#!/usr/bin/env python3
"""Standalone GraspNet inference worker in existing ral environment."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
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
        ext=root.parent/"graspnet_extensions"
        if ext.is_dir():sys.path.insert(0,str(ext))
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


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--graspnet-root",required=True)
    p.add_argument("--graspnet-checkpoint",required=True)
    p.add_argument("--graspnet-device",default="cuda:0")
    p.add_argument("--graspnet-points",type=int,default=20000)
    p.add_argument("--graspnet-collision-thresh",type=float,default=.01)
    p.add_argument("--grasp-budget",type=int,default=10)
    a=p.parse_args()
    net=GraspNetProvider(a)
    results=[]
    for f in sorted(a.input.glob("env_*.npz")):
        try:
            with np.load(f) as x:
                pred,counts=net.predict(x["target_camera"],x["scene_camera"],int(f.stem.split("_")[-1])+73)
            results.append(dict(env=int(f.stem.split("_")[-1]),candidates=pred.tolist(),counts=counts,status="PREDICTED"))
        except Exception as e:
            results.append(dict(env=int(f.stem.split("_")[-1]),status="INFERENCE_ERROR",error=repr(e),candidates=[]))
    a.output.write_text(json.dumps(dict(provider=net.identity,results=results),indent=2)+"\n")
if __name__=="__main__":main()
