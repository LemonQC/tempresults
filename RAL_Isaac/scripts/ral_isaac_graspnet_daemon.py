#!/usr/bin/env python3
"""Persistent GraspNet GPU worker. Uses the existing ral environment and weights."""
import argparse,json,sys,traceback
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from ral_isaac_graspnet_worker import GraspNetProvider

def postprocess(self,pred,target,context):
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
def run_batch(provider,items,seed):
    torch=provider.torch;n=provider.args.graspnet_points
    batch=[]
    for eid,target,context in items:
        rng=np.random.default_rng(seed+eid)
        if len(target)<128:raise RuntimeError("insufficient target points")
        if len(target)<n:
            ids=np.r_[np.arange(len(target)),rng.choice(len(target),n-len(target),replace=True)]
            rng.shuffle(ids)
        else:ids=rng.choice(len(target),n,replace=False)
        batch.append(target[ids])
    x=torch.as_tensor(np.stack(batch),dtype=torch.float32,device=provider.device)
    with torch.inference_mode():
        decoded=provider.decode(provider.net({"point_clouds":x}))
    if len(decoded)!=len(items):raise RuntimeError("unexpected GraspNet batch length")
    results=[]
    for (eid,target,context),p in zip(items,decoded):
        pred,counts=postprocess(provider,p.detach().cpu().numpy(),target,context)
        results.append(dict(env=eid,status="PREDICTED",candidates=pred.tolist(),counts=counts,inference_mode="gpu_microbatch"))
    return results
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--graspnet-root",required=True)
    p.add_argument("--graspnet-checkpoint",required=True)
    p.add_argument("--graspnet-device",default="cuda:0")
    p.add_argument("--graspnet-points",type=int,default=20000)
    p.add_argument("--graspnet-collision-thresh",type=float,default=.01)
    p.add_argument("--grasp-budget",type=int,default=30)
    p.add_argument("--infer-batch-size",type=int,default=2)
    a=p.parse_args()
    if a.infer_batch_size<1:raise ValueError("Invalid inference batch size")
    provider=GraspNetProvider(a)
    for line in sys.stdin:
        try:
            req=json.loads(line)
            if req.get("stop"):break
            out=Path(req["output"])
            results=[];items=[];seed=int(req["seed"])
            def flush():
                if not items:return
                try:
                    results.extend(run_batch(provider,items,seed))
                except Exception as exc:
                    print("RAL_GRASPNET_MICROBATCH_FALLBACK",repr(exc),flush=True)
                    provider.torch.cuda.empty_cache()
                    for eid,target,context in items:
                        try:
                            pred,counts=provider.predict(target,context,seed+eid)
                            results.append(dict(env=eid,status="PREDICTED",candidates=pred.tolist(),counts=counts,inference_mode="single_fallback"))
                        except Exception as e:
                            results.append(dict(env=eid,status="INFERENCE_ERROR",error=repr(e),candidates=[]))
                items.clear()
            for f in sorted(Path(req["input"]).glob("env_*.npz")):
                eid=int(f.stem.split("_")[-1])
                try:
                    with np.load(f) as z:items.append((eid,z["target_camera"],z["scene_camera"]))
                except Exception as e:
                    results.append(dict(env=eid,status="INFERENCE_ERROR",error=repr(e),candidates=[]))
                if len(items)>=a.infer_batch_size:flush()
            flush()
            tmp=out.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(provider=provider.identity,results=results),allow_nan=False)+"\n")
            tmp.replace(out)
        except Exception:traceback.print_exc();raise
if __name__=="__main__":main()
