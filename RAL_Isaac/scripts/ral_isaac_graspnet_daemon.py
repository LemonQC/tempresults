#!/usr/bin/env python3
"""Persistent GraspNet GPU worker. Uses the existing ral environment and weights."""
import argparse,json,sys,traceback
from pathlib import Path
import numpy as np
from ral_isaac_graspnet_worker import GraspNetProvider

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--graspnet-root",required=True)
    p.add_argument("--graspnet-checkpoint",required=True)
    p.add_argument("--graspnet-device",default="cuda:0")
    p.add_argument("--graspnet-points",type=int,default=20000)
    p.add_argument("--graspnet-collision-thresh",type=float,default=.01)
    p.add_argument("--grasp-budget",type=int,default=30)
    a=p.parse_args()
    provider=GraspNetProvider(a)
    for line in sys.stdin:
        try:
            req=json.loads(line)
            if req.get("stop"):break
            out=Path(req["output"])
            results=[]
            for f in sorted(Path(req["input"]).glob("env_*.npz")):
                eid=int(f.stem.split("_")[-1])
                try:
                    with np.load(f) as z:
                        pred,counts=provider.predict(z["target_camera"],z["scene_camera"],int(req["seed"])+eid)
                    results.append(dict(env=eid,status="PREDICTED",candidates=pred.tolist(),counts=counts))
                except Exception as e:
                    results.append(dict(env=eid,status="INFERENCE_ERROR",error=repr(e),candidates=[]))
            tmp=out.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(provider=provider.identity,results=results),allow_nan=False)+"\n")
            tmp.replace(out)
        except Exception:traceback.print_exc();raise
if __name__=="__main__":main()
