"""Render saved evaluation trajectories, without re-running physics."""
import argparse
from pathlib import Path
import numpy as np
import mujoco as mj
import cv2
p=argparse.ArgumentParser();p.add_argument('--trace',required=True);p.add_argument('--world-id',type=int,default=0);p.add_argument('--out',required=True);p.add_argument('--speedup',type=float,default=2.);a=p.parse_args();z=np.load(a.trace,allow_pickle=False);q=z['qpos'];dt=float(z['dt']);assert 0<=a.world_id<q.shape[1];m=mj.MjModel.from_xml_path(str(z['scene'].item()));d=mj.MjData(m);out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);r=mj.Renderer(m,480,640);w=cv2.VideoWriter(str(out),cv2.VideoWriter_fourcc(*'mp4v'),max(1,a.speedup/dt),(640,480));assert w.isOpened();cam='external' if mj.mj_name2id(m,mj.mjtObj.mjOBJ_CAMERA,'external')>=0 else -1
try:
 for i,s in enumerate(q[:,a.world_id]):
  if not np.isfinite(s).all():continue
  d.qpos[:]=s;d.qvel[:]=0;mj.mj_forward(m,d);r.update_scene(d,camera=cam);im=cv2.cvtColor(r.render(),cv2.COLOR_RGB2BGR);cv2.putText(im,f'world {a.world_id}, t={dt*i:.2f}s',(12,26),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,255,255),2);w.write(im)
finally:w.release();r.close()
print(out)
