#!/usr/bin/env python3
"""Render recorded successful orientation and physical grasp trajectories.
No policy loading, no simulation stepping, no training modification.
Run from the original simulation project root. Outputs are separate MP4s
and a manifest; never splice unrelated manipulation and grasp as one trial.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import mujoco as mj
import cv2

def read(p):return json.loads(Path(p).read_text())

def load(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

def camera(m,name):
    if name=="auto":
        for n in ("external","external_camera","front","front_tilt"):
            if mj.mj_name2id(m,mj.mjtObj.mjOBJ_CAMERA,n)>=0:return n
        return -1
    if name=="free":return -1
    if mj.mj_name2id(m,mj.mjtObj.mjOBJ_CAMERA,name)<0:
        raise ValueError("Camera not found: "+name)
    return name

def frames(q,dt,speed,fps):
    # Sample recorded frames, do not interpolate poses or generate physics.
    n=max(1,int(np.ceil(max(0,len(q)-1)*dt*fps/speed))+1)
    for j in range(n):
        k=min(len(q)-1,int(round(j*speed/(fps*dt))))
        yield k,q[k]

def render(trace,world,out,labels,steps,a):
    z=load(trace);q=z["qpos"];dt=float(z["dt"])
    if q.ndim!=3 or not 0<=world<q.shape[1] or not np.isfinite(dt) or dt<=0:
        raise RuntimeError("Invalid recorded trace: "+str(trace))
    q=q[:,world,:]
    if steps is not None:q=q[:min(len(q),max(1,int(steps)+1))]
    if not len(q) or not np.isfinite(q).all():raise RuntimeError("Nonfinite/empty trace")
    scene=Path(str(z["scene"].item()))
    if not scene.exists():raise FileNotFoundError(scene)
    m=mj.MjModel.from_xml_path(str(scene));d=mj.MjData(m)
    if q.shape[1]!=m.nq:raise RuntimeError("Trace/scene qpos dimension mismatch")
    cam=camera(m,a.camera)
    # Default 640x480 matches original camera framebuffer.
    renderer=mj.Renderer(m,height=a.height,width=a.width)
    free=None
    if cam==-1:
        free=mj.MjvCamera()
        mj.mjv_defaultCamera(free)
        free.type=mj.mjtCamera.mjCAMERA_FREE
        target=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,"target_object")
        base=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,"xMateSR5_base")
        d.qpos[:]=q[0];mj.mj_forward(m,d)
        if target>=0 and base>=0:
            free.lookat[:]=.55*d.xpos[target]+.45*d.xpos[base]
            free.lookat[2]+=0.12
        else:free.lookat[:]=m.stat.center
        free.distance=max(1.25,1.25*float(m.stat.extent));free.azimuth=135;free.elevation=-28
        cam=free
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp=out.with_name(out.stem+".partial.mp4")
    w=cv2.VideoWriter(str(tmp),cv2.VideoWriter_fourcc(*"mp4v"),a.fps,(a.width,a.height))
    if not w.isOpened():
        renderer.close();raise RuntimeError("OpenCV MP4 writer unavailable")
    written=0
    def draw(k,s):
        d.qpos[:]=s;d.qvel[:]=0;mj.mj_forward(m,d)
        renderer.update_scene(d,camera=cam)
        im=cv2.cvtColor(renderer.render(),cv2.COLOR_RGB2BGR)
        cv2.rectangle(im,(0,0),(a.width,78),(15,22,30),-1)
        for i,label in enumerate(labels[:2]):
            cv2.putText(im,label,(10,22+i*21),cv2.FONT_HERSHEY_SIMPLEX,.48,(235,235,235),1,cv2.LINE_AA)
        cv2.putText(im,f"recorded t={k*dt:.2f}s | replay {a.speed:g}x",(10,65),
                    cv2.FONT_HERSHEY_SIMPLEX,.45,(150,225,190),1,cv2.LINE_AA)
        return im
    try:
        for k,s in frames(q,dt,a.speed,a.fps):
            im=draw(k,s);w.write(im);written+=1
        im=draw(len(q)-1,q[-1])
        for _ in range(int(a.fps*a.hold)):w.write(im);written+=1
    finally:
        w.release();renderer.close()
    if not written or not tmp.exists() or tmp.stat().st_size==0:raise RuntimeError("Empty video")
    tmp.replace(out)
    return dict(video=str(out),trace=str(trace),world=world,scene=str(scene),recorded_frames=len(q),
                recorded_duration_s=(len(q)-1)*dt,video_frames=written)

def checkpoint(run,update):
    root=run/"reverse"/"checkpoints"
    dirs=sorted((p for p in root.glob("update_*") if p.is_dir() and p.name[7:].isdigit()),
                key=lambda p:int(p.name[7:]),reverse=True)
    for p in dirs:
        if update is not None and int(p.name[7:])!=update:continue
        if all((p/n).exists() for n in ("eval_trace.npz","eval_summary.json","eval_poses.npz")):
            return p,int(p.name[7:])
    raise FileNotFoundError("No complete recorded evaluation checkpoint matching request")

def orientation(a,records):
    folder,u=checkpoint(a.run,a.update)
    trace=folder/"eval_trace.npz";z=load(trace)
    rep=read(folder/"eval_summary.json")
    rows=rep["results"];ids=z["eval_source_id"].astype(int)
    if len(rows)!=len(ids) or not np.array_equal(ids,[int(r["eval_source_id"]) for r in rows]):
        raise RuntimeError("Evaluation trace/result ID mismatch")
    candidates=[(j,r) for j,r in enumerate(rows) if r["proxy_recovered"] and not r["invalid"] and r["effective_motion"]]
    # Show largest actual rotation first; not a claim of grasp success.
    candidates.sort(key=lambda jr:(-float(jr[1]["rotation_change_deg"]),int(jr[1]["steps"])))
    print("RAL_VIDEO_ORIENTATION",json.dumps(dict(update=u,recorded_successes=len(candidates),requested=a.count)),flush=True)
    for j,r in candidates[:a.count]:
        i=int(r["eval_source_id"])
        out=a.out/f"orientation_u{u:05d}_state{i:04d}.mp4"
        info=render(trace,j,out,[f"PPO orientation recovery | update {u} | state {i}",
                     f"rotation {r['rotation_change_deg']:.1f} deg | proxy success, NOT grasp"],r["steps"],a)
        records.append(dict(kind="orientation_proxy_success",update=u,eval_source_id=i,
                            steps=r["steps"],rotation_change_deg=r["rotation_change_deg"],
                            position_change_m=r["position_change_m"],**info))
        print("RAL_VIDEO_SAVED",out,flush=True)

def grasps(a,records):
    rows=read(a.run/"verification_history.json")
    candidates=[]
    for j,r in enumerate(rows):
        if r.get("grasp_success") is not True or not r.get("motion_trace"):continue
        if a.update is not None and int(r["update"])>a.update:continue
        p=a.run/r["motion_trace"]
        if p.is_file():candidates.append((j,r,p))
    candidates.sort(key=lambda x:(-int(x[1]["update"]),x[0]))
    print("RAL_VIDEO_GRASP",json.dumps(dict(recorded_successes=len(candidates),requested=a.count)),flush=True)
    for j,r,p in candidates[:a.count]:
        z=load(p)
        if "success" not in z or not bool(z["success"].item()):
            raise RuntimeError("Physical trace success flag missing or false")
        out=a.out/f"grasp_u{int(r['update']):05d}_check{j:05d}.mp4"
        info=render(p,0,out,[f"Physical GraspNet success | check {j} | update {r['update']}",
                    "Separate CPU pose-transfer grasp verification"],None,a)
        records.append(dict(kind="physical_grasp_success_after_pose_transfer",update=r["update"],
                            verification_index=j,winning_rank=r.get("winning_rank"),final_lift_m=r.get("final_lift_m"),**info))
        print("RAL_VIDEO_SAVED",out,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--update",type=int,help="Exact PPO evaluation checkpoint; grasp witnesses at or before this update")
    p.add_argument("--kind",choices=("orientation","grasp","both"),default="both")
    p.add_argument("--count",type=int,default=5,help="Maximum videos per kind")
    p.add_argument("--camera",default="auto");p.add_argument("--fps",type=int,default=25)
    p.add_argument("--speed",type=float,default=1.0);p.add_argument("--hold",type=float,default=.75)
    p.add_argument("--width",type=int,default=640);p.add_argument("--height",type=int,default=480)
    a=p.parse_args()
    if min(a.count,a.fps,a.width,a.height)<1 or a.speed<=0 or a.hold<0:p.error("invalid render settings")
    a.out.mkdir(parents=True,exist_ok=True);records=[]
    try:
        if a.kind in ("orientation","both"):orientation(a,records)
        if a.kind in ("grasp","both"):grasps(a,records)
    finally:
        dst=a.out/"video_manifest.json";tmp=dst.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(run=str(a.run),videos=records,
                       note="Separate recorded replays, not continuous push-to-grasp execution"),indent=2)+"\n")
        tmp.replace(dst)
    if not records:raise RuntimeError("No matching successful recorded trajectories")
    print("RAL_VIDEO_COMPLETE",len(records),str(a.out),flush=True)
    return 0
if __name__=="__main__":raise SystemExit(main())
