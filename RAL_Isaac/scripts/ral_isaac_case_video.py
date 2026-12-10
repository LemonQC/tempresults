"""Bounded real dual-camera audit videos; never changes simulated dynamics."""
import json, shutil, subprocess, math
from pathlib import Path
import numpy as np
from ral_isaac_manifest import write

class CaseVideo:
    def __init__(self,a,sim,cameras,envs,rows,dt):
        self.a=a;self.sim=sim;self.cameras=cameras;self.envs=envs;self.rows=rows;self.dt=dt
        self.enabled=a.case_envs>0;self.writers={};self.folder=None
        self.root=a.out/"case_videos";self.stage="idle";self.tick=0;self.frames=0;self.events=[];self.times=[]
        self.fps=int(a.case_fps);self.w=int(a.width);self.h=int(a.height);self.header=32
        if self.enabled:
            from PIL import Image,ImageDraw
            self.Image=Image;self.Draw=ImageDraw
            if not shutil.which("ffmpeg"):raise RuntimeError("Audit recording requires ffmpeg on PATH")
            if not 1<=self.fps<=round(1/dt) or self.w%2 or self.h%2:raise ValueError("Invalid case video resolution or fps")
    @property
    def active(self):return bool(self.writers)
    def start(self,name,indices):
        self.close()
        if not self.enabled:return False
        indices=list(dict.fromkeys(int(i) for i in indices))[:self.a.case_envs]
        if not indices:return False
        self.folder=self.root/name;self.folder.mkdir(parents=True,exist_ok=True)
        self.tick=0;self.frames=0;self.events=[];self.times=[];self.stage="start"
        try:
            for i in indices:
                e=self.envs[i];prefix=self.folder/f"env_{e:06d}"
                log=prefix.with_name(prefix.name+"_ffmpeg.log").open("wb")
                combined=prefix.with_name(prefix.name+"_dual.mp4")
                ext=prefix.with_name(prefix.name+"_external.mp4")
                wrist=prefix.with_name(prefix.name+"_wrist.mp4")
                filt=f"[0:v]split=3[full][l][r];[l]crop={self.w}:{self.h}:0:{self.header}[ext];[r]crop={self.w}:{self.h}:{self.w}:{self.header}[wrist]"
                cmd=["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{2*self.w}x{self.h+self.header}","-r",str(self.fps),"-i","-","-filter_complex",filt]
                for mapping,path in (("[full]",combined),("[ext]",ext),("[wrist]",wrist)):
                    cmd+=["-map",mapping,"-an","-c:v","libx264","-threads","2","-preset","veryfast","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(path)]
                try:proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=log,stderr=log)
                except Exception:log.close();raise
                self.writers[i]=(proc,log,[combined,ext,wrist])
            self.mark("start")
            return True
        except Exception:
            self.close();raise
    def mark(self,name):
        self.stage=str(name)
        if self.active:self.events.append(dict(stage=self.stage,frame=self.frames,physics_tick=self.tick))
    def step(self):
        if not self.active:return
        self.tick+=1
        # 80 Hz physics -> 60 fps by a cumulative rational frame schedule.
        # No extra physics steps or interpolation; log actual sample times.
        if math.floor(self.tick*self.dt*self.fps+1e-9)<=self.frames:return
        self.sim.render()
        for i,(proc,log,paths) in self.writers.items():
            e=self.envs[i];canvas=self.Image.new("RGB",(2*self.w,self.h+self.header),(15,20,28))
            for k,name in enumerate(("external","wrist")):
                cam=self.cameras[e,name];cam.update(self.dt,force_recompute=True)
                rgb=cam.data.output["rgb"][0,:,:,:3].detach().cpu().numpy()
                if rgb.shape!=(self.h,self.w,3):raise RuntimeError("Camera size differs from requested native recording")
                if rgb.dtype!=np.uint8:
                    if np.max(rgb)<=1.:rgb=rgb*255.
                    rgb=np.clip(rgb,0,255).astype(np.uint8)
                canvas.paste(self.Image.fromarray(rgb),(k*self.w,self.header))
            draw=self.Draw.Draw(canvas)
            draw.text((8,8),f"EXTERNAL | {self.rows[i]['object_id']} env {e} | {self.stage[:48]} | {self.tick*self.dt:.2f}s",fill="white")
            draw.text((self.w+8,8),"WRIST | "+self.stage[:65],fill="white")
            if proc.poll() is not None:raise RuntimeError("ffmpeg failed; inspect "+str(paths[0].parent))
            proc.stdin.write(canvas.tobytes())
        self.times.append(self.tick*self.dt);self.frames+=1
    def close(self,records=None,reason="finished"):
        if not self.writers:return
        results=[];errors=[]
        by={b["env"]:b for b in (records or [])}
        for i,(proc,log,paths) in list(self.writers.items()):
            try:
                proc.stdin.close();rc=proc.wait(timeout=90)
            except Exception as e:
                proc.kill();rc=proc.wait();errors.append(repr(e))
            finally:log.close()
            e=self.envs[i];b=by.get(e)
            results.append(dict(env=e,object_id=self.rows[i]["object_id"],files=[p.name for p in paths],returncode=rc,
                state_id=b.get("state_id") if b else None,label=b.get("label") if b else None,
                candidate_attempts=len(b.get("trials",[])) if b else None,settling=b.get("settling") if b else None,
                lift_evidence=b.get("success_evidence") if b else None))
            if rc:errors.append(f"env {e} ffmpeg exit {rc}")
        self.writers.clear()
        write(self.folder/"video_metadata.json",dict(fps=self.fps,per_view_resolution=[self.w,self.h],dual_resolution=[2*self.w,self.h+self.header],
            physics_dt=self.dt,frames=self.frames,physics_ticks=self.tick,sample_times_sim_seconds=self.times,events=self.events,
            cases=results,reason=reason,status="ERROR" if errors else "SAVED",errors=errors))
        print("RAL_CASE_VIDEO_SAVED",str(self.folder),"frames",self.frames,"cases",len(results),"errors",errors,flush=True)
        if errors:raise RuntimeError("Case recording failed: "+str(errors))
