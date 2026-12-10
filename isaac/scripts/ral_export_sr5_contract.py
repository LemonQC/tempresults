#!/usr/bin/env python3
"""Export the actual calibrated SR5 contract from the existing MuJoCo model.
Run in ral, not leisaac. Read-only; no physics parameters are changed.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import mujoco as mj
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene",type=Path,default=Path("scenes/m3_seen_011.xml"))
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    m=mj.MjModel.from_xml_path(str(a.scene));d=mj.MjData(m)
    def ix(k,n):
        v=mj.mj_name2id(m,k,n)
        if v<0:raise RuntimeError("Missing "+n)
        return v
    J=mj.mjtObj.mjOBJ_JOINT;B=mj.mjtObj.mjOBJ_BODY;G=mj.mjtObj.mjOBJ_GEOM;A=mj.mjtObj.mjOBJ_ACTUATOR;S=mj.mjtObj.mjOBJ_SITE
    mj.mj_resetDataKeyframe(m,d,ix(mj.mjtObj.mjOBJ_KEY,"home"));mj.mj_forward(m,d)
    base=ix(B,"xMateSR5_base");tcp=ix(S,"tcp");tb=int(m.site_bodyid[tcp]);table=ix(G,"tabletop")
    rows=[]
    for n in [f"joint{i}" for i in range(1,7)]+["ral_left_jaw","ral_right_jaw"]:
        j=ix(J,n);act=ix(A,n+"_position");q=int(m.jnt_qposadr[j]);v=int(m.jnt_dofadr[j])
        rows.append(dict(name=n,home=float(d.qpos[q]),range=m.jnt_range[j].tolist(),
                         actuator_ctrlrange=m.actuator_ctrlrange[act].tolist(),force_range=m.actuator_forcerange[act].tolist(),
                         kp=float(m.actuator_gainprm[act,0]),joint_damping=float(m.dof_damping[v]),
                         body=mj.mj_id2name(m,B,int(m.jnt_bodyid[j]))))
    cams=[]
    for i in range(m.ncam):
        cams.append(dict(name=mj.mj_id2name(m,mj.mjtObj.mjOBJ_CAMERA,i),
                         parent=mj.mj_id2name(m,B,int(m.cam_bodyid[i])),
                         local_position=m.cam_pos[i].tolist(),local_quaternion_wxyz=m.cam_quat[i].tolist(),
                         fovy_deg=float(m.cam_fovy[i])))
    target=ix(B,"target_object")
    report=dict(protocol="ral_sr5_calibrated_contract_v1",scene=str(a.scene.resolve()),
                scene_sha256=hashlib.sha256(a.scene.read_bytes()).hexdigest(),joints=rows,
                base_position=d.xpos[base].tolist(),base_quaternion_wxyz=d.xquat[base].tolist(),
                tcp=dict(parent=mj.mj_id2name(m,B,tb),local_position=m.site_pos[tcp].tolist(),
                         local_quaternion_wxyz=m.site_quat[tcp].tolist(),home_world_position=d.site_xpos[tcp].tolist(),
                         home_world_rotation=d.site_xmat[tcp].reshape(3,3).tolist()),
                table=dict(position=d.geom_xpos[table].tolist(),half_size=m.geom_size[table].tolist(),
                           rotation=d.geom_xmat[table].reshape(3,3).tolist()),
                target_home_position=d.xpos[target].tolist(),cameras=cams,
                urdf_candidates=[str(x.resolve()) for x in Path("assets").rglob("*.urdf") if "sr5" in str(x).lower() or "assembled" in x.name.lower()],
                note="MuJoCo physical/controller reference; imported Isaac joint frames, drives, collision and camera convention must be checked, not assumed equivalent.")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2)+"\n")
    print("RAL_SR5_CONTRACT",json.dumps(report),flush=True)
if __name__=="__main__":main()
