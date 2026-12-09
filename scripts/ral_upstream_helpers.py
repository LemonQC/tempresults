#!/usr/bin/env python3
"""Shared asset preparation and GAE from the previous SR5 framework."""
import argparse,gc,hashlib,json,os,subprocess,sys,time,traceback,zlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];DEP=ROOT/'.deps/mjwarp-3.5-v1'
TRAIN='m3_seen_000,m3_seen_005,m3_seen_006,m3_seen_007,m3_seen_008,m3_seen_011';EVAL='m3_seen_009,m3_seen_010'
VERSION='joint_live_grasp_v7'
def dump(p,d):
    p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,allow_nan=False));t.replace(p)
def read(p):return json.loads(Path(p).read_text())
def prepare(a,out):
    # Only asset configuration, support vertices and workspace extents; no grasp output or labels.
    import mujoco as mj
    result={};out.mkdir()
    for split,ids in [('train',a.train_objects.split(',')),('eval',a.eval_objects.split(','))]:
        for oid in ids:
            folder=Path(a.data)/oid;cfg=read(folder/'config.json');scene=(ROOT/cfg['args']['scene']).resolve();sha=hashlib.sha256(scene.read_bytes()).hexdigest()
            if sha!=cfg['scene_sha256']:raise ValueError('scene hash mismatch '+oid)
            support=np.load(ROOT/cfg['args']['support'],allow_pickle=False);lo,hi=support.min(0),support.max(0);corn=np.array([[x,y,z] for x in [lo[0],hi[0]] for y in [lo[1],hi[1]] for z in [lo[2],hi[2]]],np.float32)
            m=mj.MjModel.from_xml_path(str(scene));obj=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,'target_object');free=int(m.jnt_qposadr[m.body_jntadr[obj]]);positions=[]
            for p in sorted(folder.glob('scene_*.npz')):
                with np.load(p,allow_pickle=False) as z:
                    if 'state' in z and z['state'].shape==(m.nq,) and np.isfinite(z['state']).all():positions.append(z['state'][free:free+3])
            if not positions:raise ValueError('no workspace samples '+oid)
            np.savez(out/f'{oid}.npz',scene=str(scene),support=support,corners=corn,positions=np.stack(positions));result[oid]=dict(split=split,scene=str(scene),sha256=sha,workspace_samples=len(positions))
    dump(out/'manifest.json',result);return result

def gae(r,v,done,valid,boot,gamma=.99,lam=.95):
    adv=torch.zeros_like(r);g=torch.zeros_like(boot)
    for i in reversed(range(len(r))):
        nxt=v[i+1] if i+1<len(r) else boot;cont=(~done[i]).float();g=(r[i]+gamma*nxt*cont-v[i]+gamma*lam*g*cont)*valid[i];adv[i]=g
    return adv,adv+v
