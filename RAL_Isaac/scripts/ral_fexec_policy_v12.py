"""Frozen grasp ranker and one-step action-value policy for matched simulation branches."""
import math
import numpy as np
import torch
from ral_fexec_offline_ablation_v10 import Ablation
from ral_export_fexec_pilot_v7 import candidate_geometry

def load_points(path):
    with np.load(path,allow_pickle=False) as z:
        pc=z["target_points_local"].astype(np.float32)
    if pc.ndim!=2 or pc.shape[1]!=3 or len(pc)<128 or not np.isfinite(pc).all():
        raise ValueError("Invalid target points")
    return pc

def load_ranker(path):
    net=Ablation("target")
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return net.eval()

def score_grasps(net,pc,gs):
    if not gs:return []
    xs=[]; widths=[]
    for g in gs:
        if not candidate_geometry(g):raise ValueError("Invalid grasp geometry")
        R=np.asarray(g["rotation"],dtype=np.float32)
        if not np.allclose(R.T@R,np.eye(3),atol=.01) or np.linalg.det(R)<.99:
            raise ValueError("Invalid grasp rotation")
        p=np.asarray(g["tcp_local"],dtype=np.float32)
        tp=((pc-p)@R)[np.linspace(0,len(pc)-1,256,dtype=int)]*10
        xs.append(np.concatenate([np.column_stack([tp,np.ones(256)]),np.zeros((256,4))]).astype(np.float32))
        widths.append(g["width_m"]*10)
    with torch.no_grad():
        v=net(torch.from_numpy(np.stack(xs)),torch.tensor(widths,dtype=torch.float32),torch.zeros(len(gs))).sigmoid()
    if not torch.isfinite(v).all():raise ValueError("Nonfinite grasp score")
    return v.tolist()

def geometry(pc):
    lo=pc.min(0);hi=pc.max(0);center=(hi+lo)/2
    cov=np.cov(pc[:,:2].T)
    vals,vec=np.linalg.eigh(cov)
    axis=vec[:,1]
    # Resolve eigenvector sign deterministically.
    if axis[np.argmax(np.abs(axis))]<0:axis=-axis
    return lo,hi,center,axis,vals

def actions(pc):
    lo,hi,c,axis,_=geometry(pc)
    other=np.array([-axis[1],axis[0]])
    output=[]
    for d in (axis,-axis,other,-other):
        radius=float(np.abs((pc[:,:2]-c[:2])@d).max())
        start=c.astype(float).copy();start[:2]-=d*(radius+.065)
        start[2]=max(.045,float(lo[2]+.65*(hi[2]-lo[2])))
        end=start.copy();end[:2]+=d*(2*radius+.10)
        # Reject proposals outside the bounded table corridor, rather than clip them.
        ok=all(.21<=v[0]<=1.09 and abs(v[1])<=.34 and .045<=v[2]<=.29 for v in (start,end))
        output.append(np.stack([start,end]).tolist() if ok else None)
    return output

def features(pc,grasp_scores,action):
    lo,hi,c,axis,vals=geometry(pc)
    f=[*(hi-lo).tolist(),float(c[0]),float(c[1]),float(lo[2]),
       float(math.sqrt(max(0,vals[0]))),float(math.sqrt(max(0,vals[1]))),
       float(max(grasp_scores,default=0)),len(grasp_scores)/10.]
    if action is None:return [*f,0.,0.,0.,0.,0.,0.]
    st,en=np.asarray(action,dtype=float);delta=en-st;length=float(np.linalg.norm(delta))
    if length<=1e-6:raise ValueError("Degenerate action")
    d=delta/length
    return [*f,1.,float(d[0]),float(d[1]),float(abs(d[:2]@axis)),length,float(st[2]-lo[2])]

def action_score(model,feature):
    z=(np.asarray(feature)-np.asarray(model["mean"]))/np.asarray(model["scale"])
    logit=float(z@np.asarray(model["weight"])+model["bias"])
    return float(1/(1+np.exp(-np.clip(logit,-40,40))))

def budget_outcome(state):
    """Observed success under fixed budget, NOT an intrinsic graspability label."""
    if not state:return None
    if state.get("physical_success") is True:return 1
    if state.get("label")=="NO_ELIGIBLE_CANDIDATE":return 0
    trials=state.get("trials",[])
    if not trials or any(t.get("status")=="RESET_MISMATCH" for t in trials):return None
    if state.get("label") in ("UNKNOWN_OBSERVATION","UNKNOWN_INFERENCE"):return None
    return 0
