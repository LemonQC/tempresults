"""Conservative wrist-only top-down grasp proposals for SR5.
No simulator object pose, mesh, contact force, or external camera is used.
A proposal is not a success: normal IK, path and physical hold checks apply.
"""
import numpy as np

def topdown_candidates(target, scene, camera_p, camera_R, table_z=0.):
    target=np.asarray(target,dtype=float)@camera_R.T+camera_p
    scene=np.asarray(scene,dtype=float)@camera_R.T+camera_p
    target=target[np.isfinite(target).all(1)]
    scene=scene[np.isfinite(scene).all(1)]
    if len(target)<128 or len(scene)<128:return []
    # Robust visible silhouette and height; conservative full-width estimate.
    top=float(np.quantile(target[:,2],.98))
    low=float(np.quantile(target[:,2],.02))
    if top-table_z<.012:return []
    xy=target[:,:2]
    cov=np.cov(xy.T)
    _,axes=np.linalg.eigh(cov)
    theta=np.arctan2(axes[1,0],axes[0,0])
    options=[]
    for k in range(12):
        ang=theta+k*np.pi/12
        x=np.array([np.cos(ang),np.sin(ang),0.])
        z=np.array([0.,0.,-1.]);y=np.cross(z,x)
        R=np.stack([x,y,z],axis=1)
        uv=target@R[:,:2]
        lo,hi=np.quantile(uv,[.01,.99],axis=0)
        width=float(hi[0]-lo[0])
        if not .006<=width<=.074:continue
        center=R[:,:2]@((lo+hi)*.5)
        # TCP is 16.5 mm behind the distal fingertip. 8--14 mm insertion
        # measured from the observed top, not the object's hidden center.
        insertion=min(.014,max(.008,.55*(top-table_z)))
        center[2]=max(table_z+.021,top+.0165-insertion)
        pts=(target-center)@R
        # Reject if little visible support is inside the closing slab.
        slab=(np.abs(pts[:,1])<=.012)&(pts[:,2]>=-.0385)&(pts[:,2]<=.0165)
        if slab.sum()<32:continue
        # Check actual open jaw envelopes over the vertical approach.
        ctx=(scene-center)@R
        obstruction=((np.abs(ctx[:,0])>=.039)&(np.abs(ctx[:,0])<=.054)&
                     (np.abs(ctx[:,1])<=.014)&(ctx[:,2]>=-.139)&(ctx[:,2]<=.018))
        if int(obstruction.sum())>3:continue
        support=float(slab.mean())
        quality=support+.25*(.074-width)/.074
        options.append(dict(rank=1001+k,score=float(quality),width_m=width,
            tcp=center.tolist(),rotation=R.tolist(),approach=z.tolist(),
            finger_clearance_m=float(center[2]-.0165-table_z),
            approach_retraction_m=0.,proposal_source="wrist_silhouette_topdown",
            visible_support_points=int(slab.sum()),visible_obstruction_points=int(obstruction.sum()),
            insertion_m=float(top-(center[2]-.0165))))
    return sorted(options,key=lambda b:b["score"],reverse=True)

def diverse_pool(learned, geometric, limit, previous):
    """Interleave families and avoid retrying the same pose if alternatives exist."""
    def different(b,h):
        p=np.asarray(b["tcp"]);q=np.asarray(h["tcp"])
        R=np.asarray(b["rotation"]);S=np.asarray(h["rotation"])
        return np.linalg.norm(p-q)>.012 or abs(R[:,0]@S[:,0])<.94 or R[:,2]@S[:,2]<.94
    ordered=[]
    for i in range(max(len(learned),len(geometric))):
        if i<len(geometric):ordered.append(geometric[i])
        if i<len(learned):ordered.append(learned[i])
    novel=[b for b in ordered if all(different(b,h) for h in previous)]
    repeat=[b for b in ordered if not all(different(b,h) for h in previous)]
    return (novel+repeat)[:limit]
