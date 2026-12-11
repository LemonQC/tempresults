"""Offline kinematic IK from the calibrated six-revolute SR5 home Jacobian.
No simulator state writes or physical steps in the solver. Validate against
independent PhysX configurations before use. World XYZ, WXYZ quaternion.
"""
import torch
from isaaclab.utils.math import matrix_from_quat, quat_from_matrix
from ral_isaac_sr5_control import orientation_error

class JointIK:
    def __init__(self, home, p, q, jac, limits):
        self.home=home.clone()
        self.p=p.clone()
        self.r=matrix_from_quat(q).clone()
        self.limits=limits.clone()
        w=jac[:,3:,:].transpose(1,2)
        norm=w.norm(dim=-1,keepdim=True)
        if not bool(torch.isfinite(jac).all() and ((norm-1).abs()<.02).all()):
            raise ValueError("JointIK requires six unit revolute axes")
        self.w=w/norm
        self.axis_p=p[:,None,:]+torch.cross(self.w,jac[:,:3,:].transpose(1,2),dim=-1)
        self.eye=torch.eye(3,device=p.device,dtype=p.dtype)
        self.eye6=torch.eye(6,device=p.device,dtype=p.dtype)

    def fk(self,q,ids):
        # Product of exponentials, expressed around the measured home pose.
        angles=q-self.home[ids]
        w0=self.w[ids];a0=self.axis_p[ids]
        r=self.eye.expand(len(q),3,3).clone()
        t=torch.zeros_like(q[:,:3])
        ws=[];ps=[]
        for j in range(6):
            w=w0[:,j];a=a0[:,j]
            ws.append((r@w.unsqueeze(-1)).squeeze(-1))
            ps.append((r@a.unsqueeze(-1)).squeeze(-1)+t)
            x,y,z=w.unbind(-1);zero=torch.zeros_like(x)
            k=torch.stack((zero,-z,y,z,zero,-x,-y,x,zero),-1).reshape(-1,3,3)
            th=angles[:,j,None,None]
            u=self.eye+th.sin()*k+(1-th.cos())*(k@k)
            delta=a-(u@a.unsqueeze(-1)).squeeze(-1)
            t=t+(r@delta.unsqueeze(-1)).squeeze(-1)
            r=r@u
        p=(r@self.p[ids].unsqueeze(-1)).squeeze(-1)+t
        rot=r@self.r[ids]
        w=torch.stack(ws,1);a=torch.stack(ps,1)
        jv=torch.cross(w,p[:,None,:]-a,dim=-1)
        jac=torch.cat((jv,w),-1).transpose(1,2)
        return p,quat_from_matrix(rot),jac

    def solve_near(self,gp,gq,current,active):
        """Warm-start local IK for small Cartesian waypoint steps.
        Fall back to the original multistart solver only for unresolved worlds.
        """
        ids=torch.arange(len(current),device=current.device)
        lo=self.limits[:,:,0];hi=self.limits[:,:,1]
        q=current.clone();w=q.new_tensor([1.,1.,1.,.35,.35,.35])
        best=q.clone();bc=torch.full((len(q),),float("inf"),device=q.device)
        for k in range(48):
            p,r,j=self.fk(q,ids)
            ep=gp-p;er=orientation_error(gq,r);pe=ep.norm(dim=1);ae=er.norm(dim=1)
            cost=pe+.15*ae
            better=active&(cost<bc)
            best=torch.where(better[:,None],q,best);bc=torch.where(better,cost,bc)
            done=(pe<.001)&(ae<.010)
            if bool((done|~active).all()):break
            jw=j*w[None,:,None];jt=jw.transpose(1,2)
            delta,info=torch.linalg.solve_ex(jw@jt+.015**2*self.eye6,(torch.cat((ep,er),1)*w).unsqueeze(-1))
            dq=torch.nan_to_num((jt@delta).squeeze(-1),nan=0.,posinf=0.,neginf=0.).clamp(-.08,.08)
            q=torch.where((active&~done&(info==0))[:,None],(q+dq).clamp(min=lo,max=hi),q)
        p,r,_=self.fk(best,ids);pe=(p-gp).norm(dim=1);ae=orientation_error(gq,r).norm(dim=1)
        ok=active&(pe<.002)&(ae<.020)
        unresolved=active&~ok
        if bool(unresolved.any()):
            fallback,valid,fp,fa,it=self.solve(gp,gq,current,unresolved)
            best=torch.where(unresolved[:,None],fallback,best)
            pe=torch.where(unresolved,fp,pe);ae=torch.where(unresolved,fa,ae)
            ok|=valid
        return best,ok,pe,ae,k+1

    def solve(self, gp, gq, current, active):
        n=len(current);dev=current.device
        idx=torch.arange(n,device=dev)
        # Deterministic alternate initializations, no manipulation heuristics.
        shifts=current.new_tensor([[0,0,0,0,0,0],[0,.45,-.45,0,0,0],
            [0,-.45,.45,0,0,0],[0,0,0,1.2,0,-1.2],[0,0,0,-1.2,0,1.2],
            [.5,0,0,0,0,0],[-.5,0,0,0,0,0]])
        seeds=len(shifts)+1
        ids=idx.repeat_interleave(seeds)
        init=torch.cat((current[:,None,:],self.home[:,None,:]+shifts[None]),1)
        lo=self.limits[ids,:,0];hi=self.limits[ids,:,1]
        q=init.reshape(-1,6).clamp(min=lo,max=hi)
        pgoal=gp[ids];rgoal=gq[ids];start=current[ids]
        best=q.clone();bc=torch.full((len(q),),float("inf"),device=dev)
        weight=q.new_tensor([1,1,1,.3,.3,.3])
        for k in range(120):
            p,r,j=self.fk(q,ids)
            ep=pgoal-p;er=orientation_error(rgoal,r)
            pe=ep.norm(dim=1);ae=er.norm(dim=1)
            cost=pe+.15*ae
            better=cost<bc
            best=torch.where(better[:,None],q,best);bc=torch.where(better,cost,bc)
            done=(pe<.0015)&(ae<.012)
            if k%8==0 and bool((done.reshape(n,seeds).any(1)|~active).all()):break
            jw=j*weight[None,:,None];jt=jw.transpose(1,2)
            v=torch.cat((ep,er),1)*weight
            sol,info=torch.linalg.solve_ex(jw@jt+.025**2*self.eye6,v.unsqueeze(-1))
            dq=(jt@sol).squeeze(-1)
            dq=torch.nan_to_num(dq,nan=0.,posinf=0.,neginf=0.).clamp(-.18,.18)
            q=torch.where((done|(info!=0)|~active[ids])[:,None],q,(q+dq).clamp(min=lo,max=hi))
        p,r,_=self.fk(best,ids)
        pe=(p-pgoal).norm(dim=1);ae=orientation_error(rgoal,r).norm(dim=1)
        ok=(pe<.003)&(ae<.025)&torch.isfinite(best).all(1)
        # Prefer a nearby configuration among valid solutions.
        cost=torch.where(ok,(best-start).norm(dim=1),1e3+pe+ae).reshape(n,seeds)
        sel=idx*seeds+cost.argmin(1)
        return best[sel],ok[sel]&active,pe[sel],ae[sel],k+1
