"""V24: fresh settled poses, exact V21 assets, nested candidate budgets.
No interaction, no learned policy, no negative graspability claims.
"""
import collections, math, os, time
from pathlib import Path
import numpy as np
import torch
from isaaclab.utils.math import matrix_from_quat, quat_from_matrix
from ral_isaac_tensor_executor import TensorExecutor
from cache_tools import read, sha, candidate_order

BUDGETS=(1,3,10,30)
def label(trials,geometry,selected,checks=None):
    if any(x["physical_success"] for x in trials):return "PHYSICAL_SUCCESS"
    if not geometry:return "NO_FIXED_PROXY_CLEAR_CANDIDATE"
    if not selected:
        checks=checks or []
        if any(x.get("path_preflight_passed") and x.get("proxy_clearance_passed") is False for x in checks):
            return "NO_FIXED_PROXY_CANDIDATE_AFTER_SYMMETRY"
        return "NO_EXECUTABLE_PATH_CANDIDATE"
    if len(trials)!=selected or any(x["status"].startswith(("RESET_","PLAN_","TRACKING_","PROXY_")) for x in trials):return "EXECUTION_UNRESOLVED"
    return "FINITE_PHYSICAL_TRIAL_FAILURE" if trials else "NO_PHYSICAL_TRIAL"

def run(a,sim,robot,obj,ctl,joint_ik,o,order,envs,rows,dt,physics,drop,snapshot,wait_settled,restore,evaluate,progress,context,case,done_dir,write,t,cpu):
    n=len(envs);dev=robot.device
    cache=Path(os.environ["RAL_V24_CACHE"]);cfg=read(cache/"run_config.json")
    eps=max(float(cfg["gripper"]["clearance"]),float(os.environ.get("RAL_V24_CLEARANCE","0.003")))
    search=int(os.environ.get("RAL_V24_SEARCH","64"))
    if not a.top_k<=search<=256:raise ValueError("Invalid V24 preflight search")
    if len({x["object_id"] for x in rows})!=1:raise ValueError("V24 homogeneous object batches only")
    row=rows[0];oid=row["object_id"];meta=read(cache/oid/"meta.json")
    if meta.get("resolved_sha256",meta.get("asset_sha256"))!=row["source_sha256"]:raise ValueError("V24 cache/asset mismatch")
    if sha(Path(row["usd_path"]))!=row["source_sha256"]:raise ValueError("Asset changed")
    if abs(float(cfg["gripper"]["max_open"])-.08)>1e-6 or abs(float(cfg["gripper"]["approach"])-.10)>1e-6:raise ValueError("Incompatible cache protocol")
    with np.load(cache/oid/"cache.npz",allow_pickle=False) as z:
        T=z["grasp_tcp_object"].copy();V=z["fixed_sweep_vertices"].copy();W=z["width_m"].copy();valid=z["fixed_valid"].astype(bool)
    if not len(T) or V.ndim!=3 or V.shape[0]!=len(T) or valid.shape!=(len(T),) or W.shape!=(len(T),) or not np.isfinite(T).all() or not np.isfinite(V).all() or not np.isfinite(W).all():raise ValueError("Invalid fixed cache")
    vertices=t(V);mask=torch.as_tensor(valid,device=dev);exe=TensorExecutor(robot,ctl,joint_ik,o,physics,dt)
    total=collections.Counter();hist=collections.Counter();budget={str(k):collections.Counter() for k in BUDGETS if k<=a.top_k};rounds=[]
    write(a.out/"v24_provenance.json",dict(protocol="ral_v24_2_fixed_cache_execution_path",candidate_orientation_revision="shared_pregrasp_approach_lift_path_preflight",code_commit_sha=os.environ.get("RAL_V24_CODE_SHA","unknown"),code_branch=os.environ.get("RAL_V24_CODE_BRANCH","unknown"),code_worktree_dirty=os.environ.get("RAL_V24_CODE_DIRTY","unknown"),object_id=oid,asset_sha256=row["source_sha256"],cache_sha256=sha(cache/oid/"cache.npz"),cache_meta_sha256=sha(cache/oid/"meta.json"),clearance_m=eps,settle_window_s=a.settle_window_s,settle_timeout_s=a.settle_timeout_s,settle_linear_mps=a.settle_linear_mps,settle_angular_radps=a.settle_angular_radps,settle_position_m=a.settle_position_m,settle_angle_deg=a.settle_angle_deg,search_budget=search,physical_budget=a.top_k,worlds=n,seed=a.seed,privileged_pose=True,gpu_geometry=True,graspnet_calls=0,training=False))
    start=time.monotonic()
    def publish(status):
        write(a.out/"v24_summary.json",dict(protocol="ral_v24_2_fixed_cache_execution_path",status=status,code_commit_sha=os.environ.get("RAL_V24_CODE_SHA","unknown"),code_branch=os.environ.get("RAL_V24_CODE_BRANCH","unknown"),object_id=oid,worlds=n,rounds_completed=len(rounds),rounds_requested=a.rounds,settle_window_s=a.settle_window_s,settle_timeout_s=a.settle_timeout_s,totals=dict(total),trial_statuses=dict(hist),budget={k:dict(v) for k,v in budget.items()},rounds=rounds,wall_seconds=time.monotonic()-start,formal_ready=False))
    publish("RUNNING")
    for r in range(a.rounds):
        tick=time.monotonic();context.update(round=r,batch=f"r{r:07d}_v242")
        rng=np.random.default_rng(a.seed+10007*r)
        stable,settle=drop(rng,r,reference_poses=[None]*n);snap=snapshot()
        pose=snap["pose"];rot=matrix_from_quat(pose[:,3:7]);local=pose[:,:3]-o
        # For homogeneous batches evaluate all cached swept vertices on CUDA.
        # Chunk to bound temporary N x candidate x vertex memory.
        m=torch.empty((n,len(T)),device=dev)
        for j in range(0,len(T),256):
            m[:,j:j+256]=torch.einsum("ni,kvi->nkv",rot[:,2,:],vertices[j:j+256]).amin(2)+local[:,2,None]
        m[:,~mask]=-torch.inf
        margins=m.cpu().numpy();rr=rot.cpu().numpy();pp=pose[:,:3].cpu().numpy()
        pools=[];audits=[]
        for i in range(n):
            ix=candidate_order(T,margins[i],valid,search,eps) if bool(stable[i]) else []
            pool=[]
            for rank,k in enumerate(ix,1):
                R=rr[i]@T[k,:3,:3];p=rr[i]@T[k,:3,3]+pp[i]
                pool.append(dict(rank=rank,proposal_rank=rank,score=float(margins[i,k]),score_kind="proxy_clearance_m_not_probability",width_m=float(W[k]),tcp=p.tolist(),rotation=R.tolist(),approach=R[:,2].tolist(),finger_clearance_m=float(margins[i,k]),candidate_id=int(k),proposal_source="v21_fixed_open_cache",conflict_local_tcp=T[k,:3,3].tolist(),conflict_local_rotation=T[k,:3,:3].tolist(),conflict_sweep_vertices=V[k].tolist(),conflict_clearance_m=eps))
            if bool(stable[i]):
                valid_margins=margins[i,valid]
                if valid_margins.size:
                    best_j=int(np.argmax(valid_margins));best_margin=float(valid_margins[best_j])
                    clearance_ge_0=int(np.count_nonzero(valid_margins>=0.0))
                    clearance_ge_threshold=int(np.count_nonzero(valid_margins>=eps))
                    clearance_ge_3mm=int(np.count_nonzero(valid_margins>=0.003))
                    clearance_ge_10mm=int(np.count_nonzero(valid_margins>=0.010))
                    margin_quantiles=np.quantile(valid_margins,[0.1,0.5,0.9]).tolist()
                    best_candidate_id=int(np.flatnonzero(valid)[best_j])
                else:
                    best_margin=None;clearance_ge_0=0;clearance_ge_threshold=0;clearance_ge_3mm=0;clearance_ge_10mm=0;margin_quantiles=[];best_candidate_id=None
            else:
                valid_margins=np.asarray([],dtype=float);best_margin=None;clearance_ge_0=None;clearance_ge_threshold=None;clearance_ge_3mm=None;clearance_ge_10mm=None;margin_quantiles=[];best_candidate_id=None
            pools.append(pool);audits.append(dict(env=envs[i],stable=bool(stable[i]),
                valid_cache_candidates=int(valid.sum()),geometry_count=clearance_ge_threshold,
                clearance_threshold_m=eps,clearance_ge_0mm=clearance_ge_0,
                clearance_ge_threshold=clearance_ge_threshold,clearance_ge_3mm=clearance_ge_3mm,
                clearance_ge_10mm=clearance_ge_10mm,max_proxy_clearance_m=best_margin,
                best_candidate_id=best_candidate_id,proxy_clearance_quantiles_m=margin_quantiles,
                proposal_count=len(pool),endpoint_checks=[],trajectory_checks=[],selected_ids=[]))
        selected=[[] for _ in envs]
        for k in range(max(map(len,pools),default=0)):
            active=torch.tensor([bool(stable[i]) and k<len(pools[i]) and len(selected[i])<a.top_k for i in range(n)],dtype=torch.bool,device=dev)
            if not bool(active.any()):break
            gp,gq,_=ctl.tcp_pose();gp=gp.clone();gq=gq.clone();direction=torch.zeros_like(gp);direction[:,2]=-1
            ix=torch.where(active)[0].cpu().tolist()
            for i in ix:
                b=pools[i][k];gp[i]=t(b["tcp"]);gq[i]=quat_from_matrix(t(b["rotation"]));direction[i]=t(b["approach"])
            chosen_q,ok,flip,path_diag=exe.choose_grasp_orientation_path(gp,gq,direction,active)
            for i in ix:
                b=pools[i][k]
                path_info={}
                for phase_name in ("pregrasp","approach","lift"):
                    phase=path_diag["phases"][phase_name]
                    clear_value=float(phase["min_clearance_m"][i])
                    step_value=float(phase["max_joint_step_rad"][i])
                    error_value=float(phase["max_path_error_m"][i])
                    path_info[phase_name]=dict(
                        passed=bool(phase["passed"][i]),
                        min_clearance_m=clear_value if math.isfinite(clear_value) else None,
                        max_joint_step_rad=step_value if math.isfinite(step_value) else None,
                        max_path_error_m=error_value if math.isfinite(error_value) else None,
                        segments=int(phase["segments"][i]))
                path_clear=float(path_diag["min_clearance_m"][i])
                path_cost=float(path_diag["total_joint_travel_rad"][i])
                check=dict(candidate_id=b["candidate_id"],proposal_rank=b["proposal_rank"],
                    passed=bool(ok[i]),path_preflight_passed=bool(ok[i]),path_preflight=path_info,
                    path_min_clearance_m=path_clear if math.isfinite(path_clear) else None,
                    path_joint_travel_rad=path_cost if math.isfinite(path_cost) and path_cost<1e5 else None,
                    symmetry_flipped=bool(flip[i]),selected=False)
                if bool(ok[i]):
                    # IMPORTANT: the IK preflight may choose the 180-degree
                    # parallel-jaw symmetry. Carry that exact orientation into
                    # execution AND into the object-local replay geometry.
                    rw=np.asarray(cpu(matrix_from_quat(chosen_q[i])),dtype=np.float64)
                    r_old=np.asarray(b["conflict_local_rotation"],dtype=np.float64)
                    r_local=rr[i].T@rw
                    delta=r_local@r_old.T
                    tcp_local=np.asarray(b["conflict_local_tcp"],dtype=np.float64)
                    sweep_old=np.asarray(b["conflict_sweep_vertices"],dtype=np.float64)
                    sweep_new=(sweep_old-tcp_local)@delta.T+tcp_local
                    chosen_margin=float((sweep_new@rr[i,2,:]).min()+local[i,2])
                    check.update(chosen_proxy_clearance_m=chosen_margin,proxy_clearance_passed=bool(chosen_margin>=eps))
                    if chosen_margin>=eps:
                        chosen=dict(b,rank=len(selected[i])+1,rotation=rw.tolist(),approach=rw[:,2].tolist(),
                                    conflict_local_rotation=r_local.tolist(),conflict_sweep_vertices=sweep_new.tolist(),
                                    score=chosen_margin,finger_clearance_m=chosen_margin,
                                    symmetry_flipped=bool(flip[i]),endpoint_preflight=True,trajectory_preflight=True)
                        selected[i].append(chosen);audits[i]["selected_ids"].append(b["candidate_id"]);check["selected"]=True
                audits[i]["endpoint_checks"].append(check)
                audits[i]["trajectory_checks"].append(check)
        folder=a.out/"batches"/context["batch"];folder.mkdir(parents=True,exist_ok=True)
        write(folder/"v24_geometry.json",dict(records=audits))
        progress("v24_trajectory_preflight_complete",stable=int(stable.sum()),selected=sum(map(len,selected)))
        states,_=evaluate(folder,stable,"v24_fresh_random",[None]*n,a.seed+10007*r,settle,manual_candidates=selected)
        by={b["env"]:b for b in states};records=[];cnt=collections.Counter()
        for i,e in enumerate(envs):
            au=audits[i];b=by.get(e);cnt["requested"]+=1
            if not bool(stable[i]):
                status="SETTLING_UNRESOLVED";rec=dict(env=e,object_id=oid,label=status,geometry=au,pose_local=cpu(torch.cat((local[i],pose[i,3:7]))),trials=[])
            elif b is None:raise RuntimeError("Stable environment missing from evaluator")
            else:
                cnt["stable"]+=1;tr=b["trials"];status=label(tr,au["geometry_count"],len(selected[i]),au["trajectory_checks"])
                rec=dict(b,label=status,geometry=au,physical_transition=False)
                for x in tr:hist[x["status"]]+=1
                cnt["candidate_attempts"]+=len(tr)
            cnt[status]+=1;records.append(rec)
            # Nested budget is selected-candidate attempt count, not proposal
            # rank or complete independent reruns. All requested denominator.
            tr=rec["trials"]
            for key,v in budget.items():
                k=int(key);v["requested"]+=1
                if bool(stable[i]):v["stable"]+=1
                if any(x["physical_success"] for x in tr[:k]):v["success"]+=1
                if len(tr)>=k:v["reached_budget"]+=1
                if len(selected[i])>=k:v["selected_at_least_budget"]+=1
                if bool(stable[i]) and len(tr)<k and not any(x["physical_success"] for x in tr):v["short_pool_no_success"]+=1
        total.update(cnt);rounds.append(dict(round=r,seconds=time.monotonic()-tick,**dict(cnt)))
        write(folder/"states.json",dict(protocol="ral_v24_2_fixed_cache_execution_path",states=records,training=False))
        write(done_dir/f"round_{r:07d}.json",dict(round=r,states=records,transitions=[],random_requested=n,stable_random=int(stable.sum())))
        publish("RUNNING");print("V24_ROUND",oid,r,dict(cnt),flush=True)
    publish("COMPLETE");return 0
