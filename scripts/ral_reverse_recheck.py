#!/usr/bin/env python3
"""Re-evaluate existing RAL reverse PPO checkpoints on one common test manifest.

No training, no changes to the existing bank. Direct grasp is measured first.
Terminal grasp is tested on every valid policy episode regardless of pose success.
Reports distinguish direct-first task success and forced manipulation diagnostics.
The old training pools may differ; this is a matched evaluation, not a claim
of matched training. CPU terminal verification remains a pose-transfer test.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from ral_reverse_ppo import Task, ActorCritic, evaluate
from ral_reverse_bank import GoalAudit
from ral_reverse_verify import check_final
from ral_sr5_v9_grasp_audit import dump, serial

def load_json(p):
    return json.loads(p.read_text())

def accepted(gate,key):
    return {int(x["index"]) for x in gate["checks"][key] if x["accepted"]}

def checkpoint(path,device):
    # Only load locally generated policy state dictionaries.
    try:return torch.load(path,map_location=device,weights_only=True)
    except TypeError:return torch.load(path,map_location=device)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank",required=True,type=Path)
    p.add_argument("--runs",required=True,nargs=2,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    if a.runs[0].name==a.runs[1].name:
        p.error("run directory names must differ")
    if (a.out/"summary.json").exists():
        p.error("use a fresh output directory to preserve evidence")
    a.out.mkdir(parents=True,exist_ok=True)
    cfg=load_json(a.bank.parent.parent/"config.json")
    with np.load(a.bank,allow_pickle=False) as f:z={k:f[k] for k in f.files}
    sig=str(z["signature"].item())
    configs=[load_json(r/"config.json") for r in a.runs]
    gates=[load_json(r/"gpu_gate.json") for r in a.runs]
    if {c["mode"] for c in configs}!={"random","reverse"}:
        raise RuntimeError("expected random and reverse runs")
    for r,c in zip(a.runs,configs):
        if c["model_signature"]!=sig or c["bank_config"]!=cfg:
            raise RuntimeError("bank/model/config mismatch "+str(r))
        if Path(c["bank"]).resolve()!=a.bank.resolve():
            raise RuntimeError("different bank path "+str(r))
        # Also validate originally recorded starts and targets against the bank.
        rr=load_json(r/"eval_summary.json")["results"]
        with np.load(r/"eval_poses.npz",allow_pickle=False) as f:
            for j,x in enumerate(rr):
                if not np.allclose(f["start_qpos"][j],z["eval_pool"][x["eval_index"]],rtol=0,atol=1e-7):
                    raise RuntimeError("old recorded start mismatch")
                if not np.allclose(f["goal_qpos"][j],z["goals"][x["goal_id"]],rtol=0,atol=1e-7):
                    raise RuntimeError("old recorded goal mismatch")
    fields=("envs","device","horizon","pos_step","rot_step","servo_profile",
            "collision_mode","deep_contact_m","no_graph","seed","updates","steps",
            "epochs","minibatch","lr")
    for key in fields:
        if configs[0][key]!=configs[1][key]:
            raise RuntimeError("run configurations differ: "+key)
    common_goals=sorted(set(gates[0]["eligible_goal_ids"])&set(gates[1]["eligible_goal_ids"]))
    common_eval=sorted(accepted(gates[0],"eval_pool")&accepted(gates[1],"eval_pool"))
    history=[]
    for r,c,g in zip(a.runs,configs,gates):
        h=load_json(r/"training_history.json")
        history.append(dict(run=str(r),mode=c["mode"],updates=len(h),
            transitions=h[-1]["transitions"] if h else 0,
            episodes=sum(x["episodes"] for x in h),
            goal_reached=sum(x["goal_reached"] for x in h),
            touched=sum(x["episodes_touched"] for x in h),
            invalid=sum(x["invalid"] for x in h),
            eligible_goal_ids=g["eligible_goal_ids"],pool_accepted=g["pool_accepted"],
            last_20_updates=h[-20:]))
    manifest=dict(protocol="common_checkpoint_evaluation_v1",bank=str(a.bank),
        bank_sha256=hashlib.sha256(a.bank.read_bytes()).hexdigest(),model_signature=sig,
        common_goal_ids_before_recheck=common_goals,common_eval_ids_before_recheck=common_eval,
        old_gate_differences={k:dict(random_or_first_only=sorted(accepted(gates[0],k)-accepted(gates[1],k)),
            second_only=sorted(accepted(gates[1],k)-accepted(gates[0],k)))
            for k in ("goals","random_pool","reverse_pool","eval_pool")},
        training_pools_identical=all(accepted(gates[0],k)==accepted(gates[1],k)
            for k in ("goals","random_pool","reverse_pool")) and gates[0]["eligible_goal_ids"]==gates[1]["eligible_goal_ids"],
        training_history=history)
    dump(a.out/"manifest.json",manifest)
    # Audit EVERY independent evaluation state, not just the old chosen pairs.
    cpu_cfg=dict(cfg);cpu_cfg.update(strict_settle_only=True,push_distance=.09)
    cpu=GoalAudit(Path(str(z["scene"].item())),SimpleNamespace(**cpu_cfg))
    if cpu.signature!=sig:raise RuntimeError("native verification signature mismatch")
    direct={}
    for i,state in enumerate(z["eval_states"]):
        r=cpu.evaluate_grasp(state,a.out/"direct"/f"eval_{i:04d}")
        direct[i]=dict(status=r["status"],physical_grasp=bool(r["label"]),
                       executed_candidates=r["executed"])
        dump(a.out/"direct_audit.json",dict(results=direct,
            episodes=len(direct),successes=sum(x["physical_grasp"] for x in direct.values())))
    print("REVERSE_DIRECT_AUDIT",json.dumps(dict(episodes=len(direct),
        successes=sum(x["physical_grasp"] for x in direct.values()),
        failed=[i for i,x in direct.items() if not x["physical_grasp"]])),flush=True)
    def finish(status,rows):
        s=dict(status=status,manifest=manifest,direct_audit=direct,runs=rows,
               note="goal pose and physical grasp are separate; bounded oracle, not GraspNet")
        dump(a.out/"summary.json",s)
        print("REVERSE_RECHECK_SUMMARY",json.dumps(dict(status=status,
            direct_episodes=len(direct),direct_successes=sum(x["physical_grasp"] for x in direct.values()),
            runs=[{k:v for k,v in r.items() if k!="results"} for r in rows]),default=serial),flush=True)
        return 0
    if not common_goals or not common_eval:
        return finish("NO_COMMON_EVALUATION_SUPPORT",[])
    # One actual GPU gate for both policies, one fixed goal choice per test state.
    opt=SimpleNamespace(**configs[0])
    torch.manual_seed(opt.seed)
    task=Task(opt,z,cfg)
    gi,gcheck=task.gate(z["goals"][common_goals])
    ei,echeck=task.gate(z["eval_pool"][common_eval])
    goals=[common_goals[i] for i in gi]
    evals=[common_eval[i] for i in ei]
    pairs=[]
    for i in evals:
        choices=[g for g in goals if task.not_goal(z["eval_pool"][i],z["goals"][g])]
        if not choices:continue
        # Fixed nearest target (same rule, no policy-specific selection).
        # This is a diagnostic geometric rule, not learned reachability.
        def cost(g):
            from ral_reverse_bank import pose_gap
            dp,dr=pose_gap(z["eval_pool"][i],z["goals"][g],task.free)
            return dp/task.pos_tol+dr/task.rot_tol,g
        pairs.append((int(i),int(min(choices,key=cost))))
    manifest.update(common_goals=goals,common_evaluation_pairs=pairs,
        fresh_goal_checks=gcheck,fresh_eval_checks=echeck,
        direct_failed_pairs=sum(not direct[i]["physical_grasp"] for i,g in pairs))
    dump(a.out/"manifest.json",manifest)
    if not pairs:return finish("NO_COMMON_STABLE_PAIRS",[])
    task.eval_pairs=pairs
    rows=[]
    for r,c in zip(a.runs,configs):
        folder=a.out/c["mode"];folder.mkdir(exist_ok=True)
        ck=checkpoint(r/"policy.pt",task.device)
        if ck["obs_dim"]!=task.obs().shape[1] or ck["update"]!=c["updates"]-1:
            raise RuntimeError("checkpoint shape or completion mismatch "+str(r))
        net=ActorCritic(ck["obs_dim"]).to(task.device)
        net.load_state_dict(ck["model"]);net.eval()
        report=evaluate(task,net,folder)
        with np.load(folder/"eval_poses.npz",allow_pickle=False) as f:
            end=f["end_qpos"].copy()
        episodes=[]
        for j,x in enumerate(report["results"]):
            i,g=pairs[j]
            if (x["eval_index"],x["goal_id"])!=(i,g):raise RuntimeError("pair mismatch")
            d=direct[i]
            if x["invalid"]:
                final=dict(status="INVALID_POLICY",physical_grasp=False)
            else:
                final=check_final(cpu,end[j],folder/"physical"/f"episode_{j:04d}",cpu_cfg)
            # Do not turn a failed goal pose into a failed physical grasp.
            # Direct-first deployment does not manipulate already graspable states.
            task_success=True if d["physical_grasp"] else final["physical_grasp"]
            episodes.append(dict(**x,direct=d,forced_terminal_grasp=final,
                                 direct_first_success=task_success))
        failed=[x for x in episodes if not x["direct"]["physical_grasp"]]
        dpass=len(episodes)-len(failed)
        row=dict(mode=c["mode"],episodes=len(episodes),direct_successes=dpass,
            goal_reached=sum(x["goal_reached"] for x in episodes),
            touched=sum(x["touched"] for x in episodes),
            invalid=sum(x["invalid"] for x in episodes),
            terminal_grasp_successes=sum(x["forced_terminal_grasp"]["physical_grasp"] is True for x in episodes),
            terminal_grasp_unknown=sum(x["forced_terminal_grasp"]["physical_grasp"] is None for x in episodes),
            direct_failed_episodes=len(failed),
            rescued=sum(x["forced_terminal_grasp"]["physical_grasp"] is True for x in failed),
            rescue_unknown=sum(x["forced_terminal_grasp"]["physical_grasp"] is None for x in failed),
            direct_first_successes=sum(x["direct_first_success"] is True for x in episodes),
            results=episodes)
        row["rescue_rate"]=row["rescued"]/len(failed) if failed else None
        dump(folder/"physical_summary.json",row);rows.append(row)
    return finish("NO_DIRECT_FAILURES_IN_MATCHED_SET" if not manifest["direct_failed_pairs"] else
                  "MATCHED_EVALUATION_COMPLETE",rows)

if __name__=="__main__":
    raise SystemExit(main())
