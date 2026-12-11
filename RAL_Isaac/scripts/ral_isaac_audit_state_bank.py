#!/usr/bin/env python3
"""Read-only CPU audit of committed state-bank rounds and phase diagnostics."""
import argparse, json, math
from pathlib import Path
from collections import Counter, defaultdict

def read(p):
    return json.loads(p.read_text())

def stats(values):
    v=sorted(float(x) for x in values if isinstance(x,(int,float)) and math.isfinite(x))
    if not v:return None
    return dict(n=len(v),median=round(v[len(v)//2],5),p90=round(v[int(.9*(len(v)-1))],5),max=round(v[-1],5))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    g=a.group
    mapping=read(g/"world_mapping.json")
    ix={int(e):i for i,e in enumerate(mapping["env_ids"])}
    labels=defaultdict(Counter); failures=Counter(); rejected=defaultdict(Counter)
    reasons=defaultdict(Counter); metrics=defaultdict(lambda:defaultdict(list))
    examples=defaultdict(list); missing=0
    rounds=sorted((g/"rounds").glob("round_*.json"))
    for f in rounds:
        for s in read(f)["states"]:
            oid=s["object_id"];e=int(s["env"]);i=ix[e];label=s["label"]
            labels[oid][label]+=1
            c=s.get("graspnet_counts") or {}
            if label=="NO_ELIGIBLE_CANDIDATE":
                stages=("raw_count","width_eligible","target_eligible","after_nms","after_collision","selected_count")
                first=next((k for k in stages if c.get(k)==0),None)
                rejected[oid][first or ("collector_pose_filter" if c.get("selected_count",0)>0 else "missing_counts")]+=1
            batch=s["state_id"].rsplit(":",2)[-2]
            for k,trial in enumerate(s.get("trials",[])):
                status=trial["status"];failures[status]+=1
                phase={"TRACKING_FAILED_PREGRASP":"pregrasp","TRACKING_FAILED_APPROACH":"approach","TRACKING_FAILED_LIFT":"lift"}.get(status)
                if phase is None:continue
                q=g/"batches"/batch/f"trial_{k:02d}.json"
                if not q.is_file():missing+=1;continue
                d=next((x for x in read(q)["stages"] if x["phase"]==phase),None)
                if d is None:missing+=1;continue
                def get(key):
                    v=d.get(key)
                    return v[i] if isinstance(v,list) and i<len(v) else None
                z=get("min_finger_z_m");margin=get("joint_limit_margin_rad");stall=get("stalled_steps")
                pos=get("final_position_error_m");rot=get("final_rotation_error_rad")
                w=get("waypoint_count");last=get("last_waypoint")
                if z is not None and z<-.003:reason="geometric_clearance_trigger_possible"
                elif margin is not None and margin<=.001:reason="joint_limit_saturation_possible"
                elif stall is not None and stall>=160:reason="stall_threshold_reached"
                elif get("done") and (pos is not None and pos>=.012 or rot is not None and rot>=.10):reason="endpoint_drift"
                elif d["steps"]>={"pregrasp":960,"approach":480,"lift":1200}[phase]:reason="phase_budget_exhausted"
                elif get("bad"):reason="other_abort_or_waypoint_age"
                else:reason="other_tracking_failure"
                reasons[phase][reason]+=1
                for name,value in (("position_error_m",pos),("rotation_error_rad",rot),("min_finger_z_m",z),("joint_limit_margin_rad",margin),("stalled_steps",stall),("waypoint_fraction",last/w if w and last is not None else None)):
                    metrics[phase][name].append(value)
                key=phase+":"+reason
                if len(examples[key])<2:
                    examples[key].append(dict(object_id=oid,env=e,round=f.stem,batch=batch,trial=k,pose_local=s["pose_local"],joint_pos=s["joint_pos"],candidate=trial["candidate"],stage_steps=d["steps"],position_error_m=pos,rotation_error_rad=rot,min_finger_z_m=z,joint_limit_margin_rad=margin,stalled_steps=stall,last_waypoint=last,waypoint_count=w,done=get("done"),bad=get("bad"),target_local=get("target_local"),actual_local=get("actual_local")))
    report=dict(group=str(g),completed_rounds=len(rounds),labels_by_object=labels,trial_status=failures,
        no_eligible_first_zero_stage_by_object=rejected,tracking_diagnostic_buckets=reasons,
        tracking_metrics={k:{n:stats(v) for n,v in m.items()} for k,m in metrics.items()},
        representative_failures=examples,missing_phase_records=missing,
        caveat="Heuristic diagnostic buckets from recorded metrics, not proven causal classification; joint limit margin is final only.")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="representative_failures"},indent=2))
if __name__=="__main__":main()
