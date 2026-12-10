#!/usr/bin/env python3
"""List committed positive->hard collection pairs, or record one in one world.

This never trains or edits the source campaign. The child is regenerated
using the original randomized release pose, not forced into the final pose.
Fresh GraspNet inference and all eligible physical trials are rerun.
"""
import argparse,json,subprocess,sys,time
from pathlib import Path
from ral_isaac_manifest import read,write,sha

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--campaign",type=Path,required=True)
    p.add_argument("--list",action="store_true")
    p.add_argument("--object",help="Full gomp_seen ID")
    p.add_argument("--pair-index",type=int,default=0)
    p.add_argument("--out",type=Path)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--fps",type=int,default=15)
    a=p.parse_args()
    root=a.campaign.resolve();cfg=read(root/"campaign_config.json")
    pairs=[]
    for group in sorted(root.glob("group_*")):
        for f in sorted((group/"rounds").glob("round_*.json")):
            rr=read(f);by={s["state_id"]:s for s in rr["states"]}
            for tr in rr["transitions"]:
                if not tr.get("accepted") or tr.get("kind")!="random_pose_reset":continue
                parent=by.get(tr["parent_state_id"]);child=by.get(tr.get("child_state_id"))
                if not parent or not child or parent["label"]!="POSITIVE" or child["label"]!="HARD_BOUNDED":continue
                if a.object and parent["object_id"]!=a.object:continue
                trace=read(group/tr["trace"]);i=tr["trace_env_index"]
                origin=[trace["parent_pose"][i][j]-parent["pose_local"][j] for j in range(3)]
                release=list(trace["reset_pose"][i])
                release[:3]=[release[j]-origin[j] for j in range(3)]
                pairs.append(dict(group=group.name,round=rr["round"],parent=parent,child=child,release_pose_local=release))
    # Prefer short demonstrations, without changing labels or candidate budget.
    pairs.sort(key=lambda b:(len(b["parent"]["trials"])+len(b["child"]["trials"]),b["round"],b["group"]))
    for i,b in enumerate(pairs):
        print("RAL_PAIR_AVAILABLE",i,b["parent"]["object_id"],b["group"],"round",b["round"],
            "positive_trials",len(b["parent"]["trials"]),"hard_trials",len(b["child"]["trials"]),flush=True)
    if not pairs:
        print("RAL_PAIR_NONE: no committed POSITIVE -> HARD_BOUNDED random-reset pair yet",flush=True)
        return 0 if a.list else 2
    if a.list:return 0
    if not 0<=a.pair_index<len(pairs):raise ValueError("Invalid pair index")
    pair=pairs[a.pair_index]
    group_cfg=read(root/pair["group"]/"collection_config.json")
    out=(a.out or root.parent/f"M4_pair_preview_{pair['parent']['object_id']}_{time.time_ns()}").resolve()
    if out.exists() and any(out.iterdir()):raise RuntimeError("Choose a fresh preview output directory")
    out.mkdir(parents=True,exist_ok=True)
    spec=dict(protocol="ral_collection_pair_v1",manifest_sha256=cfg["manifest_sha256"],contract_sha256=cfg["contract_sha256"],
              seed=group_cfg["seed"]+1000*pair["round"],**pair)
    sf=out/"pair_spec.json";write(sf,spec)
    script=Path(__file__).with_name("ral_isaac_state_collect.py").resolve()
    cmd=[sys.executable,str(script),"--robot-urdf",cfg["robot_urdf"],"--manifest",cfg["manifest"],"--contract",cfg["contract"],
         "--graspnet-python",cfg["graspnet_python"],"--graspnet-root",cfg["graspnet_root"],"--graspnet-checkpoint",cfg["graspnet_checkpoint"],
         "--objects",pair["parent"]["object_id"],"--num-envs","1","--headless","--enable_cameras","--device",a.device,
         "--width","640","--height","480","--case-envs","1","--case-fps",str(a.fps),"--archive-mode","key",
         "--visual-archive","none","--replay-spec",str(sf),"--out",str(out),"--exit-on-complete"]
    for key in ("top_k","grasp_budget","min_hard_attempts","min_down","jaw_effort","candidate_policy","settle_window_s",
                "settle_timeout_s","settle_linear_mps","settle_angular_radps","settle_position_m","settle_angle_deg"):
        cmd.extend(["--"+key.replace("_","-"),str(group_cfg[key])])
    write(out/"launch.json",dict(command=cmd))
    print("RAL_PAIR_PREVIEW_START",str(out),flush=True)
    return subprocess.run(cmd).returncode
if __name__=="__main__":raise SystemExit(main())
