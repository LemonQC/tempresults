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
    root=a.campaign.resolve()
    if not root.is_dir():
        print("RAL_PAIR_PATH_MISSING",str(root),flush=True)
        return 2
    groups=sorted(p for p in root.glob("group_*") if p.is_dir())
    if (root/"rounds").is_dir() or (root/"collection_rounds").is_dir():groups.insert(0,root)
    pairs=[];round_count=0;collection_only_count=0;states_count={};warnings=[]
    for group in groups:
        completed={f.name:f for f in (group/"rounds").glob("round_*.json")}
        early={f.name:f for f in (group/"collection_rounds").glob("round_*.json")}
        by={}
        for name,f in sorted({**early,**completed}.items()):
            rr=read(f);round_count+=int(name in completed);collection_only_count+=int(name not in completed)
            by.update({s["state_id"]:s for s in rr["states"]})
            for b in rr["states"]:states_count[b["label"]]=states_count.get(b["label"],0)+1
            for tr in rr["transitions"]:
                if not tr.get("accepted") or tr.get("kind")!="random_pose_reset":continue
                parent=by.get(tr["parent_state_id"]);child=by.get(tr.get("child_state_id"))
                if not parent or not child or parent["label"]!="POSITIVE" or child["label"]!="HARD_BOUNDED":continue
                if a.object and parent["object_id"]!=a.object:continue
                release=tr.get("release_pose_local")
                if release is None:
                    try:
                        trace=read(group/tr["trace"]);i=tr["trace_env_index"]
                        origin=[trace["parent_pose"][i][j]-parent["pose_local"][j] for j in range(3)]
                        release=list(trace["reset_pose"][i])
                        release[:3]=[release[j]-origin[j] for j in range(3)]
                    except (OSError,KeyError,ValueError,IndexError) as exc:
                        warnings.append(f"{f}: missing or invalid release trace: {exc}");continue
                pairs.append(dict(group=str(group.relative_to(root)),round=rr["round"],parent=parent,child=child,release_pose_local=release))
    print("RAL_PAIR_SCAN",json.dumps(dict(root=str(root),groups=len(groups),committed_rounds=round_count,collection_only_rounds=collection_only_count,states=states_count,pairs=len(pairs),campaign_config_present=(root/"campaign_config.json").is_file(),warnings=warnings)),flush=True)
    # Prefer short demonstrations, without changing labels or candidate budget.
    pairs.sort(key=lambda b:(len(b["parent"]["trials"])+len(b["child"]["trials"]),b["round"],b["group"]))
    for i,b in enumerate(pairs):
        print("RAL_PAIR_AVAILABLE",i,b["parent"]["object_id"],b["group"],"round",b["round"],
            "positive_trials",len(b["parent"]["trials"]),"hard_trials",len(b["child"]["trials"]),flush=True)
    if not pairs:
        print("RAL_PAIR_NONE: "+("no committed round records found" if not (round_count or collection_only_count) else "no committed POSITIVE -> HARD_BOUNDED random-reset pair yet"),flush=True)
        return 0 if a.list else 2
    if a.list:return 0
    if not 0<=a.pair_index<len(pairs):raise ValueError("Invalid pair index")
    pair=pairs[a.pair_index]
    group=root/pair["group"]
    gc=group/"collection_config.json"
    if not gc.is_file():
        print("RAL_PAIR_REPLAY_BLOCKED: missing "+str(gc),flush=True);return 2
    group_cfg=read(gc)
    cp=root/"campaign_config.json"
    if cp.is_file():cfg=read(cp)
    else:
        # The original launcher, if present, provides the exact source paths.
        # Never invent a robot source or override the frozen manifest hashes.
        cfg=dict(group_cfg)
        launch_files=sorted(group.glob("visit_*_launch.json"))+([group/"launch.json"] if (group/"launch.json").is_file() else [])
        for lf in launch_files:
            launch=read(lf);command=launch.get("command",[])
            for name in ("robot_urdf","manifest","contract","graspnet_python","graspnet_root","graspnet_checkpoint"):
                flag="--"+name.replace("_","-")
                if flag in command and command.index(flag)+1<len(command):cfg[name]=command[command.index(flag)+1]
            cfg.update(launch.get("resolved",{}))
        required=("robot_urdf","manifest","contract","graspnet_python","graspnet_root","graspnet_checkpoint","manifest_sha256","contract_sha256")
        missing=[k for k in required if not cfg.get(k)]
        if missing:
            print("RAL_PAIR_REPLAY_BLOCKED: missing campaign config and original launch settings: "+", ".join(missing),flush=True);return 2
        if sha(Path(cfg["manifest"]))!=cfg["manifest_sha256"] or sha(Path(cfg["contract"]))!=cfg["contract_sha256"]:
            print("RAL_PAIR_REPLAY_BLOCKED: manifest or contract hash mismatch",flush=True);return 2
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
    cmd.extend(["--grasp-controller",group_cfg.get("grasp_controller","legacy"),"--grasp-control-stride",str(group_cfg.get("grasp_control_stride",2))])
    write(out/"launch.json",dict(command=cmd))
    print("RAL_PAIR_PREVIEW_START",str(out),flush=True)
    return subprocess.run(cmd).returncode
if __name__=="__main__":raise SystemExit(main())
