#!/usr/bin/env python3
"""Bounded positive-first collection and same-object physical reverse pilot."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

OBJECTS = ["gomp_seen_000","gomp_seen_002","gomp_seen_004","gomp_seen_005","gomp_seen_011","gomp_seen_012"]
KEYS = ("grasp_controller","grasp_controller_revision","grasp_control_stride","width","height","top_k","grasp_budget","min_hard_attempts","jaw_effort","min_down","candidate_policy","checkpoint","settle_window_s","settle_timeout_s","settle_linear_mps","settle_angular_radps","settle_position_m","settle_angle_deg","robot_dynamics","cartesian_plan","cartesian_speed_scale","graspnet_collision_thresh")

def read(p):
    return json.loads(p.read_text())
def write(p, x):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(x,indent=2,allow_nan=False)+"\n")
    tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

def distinct(a,b):
    p,q=a["pose_local"],b["pose_local"]
    dx=math.dist(p[:3],q[:3])
    dot=abs(sum(x*y for x,y in zip(p[3:],q[3:])))
    angle=2*math.acos(min(1.,dot))
    return dx>=.02 or angle>=math.radians(15)

def positives(root):
    c=read(root/"collection_config.json")
    for f in sorted((root/"rounds").glob("round_*.json")):
        for s in read(f)["states"]:
            if s.get("label")=="POSITIVE" and s.get("physical_success") is True and s.get("successful_grasp") and s.get("source")!="verified_reference":
                yield s,c

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--v7",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--search-rounds",type=int,default=8)
    p.add_argument("--target",type=int,default=5)
    p.add_argument("--reverse-rounds",type=int,default=2)
    p.add_argument("--reverse-parents-per-object",type=int,default=1)
    a=p.parse_args()
    if not 1<=a.search_rounds<=24 or not 1<=a.target<=5 or not 1<=a.reverse_rounds<=4 or not 1<=a.reverse_parents_per_object<=5:
        p.error("Invalid bounded pilot budget")
    os.chdir(Path(__file__).resolve().parent.parent)
    v7=a.v7.resolve(); out=a.out.resolve()
    cfg=read(v7/"collection_config.json")
    assert read(v7/"fexec_pilot_summary.json")["protocol"]=="ral_fexec_multiobject_pilot_v7"
    assert cfg["grasp_controller_revision"]=="joint_cartesian_path_v4_runtime_audit" and cfg["cartesian_speed_scale"]==.5
    root=Path(os.environ.get("RAL_MUJOCO_ROOT",str(Path.home()/"cipan/lemon/RAL_MuJoCo")))
    urdf=Path(os.environ.get("ROBOT_URDF",str(root/"RobotSR5/source/assembled_portable.urdf")))
    assets=Path(os.environ.get("GOMP_ASSET_ROOT",str(root/"data/GOMP_USD")))
    gpy=Path(os.environ.get("GRASPNET_PYTHON",str(Path.home()/"miniconda3/envs/ral/bin/python")))
    groot=Path(os.environ.get("GRASPNET_ROOT",str(root/"third_party/graspnet-baseline")))
    ckpt=Path(cfg["checkpoint"])
    manifest=Path("assets/gomp_manifest.json"); contract=Path("assets/sr5_contract.json")
    assert sha(manifest)==cfg["manifest_sha256"] and sha(contract)==cfg["contract_sha256"]
    objects={x["object_id"]:x for x in read(manifest)["objects"]}
    assert urdf.is_file() and gpy.is_file() and groot.is_dir() and ckpt.is_file()
    for oid in OBJECTS:
        row=objects[oid]
        assert row["official_split"]=="seen" and sha(assets/row["usd_relpath"])==row["source_sha256"]
    out.mkdir(parents=True,exist_ok=False)
    bank={oid:[] for oid in OBJECTS}
    report=dict(protocol="ral_positive_reverse_pilot_v8",formal_ready=False,training=False,source_v7=str(v7),
                objects={},search_budget_rounds=a.search_rounds,target_distinct_positive=a.target,
                reverse_rounds=a.reverse_rounds,reverse_parents_per_object=a.reverse_parents_per_object,
                note="Pose diversity is approximate, not symmetry-aware. Search is bounded. Physical reverse children are evaluated independently; no action inversion or state-level impossibility is inferred.")
    for oid in OBJECTS:report["objects"][oid]=dict(imported=0,search_status="NOT_RUN",positive_count=0,replay=[],reverse=[])
    def save():
        write(out/"v8_summary.json",report)
        write(out/"positive_bank.json",dict(formal_ready=False,records=[r for oid in OBJECTS for r in bank[oid]]))
    def add(s,c,source):
        oid=s["object_id"]
        if oid not in bank or any(c.get(k)!=cfg.get(k) for k in KEYS):return False
        if s["asset_sha256"]!=objects[oid]["source_sha256"]:return False
        if not all(distinct(s,r["state"]) for r in bank[oid]):return False
        if len(bank[oid])>=a.target:return False
        # The point archive remains in its original run directory.
        bank[oid].append(dict(state=s,config=c,source_run=str(source)))
        return True
    for s,c in positives(v7):
        if add(s,c,v7):report["objects"][s["object_id"]]["imported"]+=1
    common=[sys.executable,"-u","scripts/ral_isaac_state_collect.py",
        "--robot-urdf",str(urdf),"--manifest",str(manifest),"--contract",str(contract),"--asset-root",str(assets),
        "--graspnet-python",str(gpy),"--graspnet-root",str(groot),"--graspnet-checkpoint",str(ckpt),
        "--grasp-controller","joint","--robot-dynamics","gomp","--cartesian-plan","--cartesian-speed-scale",str(cfg["cartesian_speed_scale"]),
        "--grasp-control-stride",str(cfg["grasp_control_stride"]),"--jaw-effort",str(cfg["jaw_effort"]),"--min-down",str(cfg["min_down"]),
        "--width",str(cfg["width"]),"--height",str(cfg["height"]),"--top-k",str(cfg["top_k"]),"--grasp-budget",str(cfg["grasp_budget"]),
        "--min-hard-attempts",str(cfg["min_hard_attempts"]),"--infer-batch-size",str(cfg["infer_batch_size"]),
        "--candidate-policy",cfg["candidate_policy"],"--graspnet-collision-thresh",str(cfg["graspnet_collision_thresh"]),
        "--settle-window-s",str(cfg["settle_window_s"]),"--settle-timeout-s",str(cfg["settle_timeout_s"]),
        "--settle-linear-mps",str(cfg["settle_linear_mps"]),"--settle-angular-radps",str(cfg["settle_angular_radps"]),
        "--settle-position-m",str(cfg["settle_position_m"]),"--settle-angle-deg",str(cfg["settle_angle_deg"]),
        "--drop-mode","support","--reverse-per-positive","0","--archive-mode","labeled","--points-only",
        "--headless","--enable_cameras","--device","cuda:0","--exit-on-complete"]
    def run(folder,oid,n,rounds,seed,extra):
        folder.mkdir(parents=True,exist_ok=False)
        cmd=common+["--objects",oid,"--num-envs",str(n),"--rounds",str(rounds),"--seed",str(seed),"--out",str(folder)]+extra
        print("RAL_V8_START",oid,folder,flush=True)
        with (folder/"run.log").open("w") as log:
            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in proc.stdout:
                print(line,end="",flush=True);log.write(line);log.flush()
            return proc.wait()
    save()
    # Separate homogeneous worlds avoid synchronizing six unrelated objects.
    for j,oid in enumerate(OBJECTS):
        entry=report["objects"][oid]
        if len(bank[oid])<a.target:
            folder=out/"search"/oid
            rc=run(folder,oid,4,a.search_rounds,84101+1009*j,["--retain-audit-observations"])
            entry["search_status"]="COMPLETE" if rc==0 and (folder/"summary.json").is_file() and read(folder/"summary.json").get("status")=="COLLECTION_COMPLETE" else "FAILED"
            if entry["search_status"]=="COMPLETE":
                for s,c in positives(folder):add(s,c,folder)
            else:
                entry["search_returncode"]=rc
        else:entry["search_status"]="TARGET_ALREADY_MET"
        entry["positive_count"]=len(bank[oid])
        save()
        # Use the original successful candidate to check the parent in a fresh process.
        # Candidate replay mode is supported by the original CLI, unlike positive-replay
        # under its GOMP collection guard.
        accepted=0
        for k,r in enumerate(bank[oid]):
            if accepted>=a.reverse_parents_per_object:break
            s=r["state"]; c=r["config"]
            ref=out/f"{oid}_parent_{k:02d}.json"
            write(ref,dict(protocol="ral_first_positive_v1",manifest_sha256=cfg["manifest_sha256"],
                contract_sha256=cfg["contract_sha256"],controller_revision=c["grasp_controller_revision"],
                grasp_control_stride=c["grasp_control_stride"],state=s,config=c))
            # Verify parent via the same replay protocol used in v5/v6.
            template=read(Path("reports/fexec_candidate_replay_audit_seen002_v1_20261217_1517/candidate_replay_input.json"))
            case=template["cases"][0]
            # The original input schema is retained; replace its actual source/state/candidate.
            case=dict(case)
            case["source"]=dict(case["source"],state_id=s["state_id"],archive=str(ref),env=s["env"])
            case["candidate"]=s["successful_grasp"]
            case["pose_local"]=s["pose_local"];case["joint_pos"]=s["joint_pos"]
            # Exact replay input is assembled by the helper below after schema validation.
            replay_input=out/f"{oid}_replay_{k:02d}.json"
            from ral_v8_replay_input import build_replay
            write(replay_input,build_replay(template,s,ref,objects[oid],cfg))
            folder=out/"replay"/oid/f"parent_{k:02d}"
            rc=run(folder,oid,1,1,85101+1009*j+k,["--candidate-replay",str(replay_input)])
            result=read(folder/"candidate_replay_result.json") if (folder/"candidate_replay_result.json").is_file() else {}
            ok=rc==0 and result.get("status")=="COMPLETE" and result.get("control_gate_passed") is True and result.get("matched_pose_count")==1
            entry["replay"].append(dict(state_id=s["state_id"],returncode=rc,verified=ok,status=result.get("status")))
            save()
            if not ok:continue
            accepted+=1
            folder=out/"reverse"/oid/f"parent_{k:02d}"
            rc=run(folder,oid,4,a.reverse_rounds,86101+1009*j+k,["--from-positive",str(ref)])
            result=read(folder/"summary.json") if (folder/"summary.json").is_file() else {}
            transitions=read(folder/"transition_bank.json").get("records",[]) if (folder/"transition_bank.json").is_file() else []
            entry["reverse"].append(dict(state_id=s["state_id"],returncode=rc,status=result.get("status"),
                attempts=len(transitions),accepted=sum(t.get("accepted") is True for t in transitions),
                child_labels={label:sum(t.get("accepted") is True and t.get("child_label")==label for t in transitions) for label in sorted({t["child_label"] for t in transitions if t.get("child_label")})},
                transitions=[{key:t.get(key) for key in ("parent_state_id","child_state_id","accepted","child_label","shift_m","rotation_rad","support_change_deg","sampled_target_contact_peak_n","start_tcp_local","end_tcp_local","direction")} for t in transitions]))
            save()
    report["status"]="PILOT_COMPLETE"
    save()
    print("RAL_FEXEC_POSITIVE_REVERSE_V8_COMPLETE",out,flush=True)

if __name__=="__main__":main()
