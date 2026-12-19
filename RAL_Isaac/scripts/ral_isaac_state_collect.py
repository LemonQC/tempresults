#!/usr/bin/env python3
"""Persistent heterogeneous GPU state-bank collector; independent of PPO."""
import argparse, json, math, os, sys
from pathlib import Path
from ral_isaac_manifest import read, write, sha
from isaaclab.app import AppLauncher
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--contract",type=Path,default=Path("assets/sr5_contract.json"))
p.add_argument("--manifest",type=Path,default=(Path(__file__).resolve().parent.parent/"assets"/"gomp_manifest.json"))
p.add_argument("--object-id",default="gomp_seen_000")
p.add_argument("--robot-urdf",type=Path)
p.add_argument("--asset-root",type=Path,help="Local GOMP_USD directory; retain canonical manifest identity and verify asset SHA256")
p.add_argument("--experience-bank",type=Path,help="Verified campaign root for mixed positive reset and difficult-state physical interaction collection")
p.add_argument("--experience-audit",type=Path,help="Prior transition bank JSON: compare direct regrasp and recorded successful physical sweeps from matched starts")
p.add_argument("--hard-audit-repeats",type=int,default=0,help="Revalidate every original bounded-hard state using this many independent inference seeds")
p.add_argument("--foundation-test",action="store_true",help="Physical motion and grasp tests with a simple dimensioned cuboid instead of YCB asset")
p.add_argument("--cartesian-plan",action="store_true",help="Preplan Cartesian waypoints and joint continuity before physical execution")
p.add_argument("--cartesian-speed-scale",type=float,default=1.0,help="Scale joint interpolation speed for the custom Cartesian controller (0.1..1.0)")
p.add_argument("--tensor-executor",action="store_true",help="Shared batched executor with free-space transit and linear approach/lift")
p.add_argument("--tensor-ycb-test",action="store_true",help="Matched recorded positive-state grasp replay and fresh vision grasp on actual YCB assets")
p.add_argument("--proposal-repeats",type=int,default=1,help="Independent GraspNet sampling passes over the same observation, merge before top-k")
p.add_argument("--batch-foundation",action="store_true",help="Camera-free physical grasp stress test, up to 512 simultaneous worlds")
p.add_argument("--robot-usd",type=Path)
p.add_argument("--num-envs",type=int,default=16)
p.add_argument("--out",type=Path,required=True)
p.add_argument("--exit-on-complete",action="store_true")
p.add_argument("--graspnet-python",type=Path,default=Path.home()/"miniconda3/envs/ral/bin/python")
p.add_argument("--graspnet-root",type=Path,default=Path("../RAL_MuJoCo/third_party/graspnet-baseline"))
p.add_argument("--graspnet-checkpoint",type=Path,default=Path("../RAL_MuJoCo/third_party/graspnet-baseline/checkpoint-rs.tar"))
p.add_argument("--observe-only",action="store_true")
p.add_argument("--rank-offset",type=int,default=0)
p.add_argument("--width",type=int,default=640)
p.add_argument("--height",type=int,default=480)
p.add_argument("--seed",type=int,default=73)
p.add_argument("--drop-mode",choices=["identity","yaw","so3","support"],default="identity")
p.add_argument("--jaw-effort",type=float,default=35.)
p.add_argument("--min-down",type=float,default=.25)
p.add_argument("--grasp-budget",type=int,default=30)
p.add_argument("--graspnet-collision-thresh",type=float,default=.01,help="GraspNet point-cloud collision filter threshold; default is original 0.01")
p.add_argument("--candidate-policy",choices=["vertical","score"],default="score")
p.add_argument("--reference-camera",choices=["wrist","external"],default="wrist")
p.add_argument("--keep-rgbd",action="store_true",default=True)
p.add_argument("--points-only",dest="keep_rgbd",action="store_false")
p.add_argument("--objects",nargs="+")
p.add_argument("--rounds",type=int,default=20)
p.add_argument("--reverse-per-positive",type=int,default=2)
p.add_argument("--top-k",type=int,default=10)
p.add_argument("--settle-window-s",type=float,default=2.0)
p.add_argument("--settle-timeout-s",type=float,default=12.0)
p.add_argument("--settle-linear-mps",type=float,default=.01)
p.add_argument("--settle-angular-radps",type=float,default=.08)
p.add_argument("--settle-position-m",type=float,default=.002)
p.add_argument("--settle-angle-deg",type=float,default=2.)
p.add_argument("--index-every",type=int,default=5)
p.add_argument("--infer-batch-size",type=int,default=2)
p.add_argument("--min-hard-attempts",type=int,default=2)
p.add_argument("--resume",action="store_true")
p.add_argument("--online",action="store_true",help="Interleave discovery and PPO in this persistent simulation")
p.add_argument("--online-perturb",choices=["reset","physical"],default="reset")
p.add_argument("--collection-reset",action="store_true",help="Generate random pose reset children without starting PPO")
p.add_argument("--seed-first",action="store_true",help="Offline: find a physically verified graspable seed per object before random pose sampling")
p.add_argument("--first-positive",action="store_true",help="Random stable pose pilot; stop after the first successful candidate batch, no PPO or reverse children")
p.add_argument("--positive-replay",type=Path,help="Replay one saved first_positive.json with its exact candidate and stable pose")
p.add_argument("--from-positive",type=Path,help="Start from a verified positive and collect bounded physical contact-sweep transitions for the same object")
p.add_argument("--action-spec",type=Path,help="Use a recorded physical action as an amplitude-sweep template; combine with --from-positive to transfer it into a distinct positive object's local frame")
p.add_argument("--amplitude-scales",type=float,nargs="+",default=[.5,.6,.7,.8,.9,1.0],help="Strictly increasing fractions of the recorded TCP sweep displacement; action-spec mode only")
p.add_argument("--seed-search-rounds",type=int,default=3,help="Maximum batches of geometry-prior seed placements")
p.add_argument("--horizon",type=int,default=24)
p.add_argument("--substeps",type=int,default=32)
p.add_argument("--min-positive",type=int,default=2)
p.add_argument("--hard-separation-deg",type=float,default=15.)
p.add_argument("--easy-screen-count",type=int,default=24)
p.add_argument("--visual-points",type=int,default=512)
p.add_argument("--visual-archive",choices=["all","none"],default="none")
p.add_argument("--archive-mode",choices=["key","full","labeled"],default="key",help="Key: evidence only; full: all RGB-D/clouds; labeled: retain RGB-D/clouds for states with at least one physically labeled candidate")
p.add_argument("--retain-audit-observations",action="store_true",help="In bounded offline collection, retain eligible wrist observations even for unresolved execution failures")
p.add_argument("--replay-spec",type=Path,help="Replay one recorded state or action trace without learning")
p.add_argument("--candidate-replay",type=Path,help="Replay audited failure candidates for one object without new inference")
p.add_argument("--contact-counterfactual",action="store_true",help="Diagnostic only: paired recorded motion with target parked outside grasp corridor; no dry-run labels")
p.add_argument("--fexec-policy-spec",type=Path,help="Bounded matched push/grasp branch experiment with a frozen learned ranker")
p.add_argument("--regression-file",type=Path,help="Prior M3 successful summary; replay its env-0 pose and candidate without inference or learning")
p.add_argument("--policy-lr",type=float,default=3e-4)
p.add_argument("--online-init",type=Path,help="Shared incoming checkpoint from previous group")
p.add_argument("--online-init-round",type=int,default=0,help="First local round of current scheduled visit")
p.add_argument("--easy-recheck-every",type=int,default=10)
p.add_argument("--case-envs",type=int,default=0,help="Number of audit-video worlds per selected batch")
p.add_argument("--case-rounds",type=int,default=2,help="Record early discovery/perturbation rounds per group")
p.add_argument("--case-ppo-rounds",type=int,default=2,help="Record first admitted PPO attempts per group")
p.add_argument("--case-fps",type=int,default=15)
p.add_argument("--video-style",choices=["original","blue","gray","white","gomp"],default="original",help="Optional presentation palette for recorded-state replays only")
p.add_argument("--grasp-controller",choices=["legacy","fast","direct","joint"],default="legacy",help="Legacy, sparse fast, or experimental direct endpoint IK (simulation only)")
p.add_argument("--grasp-control-stride",type=int,default=2,help="Physics ticks per IK update in fast grasp controller")
p.add_argument("--joint-gravity-comp",action="store_true",help="Joint replay pilot: bounded gravity feedforward with unchanged actuator limits")
p.add_argument("--robot-dynamics",choices=["original","gomp"],default="original",help="GOMP-inspired simulation-only arm dynamics: gravity off, zero imported passive arm joint damping/friction")
AppLauncher.add_app_launcher_args(p)
a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=True)
def emit(k,**v):
    print(k,json.dumps(v,allow_nan=False),flush=True)
def source_robot():
    if a.robot_urdf and a.robot_usd:
        raise ValueError("Choose one robot source")
    if a.robot_urdf or a.robot_usd:
        return (a.robot_urdf or a.robot_usd).resolve()
    roots=[Path("assets"),Path("../RAL_MuJoCo/assets")]
    candidates=[]
    for root in roots:
        if root.exists():
            for f in root.rglob("*.urdf"):
                if "assembled" in f.name.lower() or "sr5" in f.name.lower():
                    s=f.read_text(errors="replace")
                    if all(n in s for n in ("ral_left_jaw","ral_right_jaw","ral_tcp")):
                        candidates.append(f.resolve())
    candidates=sorted(set(candidates))
    if len(candidates)!=1:
        raise RuntimeError("Specify --robot-urdf or --robot-usd; assembled candidates: "+str(candidates))
    return candidates[0]
try:
    source=source_robot()
    c=read(a.contract)
    if not source.is_file(): raise FileNotFoundError(source)
    if not 1<=a.num_envs<=(512 if a.batch_foundation else 32): raise ValueError("Use 1..32 camera worlds or 1..512 physics-only batch worlds")
    if a.batch_foundation:
        if not a.foundation_test or not a.tensor_executor or not a.headless or a.enable_cameras or a.case_envs or a.resume:
            raise ValueError("Batch foundation requires --foundation-test --tensor-executor --headless, no cameras/video/resume")
    if min(a.rounds,a.top_k,a.min_hard_attempts,a.index_every,a.infer_batch_size)<1 or a.reverse_per_positive<0 or a.min_hard_attempts>a.top_k: raise ValueError("Invalid collection budget")
    if min(a.case_envs,a.case_rounds,a.case_ppo_rounds)<0 or not 1<=a.case_fps<=80:raise ValueError("Invalid case recording budget")
    if not a.enable_cameras and not a.batch_foundation: raise ValueError("Supply --enable_cameras")
    if a.video_style!="original" and (a.case_envs<1 or not (a.replay_spec or a.positive_replay or a.regression_file or a.candidate_replay)):
        raise ValueError("Presentation styles are restricted to recorded-state video replays")
    if a.online and (min(a.horizon,a.substeps,a.min_positive,a.visual_points,a.easy_screen_count,a.easy_recheck_every)<1 or not 0<a.hard_separation_deg<=90 or a.policy_lr<=0):raise ValueError("Invalid online settings")
    if not 1<=a.grasp_control_stride<=4:raise ValueError("Invalid grasp control stride")
    if not .1<=a.cartesian_speed_scale<=1.0:raise ValueError("Cartesian speed scale must be within [0.1, 1.0]")
    if a.cartesian_speed_scale!=1.0 and (not a.cartesian_plan or a.tensor_executor):raise ValueError("Cartesian speed scale currently applies only to the custom joint Cartesian planner")
    if a.contact_counterfactual and (not a.candidate_replay or a.num_envs!=1 or a.grasp_controller!="joint" or not a.cartesian_plan or a.tensor_executor or a.case_envs or (a.objects or [a.object_id])!=["gomp_seen_002"]):
        raise ValueError("Contact counterfactual is restricted to seen002 single-world custom Cartesian candidate replay without video")
    if a.candidate_replay and (a.num_envs!=1 or not a.candidate_replay.is_file() or a.online or a.resume or a.replay_spec or a.regression_file or a.positive_replay or a.from_positive or a.first_positive or a.seed_first):
        raise ValueError("Candidate replay requires one world and an independent recorded reference")
    joint_collection_pilot=(a.grasp_controller=="joint" and a.robot_dynamics=="gomp" and not any((a.replay_spec,a.candidate_replay,a.regression_file,a.positive_replay,a.from_positive,a.action_spec,a.first_positive,a.seed_first,a.online,a.collection_reset)) and a.num_envs<=(512 if a.batch_foundation else 8) and a.rounds<=240 and a.reverse_per_positive==0 and a.drop_mode in ("so3","support") and a.archive_mode=="labeled")
    if a.retain_audit_observations and (not joint_collection_pilot or not a.cartesian_plan or a.tensor_executor or a.resume or a.experience_bank is not None or a.observe_only or a.foundation_test or a.keep_rgbd):
        raise ValueError("Audit retention requires a fresh bounded joint Cartesian collection with --archive-mode labeled --points-only")
    if a.fexec_policy_spec is not None and (not joint_collection_pilot or not a.cartesian_plan or a.cartesian_speed_scale!=.5 or not a.retain_audit_observations or a.num_envs!=6 or not 1<=a.rounds<=4 or len(a.objects or [a.object_id])!=1 or not a.fexec_policy_spec.is_file() or any((a.tensor_executor,a.foundation_test,a.experience_bank,a.experience_audit,a.observe_only,a.resume,a.case_envs,a.contact_counterfactual))):
        raise ValueError("Policy spec requires fresh six-world same-object v7-style Cartesian collection, 1..4 matched starts")
    joint_first_positive_pilot=(a.grasp_controller=="joint" and a.robot_dynamics=="gomp" and a.cartesian_plan and a.first_positive and not any((a.replay_spec,a.candidate_replay,a.regression_file,a.positive_replay,a.from_positive,a.action_spec,a.seed_first,a.online,a.collection_reset)) and a.num_envs<=8 and a.rounds<=240 and a.reverse_per_positive==0 and a.drop_mode in ("so3","support") and a.archive_mode=="labeled")
    joint_from_positive_pilot=(a.grasp_controller=="joint" and a.robot_dynamics=="gomp" and a.cartesian_plan and a.from_positive is not None and not any((a.replay_spec,a.candidate_replay,a.regression_file,a.positive_replay,a.action_spec,a.first_positive,a.seed_first,a.online,a.collection_reset)) and a.num_envs<=6 and a.rounds<=4 and a.reverse_per_positive==0 and a.archive_mode=="labeled")
    joint_action_sweep_pilot=(a.grasp_controller=="joint" and a.robot_dynamics=="gomp" and a.cartesian_plan and a.action_spec is not None and not any((a.replay_spec,a.candidate_replay,a.regression_file,a.positive_replay,a.first_positive,a.seed_first,a.online,a.collection_reset,a.resume,a.experience_bank,a.experience_audit,a.tensor_ycb_test,a.foundation_test,a.batch_foundation)) and a.num_envs==len(a.amplitude_scales) and a.num_envs<=6 and a.rounds==1 and a.reverse_per_positive==0 and a.archive_mode in ("labeled","full") and len(a.objects or [a.object_id])==1)
    if a.robot_dynamics=="gomp" and (a.grasp_controller!="joint" or not (a.replay_spec or a.candidate_replay or joint_collection_pilot or joint_first_positive_pilot or joint_from_positive_pilot or joint_action_sweep_pilot) or a.joint_gravity_comp or source.suffix.lower()!=".urdf"):
        raise ValueError("GOMP dynamics requires URDF and a validated joint replay, bounded collection, verified-positive reverse, or fixed-action amplitude-sweep profile; gravity feedforward is disabled")
    if a.joint_gravity_comp and a.grasp_controller!="joint":raise ValueError("Gravity compensation pilot requires joint controller")
    if a.hard_audit_repeats and (a.experience_bank is None or a.experience_audit is not None or not 2<=a.hard_audit_repeats<=8):
        raise ValueError("Hard audit requires experience bank and 2..8 repeats, without paired audit")
    if a.experience_audit is not None and (a.experience_bank is None or not a.experience_audit.is_file() or a.rounds>8):
        raise ValueError("Paired recovery audit requires an experience source and at most eight rounds")
    if a.foundation_test and (not joint_collection_pilot or not a.cartesian_plan or len(a.objects or [a.object_id])!=1 or a.experience_bank is not None):
        raise ValueError("Foundation test requires joint GOMP labeled profile, Cartesian plan, and a single placeholder object")
    if (a.cartesian_plan or a.tensor_executor) and a.grasp_controller!="joint":raise ValueError("Cartesian plan requires joint controller")
    if a.tensor_executor and not a.cartesian_plan:raise ValueError("Tensor executor requires --cartesian-plan")
    if a.tensor_ycb_test and (not a.tensor_executor or not a.experience_bank or a.foundation_test or a.batch_foundation or a.resume or a.experience_audit or a.hard_audit_repeats):
        raise ValueError("YCB tensor test requires a fresh vision run, tensor executor and the original positive bank")
    if a.tensor_executor and not (a.foundation_test or a.tensor_ycb_test):raise ValueError("Tensor executor enabled for fixture and YCB validation only")
    if not 1<=a.proposal_repeats<=4 or (a.proposal_repeats>1 and (not a.tensor_executor or a.batch_foundation)):raise ValueError("Proposal ensemble only for camera-based tensor fixture tests; 1..4 passes")
    if a.experience_bank is not None and (not joint_collection_pilot or not (a.experience_bank/"campaign_config.json").is_file() or a.observe_only):
        raise ValueError("Experience collection requires the GOMP joint labeled offline profile and an existing campaign")
    if a.grasp_controller=="joint" and not (a.replay_spec or a.candidate_replay or joint_collection_pilot or joint_first_positive_pilot or joint_from_positive_pilot or joint_action_sweep_pilot):
        raise ValueError("Joint IK requires recorded replay, bounded GOMP collection, or bounded verified-positive physical-reverse pilot")
    if a.grasp_controller=="direct" and not a.replay_spec:
        raise ValueError("Experimental direct controller is currently limited to recorded pair replay validation")
    if a.from_positive and (a.online or a.seed_first or a.first_positive or a.regression_file or a.replay_spec or a.positive_replay or a.resume or not a.from_positive.is_file()):raise ValueError("From-positive requires a fresh offline run and verified reference")
    if a.action_spec:
        if not a.action_spec.is_file() or not joint_action_sweep_pilot or (a.from_positive is not None and not a.from_positive.is_file()):
            raise ValueError("Action-spec mode requires a fresh six-or-fewer-world joint GOMP Cartesian sweep, one round, labeled/full archive, one object, and no competing collection mode; optionally pair it with a distinct --from-positive reference")
        if any((not math.isfinite(x)) or x<.5 or x>1.0 for x in a.amplitude_scales) or any(b<=x for x,b in zip(a.amplitude_scales,a.amplitude_scales[1:])):
            raise ValueError("Amplitude scales must be finite, strictly increasing, and within [0.5, 1.0]")
    if a.first_positive and (a.online or a.seed_first or a.regression_file or a.replay_spec or a.positive_replay or a.resume):raise ValueError("First-positive is a fresh independent offline search")
    if a.positive_replay and (a.online or a.seed_first or a.first_positive or a.regression_file or a.replay_spec or a.resume or a.num_envs!=1 or not a.positive_replay.is_file()):raise ValueError("Positive replay requires a fresh one-world run and first_positive.json")
    if a.seed_first and (a.online or a.regression_file or a.replay_spec or a.resume or a.seed_search_rounds<1):raise ValueError("Seed-first is a fresh offline pilot; use a new output directory")
    if a.regression_file and (a.online or a.replay_spec or a.num_envs!=1 or not a.regression_file.is_file()):raise ValueError("Regression requires one world, prior M3 summary, no online or pair replay")
    if a.replay_spec and (a.online or a.num_envs!=1 or not a.replay_spec.is_file()):raise ValueError("Replay needs one world, a valid spec, and no --online")
    if a.online_init and (not a.online or not a.online_init.is_file() or a.online_init_round<0):raise ValueError("Invalid shared checkpoint handoff")
    if a.reference_camera!="wrist":raise ValueError("State-bank grasp proposals must use wrist camera only")
    if not 1<=a.top_k<=10 or a.grasp_budget<a.top_k:raise ValueError("Use at most ten executable candidates")
    if not (a.settle_timeout_s>=a.settle_window_s>=.5 and min(a.settle_linear_mps,a.settle_angular_radps,a.settle_position_m,a.settle_angle_deg)>0):raise ValueError("Invalid continuous settling settings")
    if not .005<=a.graspnet_collision_thresh<=.05:raise ValueError("Collision threshold pilot must be in [0.005,0.05]")
    if a.graspnet_collision_thresh!=.01 and (not joint_collection_pilot or a.robot_dynamics!="gomp"):
        raise ValueError("Changed collision threshold is restricted to the bounded offline joint collection pilot")
    if a.rank_offset<0: raise ValueError("Rank offset must be nonnegative")
    if not 0<a.jaw_effort<=140 or not 0<=a.min_down<=1: raise ValueError("Invalid grasp pilot settings")
    if c["protocol"]!="ral_sr5_calibrated_contract_v1": raise ValueError("Wrong contract")
    manifest=read(a.manifest)
    ids=a.objects or [a.object_id]
    rows=[next(x for x in manifest["objects"] if x["object_id"]==oid) for oid in ids]
    if len(set(ids))!=len(ids) or len(ids)>a.num_envs:raise ValueError("One or more worlds per distinct object required")
    for row in rows:
        if a.asset_root is not None and row.get("usd_relpath"):
            row["usd_path"]=str((a.asset_root/row["usd_relpath"]).resolve())
        if row["split"]!="train": raise ValueError("Use seen assets only")
        if sha(Path(row["usd_path"]))!=row["source_sha256"]: raise RuntimeError("Asset hash mismatch: "+row["object_id"])
    write(a.out/"startup.json",dict(status="LAUNCHING",source=str(source),objects=ids))
    if not a.resume:
        write(a.out/"launch.json",dict(command=[sys.executable,str(Path(__file__).resolve()),*sys.argv[1:]],resolved=dict(robot_urdf=str(source),manifest=str(a.manifest.resolve()),contract=str(a.contract.resolve()),graspnet_python=str(a.graspnet_python.absolute()),graspnet_root=str(a.graspnet_root.resolve()),graspnet_checkpoint=str(a.graspnet_checkpoint.resolve()))))
except Exception as e:
    write(a.out/"fatal.json",dict(error=repr(e)));raise
def prepare_urdf(src):
    """Copy local meshes under USD-safe names; preserve URDF geometry and transforms."""
    import re, shutil, hashlib
    import xml.etree.ElementTree as ET
    from urllib.parse import unquote, urlparse
    root=ET.parse(src)
    passive_changes=[]
    if a.robot_dynamics=="gomp":
        for joint in root.getroot().findall("joint"):
            if joint.get("name") not in {f"joint{i}" for i in range(1,7)}:continue
            dyn=joint.find("dynamics")
            if dyn is None:dyn=ET.SubElement(joint,"dynamics")
            old=dict(dyn.attrib)
            dyn.set("damping","0.0");dyn.set("friction","0.0")
            passive_changes.append(dict(joint=joint.get("name"),original=old,sim_only=dict(dyn.attrib)))
        if len(passive_changes)!=6:raise RuntimeError("Expected six revolute arm joints")
    folder=(a.out/"sanitized_robot").resolve()
    meshes=folder/"meshes"; meshes.mkdir(parents=True,exist_ok=True)
    records=[]
    for mesh in root.iter("mesh"):
        raw=mesh.get("filename")
        if not raw: raise RuntimeError("URDF mesh has no filename")
        if raw.startswith("package://"):
            package,_,rel=raw[len("package://"):].partition("/")
            candidates=[parent/package/rel for parent in src.parents]+[parent/rel for parent in src.parents if parent.name==package]
            existing=sorted(set(x.resolve() for x in candidates if x.is_file()))
            if len(existing)!=1: raise RuntimeError("Cannot uniquely resolve package mesh: "+raw)
            f=existing[0]
        else:
            f=Path(unquote(urlparse(raw).path) if raw.startswith("file://") else raw)
            if not f.is_absolute(): f=src.parent/f
            f=f.resolve()
        if not f.is_file(): raise FileNotFoundError(f)
        stem=re.sub(r"[^A-Za-z0-9_]","_",f.stem)
        token=hashlib.sha256(str(f).encode()).hexdigest()[:12]
        dest=meshes/("mesh_"+token+"_"+stem+f.suffix.lower())
        if f.suffix.lower()!=".stl":
            raise RuntimeError("Non-STL mesh requires dependency-aware staging: "+str(f))
        shutil.copy2(f,dest)
        mesh.set("filename",str(dest))
        records.append(dict(original=raw,resolved=str(f),staged=str(dest),sha256=sha(dest)))
    dest=folder/"sr5_sanitized.urdf"
    root.write(dest,encoding="utf-8",xml_declaration=True)
    write(a.out/"urdf_sanitization.json",dict(source=str(src),staged=str(dest),meshes=records,robot_dynamics=a.robot_dynamics,passive_joint_changes=passive_changes))
    return dest
try:
    if source.suffix.lower()==".urdf":
        source=prepare_urdf(source)
except Exception as e:
    import traceback
    write(a.out/"fatal.json",dict(error=repr(e),traceback=traceback.format_exc()));raise
launcher=AppLauncher(a); app=launcher.app
import torch
import numpy as np
from pxr import UsdGeom, Usd, UsdPhysics, PhysxSchema, UsdShade, Sdf, Gf
import isaacsim.core.utils.prims as prim_utils
import isaacsim.core.utils.stage as stage_utils
import isaaclab.sim as su
from isaaclab.assets import Articulation, ArticulationCfg, RigidObject, RigidObjectCfg
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils.math import quat_from_matrix, matrix_from_quat
from isaaclab.sensors import Camera, CameraCfg, ContactSensor, ContactSensorCfg
from ral_isaac_sr5_control import SR5BatchController, orientation_error, quat_apply, quat_inv
from ral_isaac_primitives import assemble
DT=1/80
def gomp_table_pattern(stage,path,center,half):
    """Render-only optical breadboard pattern, no holes in the collision body."""
    cx,cy,cz=center;hx,hy,hz=half
    pitch=.025;radius=.0018;z=cz+hz+.00025
    points=[];counts=[];indices=[]
    nx=max(1,int(2*hx/pitch));ny=max(1,int(2*hy/pitch))
    for i in range(nx):
        for j in range(ny):
            x=cx+(i-(nx-1)/2)*pitch;y=cy+(j-(ny-1)/2)*pitch
            k=len(points)
            points.extend(Gf.Vec3f(x+radius*math.cos(2*math.pi*m/8),y+radius*math.sin(2*math.pi*m/8),z) for m in range(8))
            counts.append(8);indices.extend(range(k,k+8))
    mesh=UsdGeom.Mesh.Define(stage,path)
    mesh.CreatePointsAttr(points);mesh.CreateFaceVertexCountsAttr(counts);mesh.CreateFaceVertexIndicesAttr(indices)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none);mesh.CreateDoubleSidedAttr(True)
    material=UsdShade.Material.Define(stage,path+"_Material")
    shader=UsdShade.Shader.Define(stage,path+"_Material/Shader");shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor",Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.055,.055,.055))
    shader.CreateInput("roughness",Sdf.ValueTypeNames.Float).Set(.8)
    shader.CreateOutput("surface",Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),"surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

def main():
    if not a.device.startswith("cuda") or not torch.cuda.is_available(): raise RuntimeError("GPU required")
    sim=SimulationContext(su.SimulationCfg(dt=DT,device=a.device,use_fabric=True))
    gomp=a.video_style=="gomp"
    light=su.DomeLightCfg(color=(.75,.75,.75),intensity=3000.) if gomp else su.DomeLightCfg(intensity=1800.)
    light.func("/World/Light",light)
    stage=stage_utils.get_current_stage()
    n=a.num_envs; w=math.ceil(math.sqrt(n))
    origins=torch.tensor([[(i%w)*2.5,(i//w)*2.5,0.] for i in range(n)],device=a.device)
    blue=a.video_style=="blue";gray=a.video_style in ("gray","white")
    table_color=(.36,.36,.36) if gomp else (.32,.53,.74) if blue else (.82,.82,.82) if a.video_style=="white" else (.42,.44,.46) if gray else None
    table=su.CuboidCfg(size=tuple(2*x for x in c["table"]["half_size"]),collision_props=su.CollisionPropertiesCfg(),
        visual_material=su.PreviewSurfaceCfg(diffuse_color=table_color,roughness=.42 if gomp else .9,metallic=.5 if gomp else 0.) if table_color is not None else None)
    if gomp:
        floor=su.CuboidCfg(size=(10.,10.,.02),collision_props=None,
            visual_material=su.PreviewSurfaceCfg(diffuse_color=(.65,.65,.65),roughness=1.))
        floor.func("/World/GompVisualFloor",floor,translation=(.5,0.,-.805))
        write(a.out/"video_style.json",dict(style="gomp",reference="GOMP Fig.7 and lib/tasks/gomp_env_cfg.py",
            dome_light_color=[.75,.75,.75],dome_light_intensity=3000.,table_diffuse=list(table_color),table_metallic=.5,
            table_pattern="procedural visual-only 25 mm pitch dark dots; not actual perforations",floor_collision=False,
            original_table_collision=True,robot_and_object_materials="original",camera="unchanged",exact_asset_reproduction=False))
    if blue:
        # Below the original table: visual geometry only, never a support surface.
        backdrop=su.CuboidCfg(size=(2.4,2.4,.02),collision_props=None,
            visual_material=su.PreviewSurfaceCfg(diffuse_color=(.43,.63,.82),roughness=.95))
        write(a.out/"video_style.json",dict(style="blue",table_diffuse=[.32,.53,.74],backdrop_diffuse=[.43,.63,.82],
            backdrop_collision=False,robot_and_object_materials="original",camera_and_lighting="unchanged"))
    if gray:
        # A matte tiled floor underneath the workcell, spanning the external
        # camera view. Render-only geometry: no rigid body or collider.
        grout_color=(.065,.070,.078);tile_color=(.12,.13,.145)
        pitch=.5;gap=.004;count=8
        grout=su.CuboidCfg(size=(count*pitch,count*pitch,.02),collision_props=None,
            visual_material=su.PreviewSurfaceCfg(diffuse_color=grout_color,roughness=1.))
        tile=su.CuboidCfg(size=(pitch-gap,pitch-gap,.012),collision_props=None,
            visual_material=su.PreviewSurfaceCfg(diffuse_color=tile_color,roughness=.96))
        write(a.out/"video_style.json",dict(style=a.video_style,table_diffuse=list(table_color),tile_diffuse=list(tile_color),grout_diffuse=list(grout_color),
            tile_pitch_m=pitch,tile_gap_m=gap,floor_extent_m=count*pitch,backdrop_collision=False,
            robot_and_object_materials="original",camera_and_lighting="unchanged"))
    for i,o in enumerate(origins.cpu().tolist()):
        env=f"/World/envs/env_{i:06d}"
        prim_utils.create_prim(env,"Xform",translation=o)
        table.func(env+"/Table",table,translation=tuple(c["table"]["position"]))
        if gomp:gomp_table_pattern(stage,env+"/VisualTableDots",c["table"]["position"],c["table"]["half_size"])
        if blue:backdrop.func(env+"/VisualBackdrop",backdrop,translation=(.5,0.,-.15))
        if gray:
            floor=env+"/VisualFloor"
            prim_utils.create_prim(floor,"Xform")
            grout.func(floor+"/Grout",grout,translation=(.25,0.,-.18))
            for ix in range(count):
                for iy in range(count):
                    x=.25+(ix-(count-1)/2)*pitch;y=(iy-(count-1)/2)*pitch
                    tile.func(floor+f"/Tile_{ix:02d}_{iy:02d}",tile,translation=(x,y,-.164))
    if source.suffix.lower()==".urdf":
        spawn=su.UrdfFileCfg(asset_path=str(source),fix_base=True,merge_fixed_joints=False,
            force_usd_conversion=True,collision_from_visuals=False,
            usd_dir=str((a.out/"converted_sr5").resolve()),usd_file_name="sr5.usd",
            joint_drive=su.UrdfFileCfg.JointDriveCfg(gains=su.UrdfFileCfg.JointDriveCfg.PDGainsCfg(stiffness=100.,damping=20.)))
    else: spawn=su.UsdFileCfg(usd_path=str(source),activate_contact_sensors=True)
    arm=[f"joint{i}" for i in range(1,7)]
    jaws=["ral_left_jaw","ral_right_jaw"]
    joints={j["name"]:j for j in c["joints"]}
    # Convert once: repeated forced conversion invalidates existing references.
    if source.suffix.lower()==".urdf":
        from isaaclab.sim.converters import UrdfConverter
        converted=UrdfConverter(spawn)
        spawn=su.UsdFileCfg(usd_path=converted.usd_path,activate_contact_sensors=True)
    if a.robot_dynamics=="gomp":
        spawn.rigid_props=su.RigidBodyPropertiesCfg(disable_gravity=True)
        spawn.articulation_props=su.ArticulationRootPropertiesCfg(solver_position_iteration_count=16,solver_velocity_iteration_count=4)
    import traceback
    diagnostics=[]
    for i in range(n):
        path=f"/World/envs/env_{i:06d}/Robot"
        spawn.func(path,spawn,translation=tuple(c["base_position"]),orientation=tuple(c["base_quaternion_wxyz"]))
        prim=stage.GetPrimAtPath(path)
        nodes=list(Usd.PrimRange(prim,Usd.TraverseInstanceProxies())) if prim.IsValid() else []
        roots=[str(x.GetPath()) for x in nodes if x.HasAPI(UsdPhysics.ArticulationRootAPI)]
        bodies=[str(x.GetPath()) for x in nodes if x.HasAPI(UsdPhysics.RigidBodyAPI)]
        js=[dict(path=str(x.GetPath()),type=str(x.GetTypeName()),body0=[str(y) for y in UsdPhysics.Joint(x).GetBody0Rel().GetTargets()],body1=[str(y) for y in UsdPhysics.Joint(x).GetBody1Rel().GetTargets()]) for x in nodes if x.IsA(UsdPhysics.Joint)]
        diagnostics.append(dict(path=path,valid=prim.IsValid(),roots=roots,bodies=bodies,joints=js,children=[str(x.GetPath()) for x in prim.GetChildren()] if prim.IsValid() else []))
        if not a.batch_foundation or i==n-1:write(a.out/"robot_usd_diagnostics.json",dict(source=str(source),worlds=diagnostics if not a.batch_foundation else diagnostics[:1],worlds_checked=len(diagnostics)))
        if a.batch_foundation and ((i+1)%32==0 or i+1==n):emit("RAL_BATCH_SPAWN",kind="robot",completed=i+1,total=n)
        if len(roots)!=1 or len(bodies)<8 or len(js)<8:
            raise RuntimeError("Invalid composed robot USD; inspect robot_usd_diagnostics.json. No artificial articulation root added.")
    suffixes={d["roots"][0].split("/Robot",1)[1] for d in diagnostics}
    if len(suffixes)!=1: raise RuntimeError("Inconsistent articulation root suffixes")
    kp,kd=(800.,40.) if a.robot_dynamics=="gomp" else (1600.,100.)
    robot=Articulation(ArticulationCfg(prim_path="/World/envs/env_.*/Robot"+suffixes.pop(),spawn=None,
        init_state=ArticulationCfg.InitialStateCfg(pos=tuple(c["base_position"]),rot=tuple(c["base_quaternion_wxyz"]),joint_pos={k:joints[k]["home"] for k in arm+jaws}),
        actuators={"arm":ImplicitActuatorCfg(joint_names_expr=arm,stiffness=kp,damping=kd,effort_limit_sim={k:max(abs(x) for x in joints[k]["force_range"]) for k in arm}),
                   "jaw":ImplicitActuatorCfg(joint_names_expr=jaws,stiffness=1000.,damping=35.,effort_limit_sim=a.jaw_effort)}))
    # Mixed USD assets in one shared GPU rigid-body view, as in the vector probe.
    assigned=[];bounds=[];expected_paths=[]
    for i in range(n):
        row=rows[i%len(rows)]
        path=f"/World/envs/env_{i:06d}/Object"
        if a.foundation_test:
            # Separate engineering fixture, never passed off as a YCB asset.
            row=dict(row,object_id="foundation_cuboid_45x40x60mm",source_sha256="synthetic_fixture_v1")
            cfg=su.CuboidCfg(size=(.045,.040,.060),rigid_props=su.RigidBodyPropertiesCfg(rigid_body_enabled=True,kinematic_enabled=False,angular_damping=.05,solver_position_iteration_count=16),mass_props=su.MassPropertiesCfg(density=600.),collision_props=su.CollisionPropertiesCfg(collision_enabled=True),visual_material=su.PreviewSurfaceCfg(diffuse_color=(.8,.35,.12)))
        else:
            cfg=su.UsdFileCfg(usd_path=row["usd_path"],scale=tuple(row["scale"]),
            rigid_props=su.RigidBodyPropertiesCfg(rigid_body_enabled=True,kinematic_enabled=False,angular_damping=.05,solver_position_iteration_count=16),
            mass_props=su.MassPropertiesCfg(density=1000.),collision_props=su.CollisionPropertiesCfg(collision_enabled=True))
        cfg.func(path,cfg,translation=(.56,0.,.35))
        prim=stage.GetPrimAtPath(path)
        nodes=list(Usd.PrimRange(prim,Usd.TraverseInstanceProxies()))
        bodies=[x for x in nodes if x.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(bodies)!=1 or not any(x.HasAPI(UsdPhysics.CollisionAPI) for x in nodes):raise RuntimeError("Invalid rigid object "+row["object_id"])
        expected_paths.append(str(bodies[0].GetPath()))
        bb=UsdGeom.BBoxCache(Usd.TimeCode.Default(),[UsdGeom.Tokens.default_,UsdGeom.Tokens.render],useExtentsHint=False).ComputeWorldBound(prim).ComputeAlignedRange()
        lo=np.asarray(bb.GetMin(),float);hi=np.asarray(bb.GetMax(),float)
        if not np.isfinite([lo,hi]).all() or np.min(hi-lo)<=0:raise RuntimeError("Bad bounds "+row["object_id"])
        bounds.append([lo.tolist(),hi.tolist()]);assigned.append(row)
        if a.batch_foundation and ((i+1)%32==0 or i+1==n):emit("RAL_BATCH_SPAWN",kind="fixture",completed=i+1,total=n)
    if len({x.split("/Object",1)[1] for x in expected_paths})!=1:raise RuntimeError("Mixed rigid-root suffixes not supported")
    obj=RigidObject(RigidObjectCfg(prim_path="/World/envs/env_.*/Object",spawn=None,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(.56,0.,.35))))
    # Explicit sensors in each world, avoid assuming tensor order.
    cameras={}; contacts={}
    camera_spawn=su.PinholeCameraCfg(focal_length=18.,horizontal_aperture=2*18.*math.tan(math.radians(58.)/2)*a.width/a.height,
                                    clipping_range=(.03,3.))
    z=2**-.5
    ext_R=torch.tensor([[0.,z,-z],[1.,0.,0.],[0.,-z,-z]],device=a.device)
    ext_q=tuple(quat_from_matrix(ext_R).cpu().tolist())
    for i in range(n if not a.batch_foundation else 0):
        env=f"/World/envs/env_{i:06d}"
        wrist=env+"/Robot/ral_optical"
        if not stage.GetPrimAtPath(wrist).IsValid(): raise RuntimeError("Missing calibrated optical link")
        for name,path,pos,rot,conv in [
            ("external",env+"/ExternalCamera",(1.26,0.,.7205),ext_q,"ros"),
            ("wrist",wrist+"/WristCamera",(0.,0.,0.),(0.,1.,0.,0.),"opengl")]:
            cameras[i,name]=Camera(CameraCfg(prim_path=path,update_period=0.,width=a.width,height=a.height,
                data_types=["rgb","distance_to_image_plane","instance_id_segmentation_fast"],
                colorize_instance_id_segmentation=False,update_latest_camera_pose=True,
                spawn=camera_spawn,offset=CameraCfg.OffsetCfg(pos=pos,rot=rot,convention=conv)))
        target=stage.GetPrimAtPath(env+"/Object")
        bodies=[str(x.GetPath()) for x in Usd.PrimRange(target,Usd.TraverseInstanceProxies()) if x.HasAPI(UsdPhysics.RigidBodyAPI)]
        if len(bodies)!=1: raise RuntimeError("Expected one object rigid body")
        for name in ("left","right"):
            contacts[i,name]=ContactSensor(ContactSensorCfg(prim_path=env+"/Robot/ral_"+name+"_finger",
                update_period=0.,history_length=0,filter_prim_paths_expr=bodies))
    sim.set_camera_view(eye=[1.5,1.5,1.1],target=[.5,0.,.15])
    sim.reset()
    write(a.out/"inventory.json",dict(joints=list(robot.joint_names),bodies=list(robot.body_names),source=str(source),bbox=bounds))
    if robot.num_instances!=n or obj.num_instances!=n or not robot.is_fixed_base: raise RuntimeError("Wrong tensor view or base")
    raw=robot.root_physx_view.get_jacobians()
    scenes=[PhysxSchema.PhysxSceneAPI(x) for x in stage.Traverse() if x.IsA(UsdPhysics.Scene)]
    gpu=raw.is_cuda and obj.data.root_pose_w.is_cuda and bool(scenes) and all(x.GetEnableGPUDynamicsAttr().Get() is True and str(x.GetBroadphaseTypeAttr().Get()).upper()=="GPU" for x in scenes)
    if not gpu: raise RuntimeError("GPU evidence failed")
    ctl=SR5BatchController(robot,c)
    if a.robot_dynamics=="gomp":
        # The imported USD can have additional joint friction; explicitly clear
        # it on the six arm DOFs only and audit the effective tensor values.
        from isaacsim.core.version import get_version
        if int(get_version()[2])>=5:
            before=robot.root_physx_view.get_dof_friction_properties()[:,ctl.arm_ids,:].clone()
            robot.write_joint_friction_coefficient_to_sim(0.,joint_ids=ctl.arm_ids)
            robot.write_joint_dynamic_friction_coefficient_to_sim(0.,joint_ids=ctl.arm_ids)
            robot.write_joint_viscous_friction_coefficient_to_sim(0.,joint_ids=ctl.arm_ids)
            after=robot.root_physx_view.get_dof_friction_properties()[:,ctl.arm_ids,:]
        else:
            before=robot.root_physx_view.get_dof_friction_coefficients()[:,ctl.arm_ids].clone()
            robot.write_joint_friction_to_sim(0.,joint_ids=ctl.arm_ids)
            after=robot.root_physx_view.get_dof_friction_coefficients()[:,ctl.arm_ids]
        gravity_audit=[]
        for prim in stage.Traverse():
            path=str(prim.GetPath())
            if "/Robot/" in path or path.endswith("/Robot") or "/Object/" in path or path.endswith("/Object"):
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                    api=PhysxSchema.PhysxRigidBodyAPI(prim)
                    gravity_audit.append(dict(path=path,disable_gravity=api.GetDisableGravityAttr().Get()))
        write(a.out/"robot_dynamics_audit.json",dict(profile="gomp",kp=kp,kd=kd,friction_before=before.cpu().tolist(),friction_after=after.cpu().tolist(),gravity=gravity_audit,effort_limits_unchanged=True,object_dynamics_unchanged=True))
        if not bool((after.abs()<1e-6).all()):raise RuntimeError("Arm friction override failed")
        arm_gravity=[x for x in gravity_audit if "/Robot" in x["path"]]
        object_gravity=[x for x in gravity_audit if "/Object" in x["path"]]
        if not arm_gravity or not object_gravity or any(x["disable_gravity"] is not True for x in arm_gravity) or any(x["disable_gravity"] is True for x in object_gravity):raise RuntimeError("Robot-only gravity profile audit failed")
    # Match robot and object view ordering independently by world position.
    def mapping(pos):
        d=torch.cdist(pos[:,:2],origins[:,:2])
        idx=d.argmin(1)
        if idx.unique().numel()!=n or float(d.min(1).values.max())>.9: raise RuntimeError("View mapping failed")
        return idx
    ri=mapping(robot.data.root_pos_w); oi=mapping(obj.data.root_pos_w)
    order=oi.argsort()[ri]
    o=origins[ri]
    world_rows=[assigned[int(i)] for i in ri.cpu().tolist()]
    bb=torch.tensor(bounds,device=a.device,dtype=torch.float32)[ri]
    box=torch.stack([torch.stack((bb[:,i,0],bb[:,j,1],bb[:,k,2]),dim=1) for i in (0,1) for j in (0,1) for k in (0,1)],dim=1)
    root=obj.data.root_pose_w[order].clone()
    corners=quat_apply(quat_inv(root[:,3:7])[:,None].expand(-1,8,-1),box-root[:,None,:3])
    write(a.out/"world_mapping.json",dict(objects=[x["object_id"] for x in world_rows],env_ids=ri.cpu().tolist(),gpu=bool(gpu),manifest_sha256=sha(a.manifest)))
    qhome=robot.data.default_joint_pos.clone()
    lim=robot.data.soft_joint_pos_limits
    if bool(((qhome<lim[...,0])|(qhome>lim[...,1])).any()): raise RuntimeError("Home outside joint limits")
    ctl.reset()
    gravity_fn=None
    effort_limits=torch.tensor([max(abs(v) for v in joints[name]["force_range"]) for name in arm],device=a.device)
    if a.joint_gravity_comp:
        view=robot.root_physx_view
        gravity_fn=getattr(view,"get_generalized_gravity_forces",None)
        if gravity_fn is None:gravity_fn=getattr(view,"get_gravity_compensation_forces",None)
        if gravity_fn is None:raise RuntimeError("PhysX gravity compensation API unavailable")
        sample=gravity_fn()
        if sample.shape!=robot.data.joint_pos.shape or not bool(torch.isfinite(sample).all()):raise RuntimeError("Unexpected gravity compensation shape or values")
        write(a.out/"joint_gravity_config.json",dict(enabled=True,api=gravity_fn.__name__,arm_effort_limits_nm=effort_limits.cpu().tolist(),home_gravity_nm=sample[:,ctl.arm_ids].cpu().tolist(),effort_limit_unchanged=True))
    def step():
        if gravity_fn is not None:
            gravity=gravity_fn()[:,ctl.arm_ids]
            if not bool(torch.isfinite(gravity).all()):raise RuntimeError("Nonfinite gravity compensation")
            robot.set_joint_effort_target(gravity.clamp(min=-effort_limits,max=effort_limits),joint_ids=ctl.arm_ids)
        robot.write_data_to_sim();sim.step(render=not a.headless);robot.update(DT);obj.update(DT)
    # Numerical Jacobian check at home, before object reset or interaction.
    # Perturb joint state only during calibration; never during physical actions.
    def measure_at(qstate):
        robot.write_joint_state_to_sim(qstate,torch.zeros_like(qstate))
        robot.set_joint_position_target(qstate)
        robot.write_data_to_sim()
        sim.forward()
        robot.update(DT)
        pp,qq,off=ctl.tcp_pose()
        return pp.clone(),qq.clone(),ctl.jacobian(off).clone()
    p0,r0,j0=measure_at(qhome)
    cols=[]
    eps=.002
    for jid in ctl.arm_ids:
        plus=qhome.clone();minus=qhome.clone()
        plus[:,jid]+=eps;minus[:,jid]-=eps
        pp,qp,_=measure_at(plus);pm,qm,_=measure_at(minus)
        cols.append(torch.cat(((pp-pm)/(2*eps),orientation_error(qp,qm)/(2*eps)),dim=-1))
    jfd=torch.stack(cols,dim=-1)
    denom=jfd.norm(dim=(1,2)).clamp_min(1e-6)
    rel=(j0-jfd).norm(dim=(1,2))/denom
    write(a.out/"jacobian_check.json",dict(relative_error=rel.cpu().tolist(),analytic=j0[0].cpu().tolist(),numerical=jfd[0].cpu().tolist(),epsilon_rad=eps))
    if not bool(torch.isfinite(rel).all() and (rel<.15).all()):
        raise RuntimeError("Jacobian finite difference check failed; inspect jacobian_check.json")
    joint_ik=None
    if a.grasp_controller=="joint":
        from ral_isaac_joint_ik import JointIK
        joint_ik=JointIK(qhome[:,ctl.arm_ids],p0-o,r0,jfd,lim[:,ctl.arm_ids])
        checks=[]
        for offset in ([.18,-.22,.31,.17,-.19,.25],[-.27,.34,-.20,-.33,.28,-.41],[.45,.12,-.35,.42,-.28,.31]):
            qstate=qhome.clone()
            qstate[:,ctl.arm_ids]+=torch.tensor(offset,device=a.device)
            qstate=qstate.clamp(min=lim[...,0],max=lim[...,1])
            pp,qq,jj=measure_at(qstate)
            predp,predq,predj=joint_ik.fk(qstate[:,ctl.arm_ids],torch.arange(n,device=a.device))
            pe=(predp-(pp-o)).norm(dim=1)
            ae=orientation_error(predq,qq).norm(dim=1)
            je=(predj-jj).norm(dim=(1,2))/jj.norm(dim=(1,2)).clamp_min(1e-6)
            checks.append(dict(offset=offset,position_error_m=pe.cpu().tolist(),rotation_error_rad=ae.cpu().tolist(),jacobian_relative_error=je.cpu().tolist()))
        ok=all(max(x["position_error_m"])<.003 and max(x["rotation_error_rad"])<.02 and max(x["jacobian_relative_error"])<.10 for x in checks)
        write(a.out/"joint_ik_model_check.json",dict(passed=ok,checks=checks))
        if not ok:raise RuntimeError("Offline kinematics disagrees with PhysX; inspect joint_ik_model_check.json")
    ctl.reset()
    if a.batch_foundation:
        from ral_isaac_batch_foundation import run
        return run(a,sim,robot,obj,ctl,step,ri,order,o,DT,joint_ik)
    from ral_isaac_state_bank import collect
    return collect(a,sim,robot,obj,ctl,step,cameras,contacts,ri,order,o,corners,world_rows,DT,sha(a.manifest),sha(a.contract),joint_ik=joint_ik)

try:
    rc=main()
except Exception as e:
    import traceback
    write(a.out/"fatal.json",dict(error=repr(e),traceback=traceback.format_exc()));emit("RAL_SR5_FATAL",error=repr(e));rc=2
print("RAL_SR5_MAIN_RETURNED",json.dumps({"return_code":int(rc)}),flush=True)
if a.exit_on_complete and a.headless:
    print("RAL_SR5_EXIT",json.dumps({"return_code":int(rc),"mode":"headless_forced"}),flush=True)
    sys.stdout.flush();sys.stderr.flush();os._exit(rc)
print("RAL_SR5_APP_CLOSE_BEGIN",json.dumps({"return_code":int(rc)}),flush=True)
app.close()
print("RAL_SR5_EXIT",json.dumps({"return_code":int(rc),"mode":"app_closed"}),flush=True)
raise SystemExit(rc)
