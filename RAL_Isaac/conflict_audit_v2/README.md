# RAL conflict protocol audit v2

Independent follow-up to v1. The main experiment is not just a new reward or more candidate openings. For each fixed local contact/TCP relation, eliminate the symmetric pre-opening variable analytically before calculating the remaining tabletop conflict.

## Model

Let u be half the commanded jaw opening, d the half contact width plus precontact gap, f the finger thickness. A clipped object triangle in the approach y/z slab projects to [l,h] along the closing axis. Intersection with [u,u+f] is equivalent to u in [l-f,h]. The negative finger uses reflected x. The closure sweep [d,u+f] produces an upper bound on u; the palm is independent of u. The smallest opening outside all forbidden intervals, with a numerical guard, is checked again by full swept-box SAT and (for watertight meshes) containment. If verification fails, retain only a separately verified full-open witness if available. No candidate means unknown, not ungraspable. No synthetic assets are used outside unit tests.

For symmetric fixed-orientation box jaws with straight approach, the smallest verified opening dominates larger openings in TABLE minimum clearance for a fixed contact/TCP relation. It does not necessarily dominate force closure, reachability, uncertainty, or general curved paths. The finite candidate search and guard mean this is not a certificate over all grasps. Mesh winding and non-watertight cases remain limitations. The gripper is still a proxy, not a calibrated SR5 URDF. The open/close protocol uses a precontact gap, not physical grasp execution.

## Run

Use the existing RAL_Isaac root and CUDA/Isaac Python, with v1 sibling directory. No reinstall. Source assets and SHA256 use existing frozen manifest. 
```bash
python conflict_audit_v2/ral_conflict_protocol.py --selftest --device cuda:0
mkdir -p outputs
set -o pipefail
python -u conflict_audit_v2/ral_conflict_protocol.py \
  --asset-root ../RAL_MuJoCo/data/GOMP_USD \
  --ids gomp_seen_001 gomp_seen_002 gomp_seen_005 gomp_seen_011 gomp_seen_048 \
  --rays 512 --rolls 12 --trials 2048 --grasps 256 --directions 2048 \
  --gripper-json conflict_audit_v1/gripper_proxy.json \
  --device cuda:0 --out outputs/conflict_protocol_smoke_v2 2>&1 | tee outputs/conflict_protocol_smoke_v2.log
```

Use a new output directory for each run. For coverage sensitivity increase --rays, --rolls, --trials and --grasps together; retain the same seed and settings otherwise. Prefix statistics refer to the actual shared proposal stream, not independently regenerated candidates. If cap_hit is true, increase --grasps for further coverage. Seed changes also change the proposal stream. Freeze method before evaluating Unseen.

Optional historical records: pass --state-glob 'datasets/reports/**/states.json' --quat-order wxyz only if you verify that the source uses wxyz. The parser accepts records with asset hashes, pose_local and settling. It reports geometry alongside historical labels but does not establish causal pairing or stability. It does not use historical successful grasp labels to build candidates.

## Outputs

summary.csv/json; each object has proposals.csv, coverage.csv, directions.csv, cache.npz, meta.json, residual_conflict.png if matplotlib is available.

Compare sphere/hull/historical fixed_clear_fraction, adaptive_clear_fraction, protocol_repair_fraction and adaptive_residual_fraction. If fixed_retained=0 the fixed protocol result is unknown rather than a physical negative (fixed fraction null). The repaired fraction is conditional on this finite common proposal library and proxy. Hull normals are NOT verified stable states. Residual fraction is NOT physical ungraspability. The angular lower bound uses a conservative Lipschitz radius for the retained library; the sampled feasible-direction upper bound is geometric only, not physical reachability. No sampled clear direction means upper bound unavailable. same_object_512_reward_ms times the reward kernel only, not Isaac simulation. Surface-fixed disagreement and analytical SAT rejection counters are important diagnostics; do not ignore them.

No PPO training yet. If adaptive opening removes most of the apparent conflicts, that is evidence against using fixed-protocol conflicts as a learning target. If residual remains, the next step is stable-state physical validation and matched before/after actual grasps, not automatically calling every residual state impossible.
