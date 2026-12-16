# V24.2 execution-path-aware fixed-cache collection

> **Research-direction clarification:** V24.2 is an engineering validation pilot, not the primary research idea. The primary research direction is the tabletop–gripper swept-volume conflict field and learning physical pushes that reduce this conflict without prescribing one target pose. See [Conflict-volume main framework](CONFLICT_VOLUME_MAIN_FRAMEWORK.md). The execution-aware checks below support physical feasibility validation; they do not replace the conflict-field objective.

V24.2 is an engineering-validation branch built on the corrected V24.1 symmetry propagation. It retains the exact V21 fixed-cache assets and physical grasp/lift/hold gates.

## What changed in V24.2

1. **Shared trajectory planner.** `TensorExecutor.plan_move()` now builds the same sampled joint-space / Cartesian path used by physical `move()`, without stepping physics. The grasp preflight checks the complete sequence:
   - home/current TCP to pregrasp (free-space joint transit);
   - pregrasp to grasp (Cartesian approach);
   - grasp to 100 mm lift (Cartesian lift).
2. **Symmetry selection is path-aware.** Both parallel-jaw orientations are evaluated through the same pregrasp, approach, and lift path checks. The selected orientation and per-phase diagnostics are saved before candidate admission.
3. **Settling timeout is extended to 24 s.** The continuous stable window remains 2 s. Existing linear/angular velocity, pose-drift, TCP-home, arm-velocity, and jaw criteria are unchanged. The longer timeout is a diagnostic test, not a relaxation of the stable-state definition.
4. **New output protocol and directory.** Default output is `outputs/conflict_collect_v24_2`; provenance/summary identify `ral_v24_2_fixed_cache_execution_path`.

## Important scope boundary

The path preflight shares the executor's existing checks: endpoint IK, waypoint IK continuity, joint-step bound, TCP line-deviation bound, and sampled gripper/finger proxy clearance above the table. **It is not full-arm mesh collision checking** and must not be described as proving collision-free motion for the entire robot.

V24.2 remains a privileged-pose, fixed-cache, no-interaction, no-learning engineering pilot. A state with no candidate is only infeasible under the current V21 cache and proxy/clearance protocol; it is not an absolute ungraspability label.

## Frozen V21 cache location

The V21 cache is a required frozen input and is not recreated by V24.2. The default is `RAL_Isaac/outputs/conflict_protocol_v21`. If this checkout is `tempresults/RAL_Isaac`, the launcher also checks the sibling canonical checkout at `../../RAL_Isaac/outputs/conflict_protocol_v21` (resolved automatically only when `run_config.json` and all selected objects' `cache.npz` / `meta.json` files exist).

If your cache is elsewhere, pass its absolute directory explicitly:

```bash
python -u conflict_collect_v24/run_v24.py --cache /absolute/path/to/conflict_protocol_v21 --envs 8 --rounds 2 --top-k 10 --search 64 --drop so3 --settle-timeout-s 24 --out outputs/conflict_collect_v24_2 --prepare-only
```

Do not create an empty cache folder or regenerate a different cache while claiming a same-cache V24.1/V24.2 comparison. The launcher validates the cache's `run_config.json`, object files, and hashes before execution.

## Run

Run from `RAL_Isaac` using the validated leisaac/IsaacLab Python environment:

```bash
python conflict_collect_v24/run_v24.py --selftest
python -u conflict_collect_v24/run_v24.py --envs 8 --rounds 2 --top-k 10 --search 64 --drop so3 --settle-timeout-s 24 --out outputs/conflict_collect_v24_2 --prepare-only
python -u conflict_collect_v24/run_v24.py --out outputs/conflict_collect_v24_2 --run-prepared
```

Do not overwrite V24.1 output. First inspect the 8-world pilot and compare:
- candidate preflight pass rates by pregrasp / approach / lift;
- preflight-versus-execution agreement;
- tracking failure stage counts;
- minimum planned and observed finger/table clearance;
- settling acceptance and timeout reasons by object;
- physical lift/hold success.

Only expand to 32 camera worlds after the 8-world pilot passes.

## 中文研究框架

- **主研究框架：** [冲突空间驱动的推抓协同（冲突体积、冲突比例与学习目标）](CONFLICT_VOLUME_MAIN_FRAMEWORK.md)。
- [V24.2 中文执行感知补充框架](V24_2_CHINESE_FRAMEWORK.md)：只描述机器人执行可行性支撑模块，不作为主创新方向。

## Research direction

See [V24.2 research and implementation design](V24_2_RESEARCH_DESIGN.md). The intended research contribution is not simply adding a push before grasping. The primary proposed distinction from GOMP is the **tabletop–gripper swept-volume conflict field**: quantify the overlap between the gripper's required grasp sweep and the tabletop half-space, then learn physical reconfiguration actions that reduce this conflict and lead to verified grasps. Robot-state, IK, trajectory, and lift/hold checks are supporting execution-validation modules. This remains a research hypothesis until conflict-volume metrics, paired physical push transitions, policy learning, and ablations are implemented and validated.

## Provenance requirements

Every formal run must retain:
- code commit SHA and branch;
- object manifest, USD asset, robot URDF, contract, and cache hashes;
- complete command line and simulator versions;
- settling report, per-candidate trajectory-preflight checks, physical trial diagnostics, and videos where enabled.

V24.2 adds path-level checks but does not yet implement the push-transition collection or train a learned policy.
