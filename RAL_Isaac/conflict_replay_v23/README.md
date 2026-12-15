# V23 — Direct physical replay of cached candidates

Run from the existing RAL_Isaac project with the existing leisaac environment:
```bash
python conflict_replay_v23/run_replay.py --selftest
python -u conflict_replay_v23/run_replay.py
```

Reuses outputs/conflict_protocol_v21, outputs/conflict_settled_v22, source states.json files referenced by the latter, original/localized manifests and existing SR5 control utilities. No new grasp synthesis, no PPO, no GraspNet inference. All candidates use the original 80 mm full opening / 100 mm straight pregrasp protocol; adaptive-only candidates are excluded. Default 3 mm proxy clearance is a conservative replay filter, not a new task definition. For each object select up to 3 known-positive states and 6 earlier unsuccessful-but-proxy-clear states, up to 3 new candidates each. Recorded known successful TCP also replayed when present. A selected candidate is transformed using the actual restored pose and its proxy clearance rechecked. Existing controller and success gate are reused from success-ppo-external-v2; only copies of two orchestration files are patched, core IK/executor unchanged. Uses the historical joint/tensor GOMP-inspired arm dynamics profile, not GOMP task policy or cache. Single simulation environment per process, sequential cases, no claim of 512-world throughput. The executor is not a complete full-arm collision planner. Physical grasp success determined by the existing bilateral contact/lift/hold criteria, not geometry.

Manifest verifies the original asset and exact composed file used in V2.1. Historical records must match the composed hash exactly; original-wrapper-only aliases are not physically replayed. 1170 mismatches from V2.2 remain unresolved; no bypass. The selected historical records are not random independent population samples. No actual failed state is claimed impossible. Residual conflict states are not deliberately collided. Standalone usd-core is excluded from subprocess PYTHONPATH.

`--prepare-only` writes plan, exact replay manifest, per-object specs and eligibility.csv without simulator startup. `--run-prepared` runs the same plan (completed object runs reused, partial evidence archived). Use a new --out for new selection. Summary JSON and replay_cases.csv distinguish missing results, reset mismatch, planning rejection, physical attempts and success. Inspect physical/<id>/console.log and raw trial files if incomplete. No new dependencies beyond existing numpy/scipy/Isaac environment. This integration has not been executed in Isaac on the workstation yet; run selftest first.
