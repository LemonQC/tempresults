#!/usr/bin/env bash
# Paired V3 / V4 grasp executor reliability; no learning or new assets.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
PY="${PYTHON_BIN:-python}"
OUT="${OUT:-datasets/grasp_reliability_v4_test12}"
MANIFEST="${MANIFEST:-assets/gomp_manifest_local_ycb.json}"
test -s "$MANIFEST" || { echo "Missing local manifest: $MANIFEST"; exit 1; }
if [ -e "$OUT/collection_config.json" ]; then
  echo "Choose a new OUT directory; paired audit does not support resume."
  exit 1
fi
mkdir -p "$OUT"
"$PY" -m py_compile scripts/ral_grasp_geometry.py scripts/ral_isaac_state_collect.py scripts/ral_isaac_state_bank.py
# A geometry-only fixture checks coordinate conventions before starting Kit.
"$PY" - <<'PYTEST'
import sys
sys.path.insert(0,"scripts")
import numpy as np
from ral_grasp_geometry import topdown_candidates, diverse_pool, local_topdown_candidates
u,v=np.meshgrid(np.linspace(-.024,.024,61),np.linspace(-.030,.030,61))
target=np.stack([.56+u.ravel(),v.ravel(),np.full(u.size,.045)],axis=1)
options=topdown_candidates(target,target,np.zeros(3),np.eye(3))
assert options, "Geometry fixture found no candidates"
for b in options:
    R=np.asarray(b["rotation"])
    assert abs(np.linalg.det(R)-1)<1e-8 and b["finger_clearance_m"]>=.004
    assert b["width_m"]<=.074 and np.allclose(R[:,2],[0,0,-1])
assert diverse_pool([],options,6,[])[:1]==options[:1]
local=local_topdown_candidates(target,target,np.zeros(3),np.eye(3))
assert local, "V5 local geometry fixture found no candidates"
for b in local:
    assert b["finger_clearance_m"]>=.004 and .006<=b["width_m"]<=.074
    assert abs(np.linalg.det(np.asarray(b["rotation"]))-1)<1e-8
print("RAL_GRASP_GEOMETRY_SMOKE_PASS",len(options), "local_v5",len(local),flush=True)
PYTEST
"$PY" -u scripts/ral_isaac_state_collect.py --robot-urdf ../RAL_MuJoCo/RobotSR5/source/assembled_portable.urdf \
 --success-ppo --grasp-reliability --tensor-executor --cartesian-plan --grasp-controller joint --robot-dynamics gomp \
 --objects gomp_seen_001 gomp_seen_002 gomp_seen_004 gomp_seen_005 gomp_seen_006 gomp_seen_007 \
 --manifest "$MANIFEST" --num-envs "${ENVS:-12}" --rounds "${ROUNDS:-4}" --seed "${SEED:-73}" \
 --horizon 3 --reverse-per-positive 0 --drop-mode support --top-k 1 --min-hard-attempts 1 \
 --live-grasp-attempts "${GRASP_ATTEMPTS:-3}" --grasp-preflight "${PREFLIGHT:-6}" --proposal-repeats "${PROPOSALS:-3}" \
 --candidate-policy score --min-down 0 --infer-batch-size "${INFER_BATCH:-4}" \
 --archive-mode key --case-envs "${CASE_ENVS:-1}" --case-rounds 2 --case-ppo-rounds 0 --case-fps 12 \
 --headless --enable_cameras --device "${DEVICE:-cuda:0}" --exit-on-complete --out "$OUT" "$@" 2>&1 | tee "$OUT/run.log"
