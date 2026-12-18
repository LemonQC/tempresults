#!/usr/bin/env bash
# Six GOMP seen objects, bounded offline pilot, no PPO or reverse actions.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
PY="${PYTHON_BIN:-python}"
ROUNDS="${ROUNDS:-8}"
SEED="${SEED:-73107}"
OUT="${OUT_ROOT:-reports/fexec_multiobject_pilot_v7_$(date +%Y%m%d_%H%M%S)}"
ROOT="${RAL_MUJOCO_ROOT:-$HOME/cipan/lemon/RAL_MuJoCo}"
URDF="${ROBOT_URDF:-$ROOT/RobotSR5/source/assembled_portable.urdf}"
ASSETS="${GOMP_ASSET_ROOT:-$ROOT/data/GOMP_USD}"
GPY="${GRASPNET_PYTHON:-$HOME/miniconda3/envs/ral/bin/python}"
GROOT="${GRASPNET_ROOT:-$ROOT/third_party/graspnet-baseline}"
CKPT="${GRASPNET_CHECKPOINT:-$GROOT/checkpoint-rs.tar}"
OBJECTS=(gomp_seen_000 gomp_seen_002 gomp_seen_004 gomp_seen_005 gomp_seen_011 gomp_seen_012)
[[ "$ROUNDS" =~ ^[0-9]+$ ]] && (( ROUNDS >= 1 && ROUNDS <= 24 )) || { echo "ROUNDS must be 1..24"; exit 2; }
[[ ! -e "$OUT" ]] || { echo "Output already exists: $OUT"; exit 2; }
test -f "$URDF" && test -d "$ASSETS" && test -x "$GPY" && test -d "$GROOT" && test -f "$CKPT" || {
  printf 'Missing local asset or GraspNet dependency:\n%s\n' "$URDF" "$ASSETS" "$GPY" "$GROOT" "$CKPT"
  exit 2
}
bash -n "$0"
"$PY" -m py_compile scripts/ral_isaac_state_collect.py scripts/ral_isaac_state_bank.py scripts/ral_export_fexec_pilot_v7.py
"$PY" scripts/ral_export_fexec_pilot_v7.py --self-test
"$PY" - "$ASSETS" "${OBJECTS[@]}" <<'PY'
import json, hashlib, sys
from pathlib import Path
root = Path(sys.argv[1])
manifest = json.loads(Path("assets/gomp_manifest.json").read_text())
objects = {x["object_id"]:x for x in manifest["objects"]}
for oid in sys.argv[2:]:
    x = objects[oid]
    assert x["official_split"] == "seen", oid
    p = root / x["usd_relpath"]
    assert p.is_file(), p
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    assert h.hexdigest() == x["source_sha256"], f"Asset hash mismatch: {oid}"
    print("RAL_ASSET_OK", oid, x["usd_relpath"], flush=True)
PY
if command -v nvidia-smi >/dev/null; then
    FREE="$(nvidia-smi --id=0 --query-gpu=memory.free --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
    if [[ "$FREE" =~ ^[0-9]+$ ]] && (( FREE < 12000 )); then
        echo "GPU 0 free memory $FREE MiB; this pilot requires at least 12000 MiB free before startup."
        exit 3
    fi
fi
mkdir -p "$OUT"
echo "Output: $OUT"
echo "Objects: ${OBJECTS[*]}; rounds=$ROUNDS; seed=$SEED"
"$PY" -u scripts/ral_isaac_state_collect.py \
  --robot-urdf "$URDF" --manifest assets/gomp_manifest.json --contract assets/sr5_contract.json \
  --asset-root "$ASSETS" --graspnet-python "$GPY" --graspnet-root "$GROOT" --graspnet-checkpoint "$CKPT" \
  --num-envs 6 --objects "${OBJECTS[@]}" \
  --rounds "$ROUNDS" --seed "$SEED" --drop-mode support --reverse-per-positive 0 \
  --grasp-controller joint --robot-dynamics gomp --cartesian-plan --cartesian-speed-scale .5 \
  --grasp-control-stride 2 --jaw-effort 35 --min-down .25 \
  --top-k 10 --grasp-budget 30 --min-hard-attempts 2 --infer-batch-size 2 \
  --graspnet-collision-thresh .01 --candidate-policy score \
  --width 640 --height 480 --archive-mode labeled --points-only --retain-audit-observations \
  --headless --enable_cameras --device cuda:0 --exit-on-complete --out "$OUT" \
  2>&1 | tee "$OUT/run.log"
"$PY" scripts/ral_export_fexec_pilot_v7.py "$OUT" | tee "$OUT/export.log"
echo "Full evidence: $OUT"
echo "Upload only fexec_pilot_summary.json and collection_config.json. Keep raw rounds, candidate_index.jsonl, and points local."
