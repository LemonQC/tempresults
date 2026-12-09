#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
shopt -s nullglob
files=(outputs/upstream_mj/v3_audit_* outputs/upstream_mj/gomp_v3 v3_audit_*.log upstream_gomp_v3.log ral_upstream_mj_v3.sh scripts/ral_upstream*_v3.py methods/mjwarp_batch/upstream_contact_audit_v3.py)
existing=()
for f in "${files[@]}"; do [[ ! -e "$f" ]] || existing+=("$f"); done
tar -czf GOMP_Upstream_V3_Results.tar.gz "${existing[@]}"
ls -lh GOMP_Upstream_V3_Results.tar.gz
