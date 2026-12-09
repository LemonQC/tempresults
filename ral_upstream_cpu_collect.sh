#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
shopt -s nullglob
files=(outputs/upstream_mj/v3_audit_official outputs/upstream_mj/v3_cpu* v3_audit_official.log v3_cpu*.log scripts/ral_upstream_cpu*.py ral_upstream_cpu*.sh)
existing=()
for f in "${files[@]}"; do [[ ! -e "$f" ]] || existing+=("$f"); done
tar -czf GOMP_CPU_V3_Results.tar.gz "${existing[@]}"
ls -lh GOMP_CPU_V3_Results.tar.gz
