#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
shopt -s nullglob
files=(outputs/upstream_mj/gomp_v4* outputs/upstream_mj/v4_* *v4*.log scripts/ral_upstream*v4.py scripts/ral_sr5_servo_profile.py ral_upstream_mj_v4.sh ral_upstream_v4_collect.sh ral_upstream_v4_render.sh)
[[ ${#files[@]} -gt 0 ]]
tar -czf GOMP_Upstream_V4_Results.tar.gz "${files[@]}"
ls -lh GOMP_Upstream_V4_Results.tar.gz
