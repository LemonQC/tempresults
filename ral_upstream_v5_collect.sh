#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
shopt -s nullglob
files=(outputs/upstream_mj/gomp_v5* outputs/upstream_mj/v5_* *v5*.log scripts/ral_upstream_gomp_v5.py ral_upstream_mj_v5.sh ral_upstream_v5_collect.sh README_GOMP_V5_CN.md)
tar -czf GOMP_Upstream_V5_Results.tar.gz "${files[@]}"
ls -lh GOMP_Upstream_V5_Results.tar.gz
