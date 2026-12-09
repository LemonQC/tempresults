#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
ROOT="$PWD"; export PYTHONPATH="$ROOT/.deps/upstream-mj-v1:$ROOT/.deps/mjwarp-3.5-v1:$ROOT:${PYTHONPATH:-}"
test -f "$ROOT/.deps/mjwarp-3.5-v1/READY"
exec python -u scripts/ral_upstream_gomp_v2.py "$@"
