#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
mode="${1:-cpu}"
if [[ $# -gt 0 ]]; then shift; fi
export PYTHONPATH="$ROOT/.deps/upstream-mj-v1:$ROOT/.deps/mjwarp-3.5-v1:$ROOT:${PYTHONPATH:-}"
case "$mode" in
cpu)
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
  exec python -u scripts/ral_upstream_gomp_v4.py --device cpu --worlds 24 --updates 1000 --eval-draws 4 --eval-every 250 --save-every 50 --out outputs/upstream_mj/gomp_v4_cpu "$@"
  ;;
gpu)
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
  test -f "$ROOT/.deps/mjwarp-3.5-v1/READY"
  exec python -u scripts/ral_upstream_gomp_v4.py --device cuda:0 --worlds 512 --updates 2000 --out outputs/upstream_mj/gomp_v4_gpu "$@"
  ;;
*) echo 'Usage: bash ral_upstream_mj_v4.sh cpu|gpu [options]' >&2;exit 2;;
esac
