#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
ROOT="$PWD"
export PYTHONPATH="$ROOT/.deps/upstream-mj-v1:$ROOT/.deps/mjwarp-3.5-v1:$ROOT:${PYTHONPATH:-}"
exec python -u scripts/ral_upstream_cpu_eval.py "$@"
