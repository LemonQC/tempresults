#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl
ROOT="$PWD"; AUX="$ROOT/.deps/upstream-mj-v1"; DEP="$ROOT/.deps/mjwarp-3.5-v1"
export PYTHONPATH="$AUX:$DEP:$ROOT:${PYTHONPATH:-}"
cmd=${1:?usage: bash ral_upstream_mj.sh deps|assets|check|gomp|video|test}; shift
case "$cmd" in
 deps)
  mkdir -p "$AUX"
  # Do not replace current torch/numpy/CUDA. RSL 3.0.1 declares torch>=2.6; this is a compatibility attempt with existing 2.5.1.
  python -m pip install --target "$AUX" --no-deps --timeout 120 --retries 5 'rsl-rl-lib==3.0.1' 'tensordict==0.7.2' 'gitpython' 'gitdb' 'smmap' 'omegaconf==2.3.0' 'antlr4-python3-runtime==4.9.3' 'einops' 'transformers==4.46.3' 'huggingface-hub==0.26.2' 'tokenizers==0.20.3' 'safetensors' 'pyyaml' 'orjson' 'cloudpickle' 'packaging' 'filelock' 'regex' 'tqdm' 'onnx==1.17.0' 'protobuf' 'termcolor' 'pyvers'
  ;;
 assets)
  mkdir -p third_party/CORN_weights
  test -d third_party/GOMP/.git || git clone https://github.com/Colmar-zlicheng/GOMP.git third_party/GOMP
  test -d third_party/CORN/.git || git clone https://github.com/iMSquared/corn.git third_party/CORN
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  python - <<'PY'
from huggingface_hub import hf_hub_download
print(hf_hub_download('imm-unicorn/corn-public','512-32-balanced-SAM-wd-5e-05-920',local_dir='third_party/CORN_weights'))
PY
  ;;
 check)
  test -f "$DEP/READY"
  exec python -u scripts/ral_upstream_check.py "$@"
  ;;
 gomp)
  test -f "$DEP/READY"
  exec python -u scripts/ral_upstream_gomp.py "$@"
  ;;
 video) export PYTHONPATH="$ROOT"; exec python -u scripts/ral_upstream_video.py "$@";;
 test) exec python -u scripts/ral_upstream_test.py;;
 *) echo "Unknown stage: $cmd";exit 2;;
esac
