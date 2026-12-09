#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" MUJOCO_GL=osmesa
ROOT="$PWD"
export PYTHONPATH="$ROOT/.deps/upstream-mj-v1:$ROOT/.deps/mjwarp-3.5-v1:$ROOT:${PYTHONPATH:-}"
base="${1:-outputs/upstream_mj/gomp_v4_cpu}"
# Latest completed eval, each object: first hard success and first failure, or one fallback.
python - "$base" <<'PY'
import subprocess,sys,os
from pathlib import Path
import numpy as np
base=Path(sys.argv[1]);dirs=sorted(base.glob('eval_[0-9]*'))
if (base/'eval_only').is_dir():dirs.append(base/'eval_only')
if not dirs:raise SystemExit('No saved evaluation found')
for path in sorted(dirs[-1].glob('*/trace.npz')):
    with np.load(path,allow_pickle=False) as z:
        term=z['terminal'];hard=~z['initial_ready'];ids=np.flatnonzero(hard&(term==1))[:1].tolist();ids+=np.flatnonzero(hard&(term!=1))[:1].tolist()
        if not ids:ids=[0]
    for i in ids:
        dest=path.parent/f'world_{i:02d}.mp4'
        cmd=[sys.executable,'scripts/ral_upstream_video.py','--trace',str(path),'--world-id',str(i),'--out',str(dest)]
        rc=subprocess.run(cmd).returncode
        if rc:raise SystemExit('CPU software renderer failed; report/trace are still valid. OSMesa may be absent.')
PY
