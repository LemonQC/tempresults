import json
import pickle
import traceback
from pathlib import Path

import numpy as np

try:
    import torch
except ImportError:
    torch = None

CACHE_DIR = (
    Path.home()
    / "cipan/lemon/GOMP_official_cache/assets/grasp_cache"
)

def inspect(obj, name="root", depth=0):
    indent = "    " * depth

    print(
        f"{indent}{name}: "
        f"type={type(obj).__module__}.{type(obj).__name__}"
    )

    if torch is not None and torch.is_tensor(obj):
        print(f"{indent}  shape={tuple(obj.shape)}")
        print(f"{indent}  dtype={obj.dtype}")
        print(f"{indent}  device={obj.device}")
        inspect(
            obj.detach().cpu().numpy(),
            "numpy", depth + 1
        )
        return

    if isinstance(obj, np.ndarray):
        print(f"{indent}  shape={obj.shape}")
        print(f"{indent}  dtype={obj.dtype}")

        if obj.size and np.issubdtype(
            obj.dtype, np.number
        ):
            valid = obj[np.isfinite(obj)]
            print(f"{indent}  finite={valid.size}/{obj.size}")

            if valid.size:
                print(f"{indent}  min={valid.min()}")
                print(f"{indent}  max={valid.max()}")
                print(f"{indent}  mean={valid.mean()}")

            print(
                f"{indent}  sample="
                f"{obj.reshape(-1)[:32]}"
            )

            if obj.ndim >= 2:
                print(f"{indent}  first_entry=")
                print(obj.reshape(-1, obj.shape[-1])[:4])

        return

    if depth >= 5:
        return

    if isinstance(obj, dict):
        print(f"{indent}  len={len(obj)}")
        print(f"{indent}  keys={list(obj.keys())[:30]}")

        for k, v in list(obj.items())[:5]:
            inspect(v, repr(k), depth + 1)

    elif isinstance(obj, (list, tuple)):
        print(f"{indent}  len={len(obj)}")

        for i, v in enumerate(obj[:2]):
            inspect(v, f"[{i}]", depth + 1)

    else:
        print(f"{indent}  value={str(obj)[:200]}")


print("CACHE DIR:", CACHE_DIR)

files = sorted(
    p for p in CACHE_DIR.iterdir()
    if p.suffix in (".json", ".pkl")
)

print("NUMBER OF FILES:", len(files))

for path in files:
    print("\n" + "=" * 80)
    print("FILE:", path.name)
    print("SIZE:", path.stat().st_size, "bytes")
    print("=" * 80)

    try:
        if path.suffix == ".json":
            with path.open("r") as f:
                data = json.load(f)
        else:
            # Only load trusted official pickle files.
            with path.open("rb") as f:
                data = pickle.load(f)

        inspect(data)

    except Exception:
        traceback.print_exc()

print("\nFINISHED")
