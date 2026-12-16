# RAL Isaac project directory policy

## 研究方向与专家评估

当前研究想法和待专家评估的问题见 [想法.md](想法.md)。主线是桌面—夹爪扫掠空间冲突体积建模，以及通过物理推动减少冲突、创造真实可执行抓取机会。

- `scripts/`: source code, keep.
- `assets/gomp_manifest.json`: frozen 66 seen + 20 unseen asset index, keep. It references actual USDs in sibling `../RAL_MuJoCo/data/GOMP_USD/` on the original workstation. Do not replace hashes or asset identities silently.
- `assets/sr5_contract.json`: calibrated SR5 robot contract, keep.
- `assets/references/m3_tuna_known_positive.json`: known successful regression reference, keep; not training data.
- `outputs/`: disposable runs, rendered media, temporary converted URDF/USD, logs and run-local checkpoints. Deleting this directory removes run history and any models/data not promoted elsewhere, but must not remove prerequisites for a fresh run.
- `datasets/` and `checkpoints/`: reserved for explicitly reviewed/promoted data and models; not automatically populated by current pilots. Back up before deleting run outputs.

Other permanent prerequisites on original workstation: sibling RAL_MuJoCo source robot URDF, meshes, GOMP USD assets and GraspNet checkpoint/environment. Check file existence and hashes before starting. No package reinstall is required just to restore the manifest.

To sync from this repository to the existing local worktree, copy scripts and assets (including references) together. Never copy historical outputs as runtime prerequisites. The original historical output manifest remains in Git for evidence; runtime defaults now use assets/gomp_manifest.json.
