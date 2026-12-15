# RAL Stage 1 — Conflict-driven geometric audit v1

目的：在 GOMP 原始物体上验证桌面冲突监督能否成立。当前不是 PPO，不修改 SR5 控制器，也不生成演示轨迹或人工目标姿态。

## 运行（现有 RAL_Isaac 根目录）

复用 assets/gomp_manifest.json、scripts/ral_object_gallery.py、原始 GOMP USD 和已有 Isaac/CUDA Python 环境。需要 numpy、torch、scipy、trimesh、Pillow、pxr，matplotlib 可选。无需重装 CUDA/PyTorch/Isaac Sim。若 Python 无 pxr，请使用现有 Isaac Lab 的 isaaclab.sh -p 或 Isaac Sim 的 python.sh（按本机路径）。源 USD SHA256 必须与 manifest 一致，不得修改 hash 绕过检查。读取 composed USD visual mesh，应用原始外部 scale，不重复缩放。

```bash
cd ~/cipan/lemon/RAL_Isaac
python conflict_audit_v1/ral_conflict_audit.py --selftest --device cuda:0
mkdir -p outputs
set -o pipefail
python -u conflict_audit_v1/ral_conflict_audit.py \
  --asset-root ../RAL_MuJoCo/data/GOMP_USD \
  --ids gomp_seen_001 gomp_seen_002 gomp_seen_005 gomp_seen_011 \
  --rays 512 --rolls 12 --grasps 64 --directions 2048 --sweep-samples 256 \
  --gripper-json conflict_audit_v1/gripper_proxy.json \
  --device cuda:0 --out outputs/conflict_smoke_v1 2>&1 | tee outputs/conflict_smoke_v1.log
```

确认四物体结果及夹爪尺寸后，再运行全部 Seen：

```bash
python -u conflict_audit_v1/ral_conflict_audit.py \
  --asset-root ../RAL_MuJoCo/data/GOMP_USD --split seen \
  --rays 1024 --rolls 16 --grasps 128 --directions 4096 --sweep-samples 256 \
  --gripper-json conflict_audit_v1/gripper_proxy.json \
  --device cuda:0 --out outputs/conflict_seen_v1 2>&1 | tee outputs/conflict_seen_v1.log
```

使用新的 --out 目录重跑，不覆盖已有结果。Unseen 只作方案固定后的独立评价。

## 原理与限制

独立生成候选：面积加权表面采样、向内法向射线求交、开度及对向法向检查、绕闭合轴采样、去重、三角形/盒体 SAT 检查整个接近和预接触闭合扫掠空间。封闭 mesh 额外检查盒体是否位于物体内部；非封闭 mesh 的内部检查不完整。几何接触不等于力封闭或抓取成功；有限搜索不能证明不可抓。

TCP +z 为接近轴、x 为闭合轴。五个扫掠 AABB 描述当前近似模型。80 mm 开度和部分手指包络参考原 SR5 工程，手掌尺寸、接近距离及其他参数待真实 URDF/碰撞几何核实。calibrated=false 是有意设置。未建模机械臂全身、真实闭合变形或抬升。不要通过调整尺寸改善实验结果。

n 为物体局部向上的桌面法向，h=min(n·object_vertex)，D_i=h-min(n·sweep_vertex)。此为当前代理模型的精确最大侵入指标；C=max(0,min_i D_i+clearance)。另计算采样平均侵入深度，不是体积。凸包面方向不是经过验证的稳定状态。球面均匀方向不是物理状态分布。nearest_vertical_approach_deg 只是接近轴的角度诊断，不是 GOMP 实际 bbox 距离奖励。

## 输出

- run_config.json：配置、GPU、manifest hash
- summary.csv / summary.json：各物体候选数、球面/凸包方向净空比例、候选数量前缀覆盖率、512 同物体环境的奖励计算耗时（非物理仿真吞吐量）
- <object_id>/meta.json：源资产及网格、候选搜索统计
- <object_id>/directions.csv：各方向冲突、候选索引、净空候选数
- <object_id>/conflict.png：球面冲突图（matplotlib 可用时）
- <object_id>/cache.npz：局部抓取 TCP、开度、扫掠及终点顶点、采样点、支撑顶点及各候选冲突值

GEOMETRY_ONLY 不等同于物理成功。NO_CANDIDATES_UNKNOWN 不是不可抓。ERROR 单独记录。应先回传四物体结果、日志及真实夹爪尺寸，再验证独立稳定放置与 SR5 实际抓取。不能仅凭本结果宣称优于 GOMP。

## 测试状态

原版本已做 CPU 数值自检及合成 mesh 软件测试；合成物体不进入研究数据集。真实 USD、CUDA、SR5 物理抓取及 PPO 尚待验证。
