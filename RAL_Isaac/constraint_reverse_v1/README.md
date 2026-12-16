# 抓取执行约束反推原理验证 V1

本目录是独立研发分支 v25-constraint-reverse-v1 的第一版原理验证，不修改 V24.2、不修改 PPO，也不把研究对象限定为盒子。

## 1. 本版要验证什么

输入：
- 一个 GOMP Seen 物体及其当前稳定支撑状态；
- 从物体网格采样得到的候选抓取；
- SR5 夹爪的保守指/掌几何代理；
- 当前桌面支撑边界。

算法：
1. 找到当前夹爪接近、抓取和初始抬升扫掠路径中与桌面冲突的候选抓取。
2. 从物体当前支撑多边形提取候选支撑边。
3. 搜索绕支撑边的正/负倾转方向和角度，寻找能够解除抓取执行空间约束的最小运动。
4. 根据目标转动轴、转动方向、物体表面法向和接触力矩，反推机器人应接触物体的部位及水平推动方向。
5. 通过 SR5 实际接触执行推动，不写入物体位姿、不施加外部物体力、不固定物体。
6. 等待物体自然稳定，重新计算原计划抓取的桌面净空。
7. 如果原计划抓取的几何净空得到释放，再调用现有 RGB-D/GraspNet/物理抓取阶段验证最终抓取。

本版核心不是“向某个方向推”，而是“先由抓取受阻条件反推物体运动，再由目标运动反推可产生相应力矩的接触操作”。

这里的首版动作是对物体侧面较高位置施加水平压推，使物体绕当前支撑边产生倾转；不是把物体朝桌沿平移，也不是直接向下压物体顶面。对平底物体，单纯向下压通常只会增加桌面法向力，不能保证产生抬边力矩。

## 2. GOMP 物体范围

官方 manifest 保留 66 个 Seen 和 20 个 Unseen 资产。本版开发只使用 Seen；Unseen 留作后续泛化测试。

首轮采用不同来源/形状的代表物体：
- gomp_seen_001：YCB Cracker Box
- gomp_seen_004：YCB Mustard Bottle
- gomp_seen_009：YCB Wood Block
- gomp_seen_013：GraspFactory 网格物体

它们只是首轮验证样本，不是最终研究对象类别。后续应扩展到全部适用的 GOMP Seen 物体。

## 3. 运行前提

在已验证的 leisaac Isaac Sim / IsaacLab 环境中运行，并确保：
- RAL_Isaac/assets/gomp_manifest.json 中的 GOMP USD 路径和 SHA256 有效；
- RAL_MuJoCo/RobotSR5/source/assembled_portable.urdf 存在；
- RAL_MuJoCo/third_party/graspnet-baseline 和 checkpoint 可用（执行最终 GraspNet 抓取时需要）；
- SR5 合同文件 assets/sr5_contract.json 与当前机械臂一致。

## 4. 先跑纯几何自检

    cd ~/cipan/lemon/tempresults/RAL_Isaac
    python -u constraint_reverse_v1/planner.py

预期输出以 CONSTRAINT_REVERSE_SELF_TEST_PASS 开头。

## 5. 首轮 GOMP 多物体计划生成

    cd ~/cipan/lemon/tempresults/RAL_Isaac
    mkdir -p outputs/constraint_reverse_v1

    for oid in gomp_seen_001 gomp_seen_004 gomp_seen_009 gomp_seen_013; do
      echo "===== PLAN $oid ====="
      python -u constraint_reverse_v1/run_v1.py \
        --object-id "$oid" \
        --out "outputs/constraint_reverse_v1/$oid" \
        --plan-only \
        --seed 73025 \
        --drop-mode so3 \
        --pose-attempts 4 \
        --headless --enable_cameras --device cuda:0 \
        2>&1 | tee "outputs/constraint_reverse_v1/$oid.log"
    done

每个物体独立启动一次 Isaac Sim，避免不同 USD 资产混入同一批次。

## 6. 物理执行

先从计划阶段找到 PLAN_FOUND 的物体。对其中一个物体，用相同 seed 和相同参数执行：

    cd ~/cipan/lemon/tempresults/RAL_Isaac
    mkdir -p outputs/constraint_reverse_v1

    python -u constraint_reverse_v1/run_v1.py \
      --object-id gomp_seen_001 \
      --out outputs/constraint_reverse_v1/gomp_seen_001_execute \
      --execute \
      --seed 73025 \
      --drop-mode so3 \
      --pose-attempts 4 \
      --headless --enable_cameras --device cuda:0 \
      2>&1 | tee outputs/constraint_reverse_v1/gomp_seen_001_execute.log

如果先只想验证物理推动、稳定和净空变化，不运行最终 GraspNet 抓取，可增加 --skip-final-grasp。

## 7. 关键输出

每个物体目录中：
- mesh_grasp_inventory.json：网格采样及候选抓取数量。
- pose_attempts.json：不同初始姿态的稳定结果和规划结果。
- reverse_plan.json：受阻抓取、支撑边、目标倾转、接触点、推动方向和幅度。
- push_tracking.json：SR5 各阶段轨迹跟踪。
- interaction_summary.json：推动前后物体位姿、实际位移/旋转、接触力和稳定状态。
- summary.json：复用现有 GraspNet 物理抓取阶段的结果（若执行了最终抓取）。
- reverse_summary.json：整条实验的汇总。

重点看：
- initial_clearance_m
- tilt_angle_deg
- predicted_clearance_m
- push_direction_world
- stroke_m
- interaction_summary.json 中的 rotation_rad、settled
- planned_grasp_clearance_after_m
- 最终 physical_success

## 8. 本版的边界，不能过度解读

1. 当前抓取候选由 USD 网格采样和 antipodal 几何方法生成，属于原理验证用的特权几何输入；不是最终部署感知方案。
2. 夹爪使用已有 SR5 指/掌盒体代理，净空是扫掠路径的保守几何检查，不是完整夹爪/机械臂 mesh 碰撞证明。
3. 接触位置由网格表面法向和目标支撑边转矩反推；实际能否接触、能否产生目标运动，必须以 PhysX 实测为准。
4. 最终 GraspNet 会在推动后重新观察并生成候选，未必与反推阶段的 mesh-antipodal 候选相同。因此必须同时报告“原计划抓取净空是否释放”和“推动后 GraspNet 是否物理抓取成功”，不能把两者混为同一标签。
5. 本版不训练 PPO、不生成正式训练标签、不声称已经证明 ungraspability，也不作为正式论文结果。

只有首轮计划生成、物理推动、稳定性和最终抓取证据都检查通过后，才扩展到完整 Seen 集合及公平 baseline。
