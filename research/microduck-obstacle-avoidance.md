# Microduck Obstacle Avoidance：后续复现候选

登记：2026-11-28。状态：**用户指定的后续候选，尚未启动复现**。
本次仅阅读原文、核验源码入口并登记任务，没有安装依赖、下载模型或启动训练。

## 来源与已核验入口

- [原文：Microduck Obstacle Avoidance: A Sim2Real Workflow with Isaac Lab and Newton](https://huggingface.co/blog/nvidia/microduck-obstacle-avoidance)，发布于2026-11-24；实操教程。
- [Isaac Lab 的 exp/microduck 分支](https://github.com/isaac-sim/IsaacLab/tree/exp/microduck)。
- [任务配置 obstacle_avoidance_env_cfg.py](https://github.com/isaac-sim/IsaacLab/blob/exp/microduck/source/isaaclab_tasks/isaaclab_tasks/contrib/microduck_obstacle/obstacle_avoidance_env_cfg.py)。
- [感知实现 sensors.py](https://github.com/isaac-sim/IsaacLab/blob/exp/microduck/source/isaaclab_tasks/isaaclab_tasks/contrib/microduck_obstacle/sensors.py)。
- [MDP 模块](https://github.com/isaac-sim/IsaacLab/tree/exp/microduck/source/isaaclab_tasks/isaaclab_tasks/contrib/microduck_obstacle/mdp)。
- [部署说明](https://github.com/isaac-sim/IsaacLab/blob/exp/microduck/scripts/deploy/microduck_tof_nav/README.md)。

以上是本次查阅的入口，分支仍可能变化；正式复现时需要固定 commit 与资产版本。

## 方法摘要

原文采用 Isaac Lab/Newton：冻结已有行走策略，另用 PPO 训练避障控制器，
修正前进、横移和转向速度。Actor 使用 ToF 历史与机器人可获得的状态，
Critic 使用额外仿真信息；训练随机化障碍布局。感知为8×8、15Hz 的 ToF，
不是当前项目的3DGS深度输入。
来源：[教程](https://huggingface.co/blog/nvidia/microduck-obstacle-avoidance)。

部署端还包含限速、近障碍刹车与数据过期停车，倒退会绕过避障。
复现时须单独报告学习策略与外部保护的效果，不能据此宣称全方向纯学习安全。
来源：[部署 README](https://github.com/isaac-sim/IsaacLab/blob/exp/microduck/scripts/deploy/microduck_tof_nav/README.md)。

## 与当前项目的关系（后续研究判断）

可作为“感知与实际运动状态 → 学习式速度修正 → 冻结行走策略”的相关工作与强基线。
重点比较它如何使用运动状态、产生多轴速度修正、处理布局变化，以及联合评价
运动进度和接触安全。该架构已有公开实现，不能直接作为本项目的独有贡献。

原栈复现与迁移到 mjlab/G1/3DGS 是两个独立步骤。现有 G1 checkpoint 的
实际速度响应仍需要验证；不假定换机器人、传感器或仿真器后权重可直接迁移。
本条目不替代当前速度响应验证，也不自动重开已收口的 P7/P8 工作。

## 后续复现清单

- [ ] 固定源码 commit、依赖、walking checkpoint 哈希、资产版本及许可证。
- [ ] 在独立环境复现原始任务 `IsaacContrib-ObstacleAvoidance-Flat-MicroDuck`，
  不改动当前 mjlab/MuJoCo 环境；先验证冻结 walking policy 的速度响应。
- [ ] 梳理 Actor/Critic 输入、动作映射、奖励、终止与布局采样，区分可观测量和特权信息。
- [ ] 做小规模资源探针，再确定并行规模、训练预算和随机种子；作者资源配置不视为本机保证。
- [ ] 原栈复现后冻结评估：留出布局/种子，联合报告碰撞、跌倒、进度、速度跟踪与干预。
- [ ] 对比策略原始输出和部署保护后的结果；单列方向覆盖、后退和感知盲区。
- [ ] 再评估移植到 mjlab/G1/3DGS 的接口、训练目标与迁移指标，分别记录方法复用和权重迁移。

交付物：版本与资源清单、算法/接口对照、原始实验记录、复现偏差及迁移评估报告。
当前没有复现成功率、性能或迁移结论。
