# 论文图表数据与复核说明

本目录保存 [论文](../paper.md) 中 13 张图所用的 24 份来源文件。
其中 17 份是仓库原始记录的逐字节副本，保留原有的 `requirements/` 路径。
另 7 份来自 MuJoCo Warp [Issue #1934](https://github.com/google-deepmind/mujoco_warp/issues/1934)。
图表由 [绘图脚本](plot_figures.py) 从这里的文件生成，输出到 [image](../image/)。

## 按图号核对

下表中文件路径相对于本目录。图 1–11 属于正文，图 A1、A2 属于附录 A。
报告中已有的均值和标准差按原值绘制。逐帧或逐步记录可直接重新统计。

| 图号与图片 | 数据来源 | 核对方法 |
| --- | --- | --- |
| [图 1](../image/depth-validity.png) | [深度](requirements/validation/p6-validity/reset-depth.png)、[掩码](requirements/validation/p6-validity/reset-validity.png)、[说明](requirements/validation/p6-validity-2026-10-31.md) | 两张 64×48 初始图按原始灰度并排放大。 |
| [图 2](../image/rollout-depth-coverage.png) | [逐帧统计](requirements/validation/p6-rollout/frames.json)、[运行记录](requirements/validation/p6-rollout/report.json)、[实验说明](requirements/validation/p6-rollout-isolation-2026-10-31.md) | 对每个环境的 120 帧分别求缺失、远端、量程内占比的均值。原始记录是逐帧像素比例。 |
| [图 3](../image/splat-budget.png) | [高斯预算报告](requirements/validation/p10-splat-budgets-2026-11-25.md) | 读取 8 组的高斯数量、有效深度比例和整环境吞吐中位数。 |
| [图 4](../image/support-surfaces.png) | [支撑面报告](requirements/validation/p8-horizontal-surfaces-2026-11-24.md) | 中心区域取表格中的相邻高度差 P95，全场景取表格后正文的 P95。单位为 mm。 |
| [图 5](../image/collision-comparison.png) | [碰撞替换报告](requirements/mjlab-3dgs-p10-benchmarks.md) | 几何体数量取物理探针表，控制吞吐和关键点误差取 CUDA 表中三次运行的均值与标准差。 |
| [图 6](../image/rule-clearance.png) | [Apartment 轨迹](requirements/validation/safe-velocity-depth-contact-2026-11-17/apartment-continuous-hold-matrix.json)、[Studio 轨迹](requirements/validation/safe-velocity-depth-contact-2026-11-17/studio-continuous-hold-matrix.json)、[协议](requirements/validation/safe-velocity-depth-contact-2026-11-17/README.md) | 36 次运行共 12,075 行记录。逐条轨迹取 `front_clearance_m` 最小值，和报告中的最小净空核对。按 `summary.accepted` 着色。 |
| [图 7](../image/rule-stop-trace.png) | [Apartment 轨迹](requirements/validation/safe-velocity-depth-contact-2026-11-17/apartment-continuous-hold-matrix.json) | 选择 `left_open`、种子 1 的 158 行记录，横轴为 `sim_time_s`。绘制三种速度的前向分量和前向净空，阴影取末尾连续静止时长。 |
| [图 8](../image/executor-response.png) | [支撑面与指令响应报告](requirements/validation/locomotion-support-comparison-2026-11-28.md) | 恒定指令表中四组前向速度，取最后 1 s 的平均响应。虚线为理想跟踪参考。 |
| [图 9](../image/risk-ablation.png) | [风险预测消融报告](requirements/validation/execution-risk-input-ablations-result-2026-11-29.md) | 取选中模型的验证集风险 NLL 和候选前向跟踪 MAE 预测误差。 |
| [图 10](../image/student-final-second.png) | [Student 闭环报告](requirements/validation/depth-vision-joint-stage1-2026-11-30.md) | 使用三个障碍条件下末尾 1 s 的平均下发和实测速度。 |
| [图 11](../image/tracking-progress.png) | [Student](requirements/validation/depth-vision-joint-stage1-2026-11-30.md)、[PPO 100 次更新](requirements/validation/depth-vision-command-pilot-2026-11-30.md)、[PPO 300 次更新](requirements/validation/depth-vision-command-diagnostic-2026-11-30.md) | 使用四种条件的前向跟踪 MAE。位移保留率为各方法空旷场景净位移除以参考位移 4.43983 m。 |
| [图 A1](../image/depth-threshold-views.png) | [RGB](issue-1934/0.png)、[0.005](issue-1934/1.png)、[0.05](issue-1934/2.png)、[0.1](issue-1934/3.png)、[0.25](issue-1934/4.png)、[0.5](issue-1934/5.png) | 6 张原始 PNG 按公开实验中的顺序排列。编号与 [Issue 正文](issue-1934/issue.md) 的附件顺序对应。 |
| [图 A2](../image/depth-threshold-missing.png) | [Issue 正文](issue-1934/issue.md) | 从原始表格读取 5 个阈值下的初始帧、采样均值和最大缺失率。 |

## 数据边界

图 6 和图 7 有逐步轨迹。图 2 有逐帧统计。图 1 和图 A1 有原始图像。
图 3–5、图 8–11 和图 A2 使用归档报告或公开实验中的汇总结果。
当前工作区缺少报告所引用的 `artifacts/` 和 `logs/`，因此这些汇总图只能复核到报告层级。
尤其是 Student 和 PPO 的逐步速度曲线以及阈值实验的逐帧原始深度数组，仍需从实验机器补齐。

本地文件来自 mjlab 提交 `48d6549`。Issue 正文由 [GitHub API](https://api.github.com/repos/google-deepmind/mujoco_warp/issues/1934)
的 `body` 字段保存，六张原图按正文中的附件地址直接保存。
保存后的 [SHA-256 清单](SHA256SUMS) 覆盖源文件、绘图脚本和 13 张成图。

## 核验与复现

在 mjlab 仓库根目录运行。绘图会覆盖 `research/image/` 下同名成图。

```bash
sha256sum -c research/data/SHA256SUMS
uv run --no-sync python research/data/plot_figures.py
sha256sum -c research/data/SHA256SUMS
```

复现环境使用 Python 3.13、NumPy 2.5.1、Matplotlib 3.10.8、Pillow 12.3.0、
fontTools 4.61.1 和系统字体 Noto Sans CJK SC，通过 `fc-match` 定位字体。
不同字体或渲染库版本可能改变图片字节。原始数据的校验值可独立核对。
