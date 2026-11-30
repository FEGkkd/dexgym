# S0-5 V1 联合续训与 16 步想象

## 授权与资格

项目用户授权从 `wm_1101_review.pt` 恢复本次 4096 环境、累计 8,000 轮的仿真实验。C0 的正式资格保留原判定。C1–C3 的精度、World Model 指标和 Validation 结果持续作为诊断证据。World Model、Actor 和 Critic 从第 1102 轮起持续更新。关节限位、J6/J7 耦合、速度、力矩、接触与非有限反馈处理沿用签名仿真约束。

| 阶段 | 完成轮次 | 训练侧重点 |
|---|---|---|
| C0 | 1–1101 | 已完成 World Model 预训练 |
| C1 | 1102–2000 | 静态精度与保持 |
| C2 | 2001–5000 | 动态跟踪 |
| C3 | 5001–8000 | 混合运动与鲁棒性 |

继续使用候选轨迹库、2540 维因果观测、54 维动作、±8°/±5° 残差、50 Hz/500 Hz 控制和物理频率，以及 3 mm 采样仿真穿透容差。使用原有直接人体几何和 Motion Continuability Reward。Validation 仅执行实际物理评估。

## 实际恢复

原检查点 `wm_1101_review.pt` 的 SHA-256 为 `6bc979b4e520cad8310e69ace20967c1e8db0358139539a9f1be855a95a9a677`。恢复模型、优化器、归一化与随机数状态，按现有引擎语义用新物理采样回填 Replay。此次回填计入实际物理转移。授权下的仿真接触切换仅接受这份已核验的旧检查点。名义轨迹库、模型、Servo 和留出母源身份经过一致性核验。

8 步联合恢复由 Ubuntu RTX 5090 进程 `2843060` 执行。在第 1102 轮，World Model、Actor、Critic 分别完成 3、1、12 次新优化器更新，梯度范数有限，并保存了 `model_1102.pt`。[首轮实际回执](../campaign/evidence/v1-joint-continuation/train-v1-joint-3mm/joint_update_1102.json)

## 更改 Actor 想象步数

用户补充授权将 Actor 的想象长度从 8 改为 16 步，对应 50 Hz 下 320 ms 想象跨度。由独立监督进程等待 `model_1500.pt` 的原子发布，然后结束旧进程并用同一检查点恢复。8 步阶段的已完成轮次、计数和检查点保留在原始 8,000 轮进度内。World Model 的训练窗口继续为 8，采样、优化与奖励配置经过等值对照。16 步阶段用同一仿真命令准入规则处理想象前向动作，准入动作使用投影的局部导数，拒绝动作在该步得到与物理 HOLD 一致的零跟踪回报。

后续每 500 轮保留检查点，每 1000 轮在冻结 Validation 上完成 B0、B54 及动作消融的配对实际 MuJoCo 回放。另用独立的 Train 留出起点记录 1/4/8/16 步闭环预测和回报偏差，留出结果不反向写入训练。腕速度滞后采用相同连续计分域做时间诊断，空间精度使用原采样时间轴。最终资格以实际 MuJoCo 闭环结果为准。

Ubuntu 训练日志为原实验目录下的 `joint-training.log`，运行目录为 `train-v1-joint-3mm/`。从后续检查点恢复时，向启动脚本传入实验根目录、绝对检查点路径和 `16`。[启动脚本](../campaign/evidence/v1-joint-continuation/launch-joint-continuation.sh) · [切换监督脚本](../campaign/evidence/v1-joint-continuation/switch-at-1500.py)

该授权仅适用于仿真实验。

## 16 步续训实测

2026 年 11 月 30 日 12:05（北京时间），旧进程写完 `model_1500.pt` 后退出。新进程 `2850413` 从同一状态恢复，首轮得到 `model_1501.pt`。World Model、Actor 和 Critic 分别新增 3、1、12 次优化器更新，两份检查点的网络权重对照确认三者均发生参数变化。12:08 核验时，RTX 5090 上的新进程正在执行第 1517 轮，占用 10,026 MiB，累计优化器更新分别为 4,548、415、4,980。仍使用 4,096 个实际 Warp 环境和第 8,000 轮上限。[交接回执](../campaign/evidence/v1-joint-continuation/joint-horizon-16-handoff.json) · [实测复核](../campaign/evidence/v1-joint-continuation/joint-horizon-16-verified.json) · [第 1501 轮回执](../campaign/evidence/v1-joint-continuation/train-v1-joint-3mm/joint_update_1501.json) · [生效配置](../campaign/evidence/v1-joint-continuation/train-v1-joint-3mm/resolved_config.json)

本次复核确认训练已开始。完整 Validation 及第一版策略结论将在对应检查点实际评估后更新。
