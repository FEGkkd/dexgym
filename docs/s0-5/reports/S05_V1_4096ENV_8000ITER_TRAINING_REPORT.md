# S0-5 V1 · 4096 环境与 8000 轮仿真实验

**C0 写入中。** 实验名为 `S05-V1-B54-Generalist-4096Env-8000Iter`。正式任务在 Ubuntu 上已经开始物理采样。首个 Checkpoint 为 `model_0.pt`，代表初始化权重。当前没有可用于声明 B54 优于 B0 的正式评估结果。

[实验设计与授权范围](../dcr/DCR-013_candidate_simulation_training.md) · [启动前机器证据](../campaign/evidence/v1-4096-preflight/formal-preflight-receipt.json) · [独立审查](S05_V1_4096ENV_PREFLIGHT_INDEPENDENT_REVIEW.md)

## 数据和模型

| 项目 | 已核验结果 |
|---|---:|
| 录制母源／原始计划拍 | 32／116,613 |
| 候选可用总拍数 | 93,619 |
| Train／Validation 可用拍 | 68,935／24,684 |
| Train／Validation 原五帧证据 | 63,057／23,300 |
| Train 拟合／World Model 留出 | 22 母源／2 母源 |
| World Model 留出拍数／五帧证据 | 7,249／6,227 |
| 名义静态间隙／实际积分态间隙 | ≥0 mm／>−1 mm |
| 控制频率／积分频率 | 50 Hz／500 Hz |

原始 Overlay SHA-256 为 `7e1e66f49cc959aa354ee28dff1fe51afb144ebcdcb5bb464bdf252290687e3b`。一次性构建并核验共享 Frame Catalog，分别登记 Train 和 Validation。轨迹目录用 mmap 加载并保留一个共享索引。数据中实际执行或来源不连续的位置断开 episode，名义速度只用合法的前一拍重算。运行时不使用离线的历史实际反馈替代当前积分状态。[Train Manifest](../campaign/evidence/v1-4096-preflight/frame-catalog/train/manifest.json) · [Validation Manifest](../campaign/evidence/v1-4096-preflight/frame-catalog/validation/manifest.json)

训练模型 XML 的 SHA-256 为 `939b3651e2426e596eed482e70a68c2382720df1fd55b124aa5f0893b640e92d`。模型及 Servo 身份为 `2a61a720dbf83c3094805830922dc9f95c93c678d8c84ad82d8d9d61492f6b4a`。RTX 5090、CUDA 0、本次实验复用已经验证的 MuJoCo Warp 运行环境。关节硬限、速度和执行器约束在每个子步检查。每个模型几何姿态以相同签名资产查询，Warp 全程开启接触动力学。

## 实际预检

| 并行环境 | 实际完成控制拍 | 实际物理子步 | 测量时间 |
|---:|---:|---:|---:|
| 64 | 256 | 2,560 | 1.414 s |
| 256 | 1,024 | 10,240 | 1.315 s |
| 1,024 | 4,096 | 40,960 | 2.195 s |
| 2,048 | 8,192 | 81,920 | 3.091 s |
| 4,096 | 16,384 | 163,840 | 5.066 s |

CPU 用真实候选片段跑完了 48 拍和 480 个子步。32 拍 CPU/Warp 配对中，最大关节位置差为 0.000376 rad，最大关节速度差为 0.008833 rad/s，最大指尖差为 0.054 mm。下发目标逐元素相同，B0 屏蔽动作与 B54 显式零动作在 CPU 上逐元素相同。预检首次 GPU 运行在 CUDA 初始化前读取显存统计而停止，随后修复顺序。首次优化器探测发现输入浮点精度与网络不匹配，随后显式规范浮点数组。独立配对工具首次错误地将位置和速度共用同一数值阈值，保留原失败记录。复核使用冻结设计已有的分单位容差，并另查观测、指尖几何和清晰的物理状态。[CPU 物理回放](../campaign/evidence/v1-4096-preflight/exact-cpu.json) · [首次配对](../campaign/evidence/v1-4096-preflight/exact-parity.json) · [复核配对](../campaign/evidence/v1-4096-preflight/exact-parity-final.json)

隔离的 4096 环境参数更新预检实际记录 49,152 个物理转移。World Model、Actor 和 Critic 分别完成 1、1 和 12 次非零梯度更新。Replay 实际分配约 6.33 GiB，PyTorch 峰值约 7.22 GiB，测量结束时 CUDA 剩余约 21.02 GiB。54 轴都有实际正、负方向响应，动作协方差有效秩为 54。Checkpoint 重新加载后的 Actor 在同一观测上逐元素一致。参数更新预检权重和正式实验由不同运行目录保存。[实际优化器证据](../campaign/evidence/v1-4096-preflight/probe-opt-4096-final/optimizer_probe.json)

## 训练执行与可复现入口

运行目录为 `/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/S05-V1-B54-Generalist-4096Env-8000Iter/train-v1`。启动 PID 为 `2692498`，实际日志为父目录的 `training.log`。启动后核验到 30 个控制批次、1,228,663 个实际物理子步和 119,783 个完整有效转移。该快照处于迭代 1 的采样预热。后续轮次、损失、Checkpoint 和实际评估以持续落盘的记录为准。[启动命令](../campaign/evidence/v1-4096-preflight/launch-training.sh) · [只读本机进度](http://127.0.0.1:18654/v1)

C0 先学习实际 Servo 与 54 轴物理响应。保留 Train 专用独立留出测试，审查达到要求前门禁阻止正式 Actor 更新。C1 静态、C2 动态、C3 混合共用一套 B54。周期性 Validation 以相同起点、模型、时序和安全约束比较 B0、B54 及两种动作掩码。评价记录实际执行、缺失几何和失败分母。继续以独立硬件资格限制真实机器人使用。
