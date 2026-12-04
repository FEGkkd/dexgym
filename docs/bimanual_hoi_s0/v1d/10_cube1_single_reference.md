# V1-D Cube1 单轨迹跟踪

Cube1 版本沿用 V1-D 单轨迹 PPO 跟踪。对象资产是已有 V1-A Cube1，尺寸 50 × 50 × 100 mm、名义质量 69.73 g。场景有双浮动 Wuji 2.2 手和一个自由动态长方体。使用 V1-A 的无地面场景、2 ms 物理子步和 20 ms 控制周期。

## 参考数据

选定轨迹库 `manifest.json` 中的 `1085186d/000165_000543`，共有 641 个 50 Hz 状态和 640 个控制区间，时长 12.8 秒。加载时检查两份 NPZ 的 SHA-256、手顺序、相对及绝对时间戳、原始帧对应关系，以及 40 个命名关节与仿真模型的双射。机器人文件提供双手位置、双腕和方块位姿。配对的人体文件用于验证数据对齐及方块位姿来源。

机器人文件中的腕位姿驱动源场景的外层安装座。用源便携场景 XML 中的固定安装座到掌腕变换得到 DexGym 腕位姿，并用源数据十个指尖验证实际 MuJoCo FK。方块位置和旋转使用源世界轨迹，四元数转换到 XYZW 后统一符号。关节速度、腕部 twist 和方块 twist 由 50 Hz 序列计算。21 点机器人跟踪参考由现有 Cube1 模型 FK 生成。世界 Z 与源参考一致，物理重力方向属于仿真候选设定，源数据没有实测重力标定。

## 任务与验收

- 757D 观测和 52D 残差动作。52D 包含 40 个手指残差和双腕各 6 个残差。网络为 512/512/256，跟踪奖励物体 65%、手部 35%，沿用既有动作正则。正式课程规格沿用每 300 轮加 0.25g，1,200 轮结束到标准重力。正式物理评估用 1g。
- 采样合法初态前，按真实模型检查命名关节、参考穿透和第一控制步。在标准重力下分别对 Native 与 Warp 资格筛查后取交集。回放中的物体为自由动力学状态，只在初始化和回合 reset 写入位姿及速度。
- 小批量验收用种子 49、128 环境、64 步 rollout，先做 12 次 PPO 更新。前五轮依次覆盖五个重力水平，用于冒烟验证切换。如果这批还没有完成 1g 一秒窗口，继承 checkpoint 的优化器与归一化，在 1g 续训到第 100 轮评估，预算上限 200 轮。验收要求样本数准确、Actor 和 Critic 有更新、零溢出与数值故障，并从六个共享合法初态做 1g 一秒零残差和策略回放。另记录从第 0 帧开始的完整轨迹回放，用于查看长程误差。
- 规模计时只执行一次正式 PPO 更新，4,096 × 64 产生 262,144 个控制转换。计时重力 0.50g，对应遥控器任务暂停时的重力。记录同一更新的采样、梯度更新和整个入口耗时，另外预热四个控制周期。Cube1 容量为 128 接触名额和 512 约束行每世界，分别核对已用峰值和溢出。计时作为当前容量、资产和初期策略负载下的实测。

```bash
bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.cube1_tracking \
  --library /home/ubuntu/hoi_ws/hoi_mocap/outputs/reference_trajectory_library \
  --output artifacts/bimanual_hoi_s0/cube1_1085186d_pilot
```

输出包括 `task_definition.json`、`reference_audit.json`、`rsi_qualification.json`、`small_acceptance.json`、`native_replay.json`、真实回放 NPZ、训练 JSONL、GPU 采样、checkpoint 和 `benchmark_4096.json`。

## 2026-12-04 实测

- Native 与 Warp 都通过 640 个可起步状态的 RSI 检查。源指尖 FK 偏差最大 0.000058 mm。采用固定腕座外参后，参考帧的 Native 手物最大穿透为 0.953 mm。
- 128 环境的 100 轮训练共 819,200 个控制转换，数值故障与缓冲溢出均为 0。标准重力下策略完整执行 4/6 个一秒窗口，精度门槛通过 0/6。第 0 帧起点执行时间由零残差 0.32 秒增加到 2.92 秒，最终因姿态误差终止。
- RTX 5090、4,096 环境、0.50g，预热后单次 PPO 更新为 5.342 秒，包含 5.003 秒采样和 0.331 秒优化。单世界峰值约束为 57/512。同期遥控器 0.50g 的第 605–625 轮中位数为 18.128 秒。两次运行使用相同世界数、rollout 和子步频率，策略状态及碰撞缓冲配置不同。

### 接触统计优化

Cube1 CUDA 训练在 GPU 上直接归约有效接触的峰值力、总力、穿透和故障标记。MuJoCo 生成接触和计算力的接口保持原样，沿用 128 接触名额及 512 约束行的容量。接触统计仍用于物理健康和诊断。

4,096 环境、0.50g、64 步 rollout、相同种子的独立 PPO 单轮前后各测三次，更新中位数由 5.251 秒降至 4.305 秒，节省 18.0%。CUDA 分段计时中，接触统计由每个控制步 15.39 ms 降至 0.53 ms，10 个物理子步仍约 44.5 ms。对 854,648 行实际接触逐子步比较，穿透、接触掩码及故障标记一致，总接触力最大差值为 1.91 × 10⁻⁶ N。

### 物体奖励小规模对照

`cube1_reward_ab` 从头训练乘积和加权和各一组。两组各用种子 49、128 环境、64 步 rollout、100 轮共 819,200 个样本。训练沿用小批量验收的重力过程，前 12 轮覆盖五档重力，之后均在 1g 续训到 100 轮。加权和把位置、姿态、线速度和角速度的原指数子项按 35%、45%、10%、10% 相加。各子项尺度、外层 65/35 和其余任务、网络及 PPO 配置使用当前设计。

在相同的六个起始帧做 Native 1g 一秒物理回放。RMSE 使用各窗口两组都有结果的共同前缀，各窗口等权。达标率以全部六个窗口为分母，需完整执行 50 步，位置和姿态 RMSE 分别不高于 15 mm 和 15°，P95 分别不高于 30 mm 和 30°。完整片段的执行时长另行记录。

```bash
bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.cube1_reward_ab \
  --library /home/ubuntu/hoi_ws/hoi_mocap/outputs/reference_trajectory_library \
  --qualification artifacts/bimanual_hoi_s0/cube1_1085186d_pilot/rsi_qualification.json \
  --output artifacts/bimanual_hoi_s0/cube1_reward_ab_seed49_100
```

实测乘积组的配对位置、姿态 RMSE 为 32.07 mm、46.89°，加权和组为 37.43 mm、48.05°。两组精度达标均为 0/6，跑满一秒分别为 5/6 和 4/6。从第 0 帧回放分别执行 2.92 秒和 2.94 秒，两组都因姿态误差终止。加权和组训练末 20 轮的物体正奖励贡献占比从 0.71% 变为 38.98%，本次预算下的 1g 跟踪精度没有随之改善。

### 10,000 轮正式训练

当前训练已在第 6,000 轮暂停。实测结果、接触诊断、轨迹和检查点收录在[阶段报告](11_cube1_formal_run_06000.md)。

使用种子 49、4,096 个环境、64 步 rollout，目标 2,621,440,000 个控制转换。初始物体奖励采用乘积。训练重力在完成第 300、600、900、1,200 轮后各提高 0.25g。每 500 轮保留 checkpoint。首次中断恢复后，每 10 轮更新滚动恢复快照，日志包含 Warp 溢出位掩码。训练与回放使用原始 Cube1 单刚体和 50 Hz 控制、500 Hz 仿真。

第 2,000 轮进行首次标准重力测评，之后每 1,000 轮复查一次。每次保留相同六个一秒窗口和第 0 帧整段的真实动力学轨迹，另记录最近 100 轮训练指标。测评后在轮次边界记录调整依据、精确 checkpoint 摘要、当前和下一段的奖励及课程长度。评估和参数调整经过同一个 checkpoint 边界。第 10,000 轮为最终评估。

```bash
bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.cube1_formal \
  --library /home/ubuntu/hoi_ws/hoi_mocap/outputs/reference_trajectory_library \
  --qualification artifacts/bimanual_hoi_s0/cube1_1085186d_pilot/rsi_qualification.json \
  --output artifacts/bimanual_hoi_s0/cube1_formal_seed49_10000
```
