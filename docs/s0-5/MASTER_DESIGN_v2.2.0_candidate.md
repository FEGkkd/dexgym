# S0-5 v2.2.0 候选总体设计

**Human-motion-conditioned 54-DoF Residual Motor Control Policy**

Marvin M6 双臂和 Wuji Hand 2.2 双手沿用现有 Teleop 生成 54 维名义命令。MANUS 与 Tracker 提供独立人体几何。S0-5 根据当前及过去四个合法观察拍，从实际反馈计算有界残差，经原安全控制投影后执行。Policy 用仿真实际 FK 的腕、局部手型和双手协同误差学习。 [DCR-012](dcr/DCR-012_direct_human_geometry_candidate.md)

## 信号和时间

| 信号 | 构造方式 |
| --- | --- |
| Human Motion Features | 原始 MANUS 25 节点和 Tracker 的因果样本。固定工程掌系和尺度定义关节语义、指节方向、弯曲、归一化指尖、指对、捏合、开合及双腕相对位姿。 |
| `q_nominal, qd_nominal` | 原生 Wuji 消费完整有序 writer 事件并原生滤波，50 Hz 使用因果保持。原生 Marvin 在 250 Hz 子拍使用固定 START 注册和前次有效名义关节反馈。速度使用因果后向差分。 |
| `q_issued` | 在 50 Hz 向位置控制 Servo 提供的关节向量。训练时由 54 维归一化动作按 ±8°／±5° 缩放，经独立约束投影。 |
| `q_servo_target` 与控制量 | 同一签名 MuJoCo 模型每个 2 ms 物理子步的滤波目标、执行器输入和实际力矩。 |
| `q_actual, qd_actual` | 实际 MuJoCo 积分后的状态，用明确的物理时间标记。几何评价从状态对应的 FK 获取。 |
| 可行性见证 | 可选的离线静态能力诊断单独保留，其关节角不进入 Actor 或几何主目标。 |

## 数据与资源

每个母源依据最早的因果稳定双腕窗口确定 START。共同偏航对齐机器人 Home 水平腕间轴，平移对齐双腕中点，尺度为一。整个有效世代保持同一个 SE(3)。退化、无稳定锚点、无效反馈和控制失败均保留在原 HMB 计划时轴。普通存储分区不初始化 SDK 或变换。解剖腕掌外参使用 `ENGINEERING_WRIST_PROXY` 标识。

复用已签名的 MuJoCo 模型及 50 Hz／500 Hz Servo。名义参考生成后独立进行静态和逐子步物理筛查。候选库可包含完整、局部、保持、回退、失败和未知行。合格连续片段记录边界、五帧支持和来源。碎片经过合法状态初始化可以继续采样。物理采样的候选资格、现有连续证明门和实物部署资格各有证据与授权。 [数据与 RL 契约](specs/V2_2_direct_geometry_candidate.md)

## 有界实施路径

| 阶段 | 候选工作和进入条件 |
| --- | --- |
| V1-A Root 5 | 核验事件和 4,844 计划拍，验证通用 START、人体几何、名义参考及 500 Hz 物理回放。 |
| V1-A Train Pilot | 使用同一算法对固定 Train 母源测试。只用 Train 定义及冻结配置，随后处理全部 24 Train，再处理 8 Validation，保留失败台账。 |
| V1-B 接口 | 在明确资格的候选片段上执行 CPU 和 Warp，确认同样的时间、关节、实际 FK 与奖励语义。 |
| V1-C0 有界检查 | 从新仿真收集真实 transition，运行机器可查的 World Model、Critic 和 Actor 更新，检查 1／4／8 步、checkpoint 和回放身份。 |
| 正式阶段 | 原有 85%／70%、独立模型验证及人工准入继续有效。候选新计分需人工审核。保留 V1-C1／C2／C3 与 D0–D3 的后续正式义务。 |

此次授权覆盖候选构建、物理诊断和有限学习测试。正式训练、Validation 参数拟合、硬件运行和实际部署仍在各自门禁之下。历史 v2.0.1 冻结对象、P00–P02、DCR-009～011、M0/M1 和 FunctionalFit 报告保留可追溯身份。 [历史总体设计](MASTER_DESIGN.md) · [历史训练准入](reports/S05_PRETRAINING_READINESS_FINAL.md)
