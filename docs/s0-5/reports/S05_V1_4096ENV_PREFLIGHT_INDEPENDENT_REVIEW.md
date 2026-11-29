# S0-5 V1 · 4096 环境训练预检独立审查

审查由与实现分开的 Codex Reviewer（GPT‑6.2 Sol max）完成。独立核验了 71 个签名模型资产的哈希、候选 Overlay 和父库、32 个录制母源身份及 24/8 划分。Train 68,935 拍，Validation 24,684 拍。两条 Train 留出母源的 7,249 拍与 6,227 个历史候选用于动力学检查。正式评分、实时控制和硬件资格与本次实验分开。

| 审查发现 | 处理和核验 |
|---|---|
| 只分配 Warp 环境无法验证 Replay、物理安全和学习器峰值 | 实际跑五档体量，记录每档 10 子步完成、净空、HOLD 和硬保护。追加 4096 环境真实采样与各网络非零梯度更新。 |
| CPU/Warp 首次将关节位置和速度放入同一阈值 | 保留首次失败记录，分别用既有位置和速度容差重算，并加入观测和指尖对照。 |
| 动态净空聚合会漏掉单碰撞对非有限值 | 明确返回非有限并拒绝。Warp 接触记录额外检查非有限单项。静态检查和积分态检查分别执行。 |
| 大规模 Replay 占用需要实际证据 | 使用 128 批并核对实际分配 6,798,966,784 字节。 |
| World Model 门需绑定实际待审权重 | 运行时用数据、模型、Servo、工程配置和待审 Checkpoint 哈希核对独立收据。当前启动范围为 C0；单次优化器更新不构成 World Model 资格。 |
| 评估需计入零子步硬拒绝和独立目标缺失 | 正式评估对首次尝试计入硬拒绝，独立几何 Mask 用于精度统计，并保留计划分母与失败复合分位数。 |
| Validation 与训练角色隔离 | 原始跨 split 来源哈希独立。World Model 留出两个 Train 母源，验证库只从独立评估入口加载。 |

审查初稿发出时，尚未看到最终运行凭据。Main Agent 随后执行复核并把证据固定到机器收据。本报告保留审查结论的范围。C0 完整质量、长期训练与最终验收仍需真实运行证据。[复核配对](../campaign/evidence/v1-4096-preflight/exact-parity-final.json) · [网络更新与恢复](../campaign/evidence/v1-4096-preflight/probe-opt-4096-final/optimizer_probe.json) · [启动前收据](../campaign/evidence/v1-4096-preflight/formal-preflight-receipt.json)
