# Cube1 MLP-only BF16 离线筛查

2026-12-10 使用通过测速的 3 分量小矩阵改写作为两臂共同路径。从同一 r10@22000 状态读取相同真实 2048×8 Replay，关闭 TF32，比较 FP32 与 MLP-only BF16。几何、SO(3) 与 Loss 的运算精度保持 FP32。原计划设单步 Loss 差异 ≤2%、H8 物理误差增量 ≤5%、总体和各参数梯度余弦 ≥0.99。

单步 Loss 差异 **0.0275%**。两臂 H8 使用 2008 个有效状态末端。

| H8 RMSE | FP32 | BF16 | 变化 |
| --- | ---: | ---: | ---: |
| object_position_mm | 1.355366 | 1.358254 | 0.2131% |
| object_rotation_deg | 2.319019 | 2.321292 | 0.0980% |
| finger_rad | 0.003539 | 0.003544 | 0.1617% |
| wrist_position_mm | 0.000970 | 0.000970 | 0.0000% |
| wrist_rotation_deg | 0.000007 | 0.000007 | 0.0000% |

总体梯度余弦 **0.993584**，最小参数余弦为 `net.7.weight` 的 **0.988249**。原 BF16 梯度门槛未达，阶段停止在离线验证。

用户要求保留 2000 轮真实物理对照。后续用原版 FP32 和已通过数值、速度门槛的改写 FP32，从同一个 23000 轮检查点续训，固定比较每 500 轮里程碑。此对照用于验证 GEMV 改写本身的训练效果。

Ubuntu 原始运行记录 `/home/ubuntu/dexgym/artifacts/bimanual_hoi_s0/cube1_replay_sampling_speedup_20261209/wm_gemv_bf16_000103/step2`。

- [BF16 离线指标](evidence/cube1_wm_gemv_bf16_2026-12-09/bf16_offline/bf16_offline_gate.json)
