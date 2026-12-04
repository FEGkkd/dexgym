# 第 500 轮预热验收

主线以 `92ba6b786c0df825a1c0de0def4f5c63d2ce25fa` 启动。RTX 5090 上的 4096 环境物理预检完成 81,920 条有效控制转移和 819,200 个子步。预填充使用同一新实验的 64 拍真实数据初始化归一化，计入独立的 262,144 条转移和 2,621,440 个子步。

| 里程碑 | 真正完成的更新与物理数据 |
| --- | --- |
| 第 500 轮 | 4,096,000 条有效控制转移、40,960,000 个物理子步、2,500 次 WM 更新、0 次 Actor 更新、0 次 Critic 更新 |
| 第 500 轮 H16 反传检查 | 1024 个新 Replay 起点、16,384 个候选想象区间、9,142 个实际有效想象区间、Actor 参数梯度范数 0.2442 |
| 第 501 轮 | 第一次 Actor 更新、20 次 Critic 更新、Actor 末层 bias 最大变化 0.00010、参与计算的 H16 动作梯度非零率 100% |
| 第 600 轮 | 4,915,200 条有效控制转移、49,152,000 个物理子步、3,000 次 WM 更新、100 次 Actor 更新、2,000 次 Critic 更新 |

第 600 轮之前累计无数值异常、求解器溢出、不完整控制拍或下发/执行命令不一致。实际追踪失败计入正常终止统计。上述检查记录学习管线已运行。整段策略能力使用第 5000 轮起的独立物理评价。

新增 Warp/Native/Replay/CUDA Graph 测试 14 项通过。屏蔽 CUDA 后，任务 CPU 回归 179 项通过，6 项 GPU 专用测试跳过。Eager 和 CUDA Graph 在同批真实 Warp 转移上的 WM 损失、梯度和一次优化器更新通过对拍。跨实例 Warp 恢复验证检查了持久状态和控制命令的精确复原，并报告了接触求解器的复步噪声。

详细证据见 [500 轮运行摘要](evidence/warmup_500_seed49/summary.json)、[H16 梯度及 Reset 统计](evidence/warmup_500_seed49/warmup_probe.json) 及 [正式检查点 SHA-256](evidence/warmup_500_seed49/latest_checkpoint.json)。原件在 Ubuntu 的 `/home/ubuntu/dexgym/artifacts/bimanual_hoi_s0/v1f_seed49/formal/`。
