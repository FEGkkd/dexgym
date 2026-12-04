# RTX 5090 训练执行

性能实验使用种子 49 的 Cube1 物理 Replay、固定采样批次、FP32、Adam、384 个窗口和 8 步展开。每种执行方式计时三个稳态区间，每个区间 10 次 WM 和失败头更新。Warp 采集另行测量，每组 512 个世界、24 个控制区间，每个区间求解 10 个物理子步。

| 执行范围 | Eager | 变体 | 结果 |
| --- | ---: | ---: | --- |
| WM 和失败头梯度及优化器，完整一次共享 Engine 更新 | 93.37 ms | CUDA Graph 24.88 ms | 3.75 倍，缩短 73.4% |
| 同一更新，单独测量 MLP compile | 89.81 ms | compile 96.43 ms | 增加 7.4% |
| Warp 采集及 Replay 写入，每个 512 世界控制区间 | 63.40 ms | 掩码归一化 62.86 ms | 三组样本中的改善为 0.85% |

Graph 组第一次调用 446.39 ms，配对 Eager 为 301.00 ms。MLP compile 第一次 3046.15 ms，配对 Eager 为 300.12 ms。前者在本机的最大 PyTorch 已分配显存约 5.13 GB，配对 Eager 约 5.09 GB。只把 3.75 倍用于本表第一行的工作量。 [原始 Graph 计时](evidence/seed49/benchmark_5090_exact/results.json) · [MLP compile 计时](evidence/seed49/benchmark_5090_compile/results.json)

PyTorch Profile 中，Eager 的逐元素乘法调用 3,340 次，批量矩阵乘法调用 607 次。GPU 侧许多小算子约为 1–5 µs，且 Eager 提交时间接近整步墙钟时间。这个结果和相同数学的捕获计时支持先降低递归展开中的 launch 开销。采集仍有固定控制、接触归约、状态发布和 reset 开销，本轮对这一部分只隔离了 Normalizer。 [GPU/CPU Profile 表](evidence/seed49/benchmark_5090_exact/eager_wm_profile.txt)

共享学习器使用同一个损失函数。CUDA Graph 捕获纯前向和梯度计算，参数、运行归一化统计和 Adam 状态由捕获外部更新。针对旧输出被覆盖、参数地址变化、checkpoint 恢复及额外更新做了 RTX 5090 复验。真实 Replay 批次上的 forward、完整 WM 梯度、三次连续模型更新和 Adam 状态都在声明容差内一致。Collector 保留现有 Warp 物理图，固定长度的可见掩码归一化仅使用训练 lane 并保留有效样本计数和 NaN 处理。 [图捕获代码](../../../source/dexgym/algorithms/supermimic/dex_reference/execution.py) · [基准入口](../../../source/dexgym/tasks/direct/bimanual_hoi_s0/supermimic/benchmark.py)

## Uni-SuperMimic 源码对照

查阅的官方提交为 `25065f6e9b877fac683ecb1498e579c79edd119b`，许可证 Apache-2.0。检查了训练配置、任务 Codec 与 Schema、G1 Warp 采集、网络与优化器、Learner 和 Replay、Graph、异步日志及回归测试。Cube1 实现使用了固定地址输入、独立的梯度捕获、结构化积分和设备侧统计的设计。DexGym 的实现和现有 Engine 共享同一损失与命令契约，提交中没有引入上游源码。 [官方源码及许可证](https://github.com/Motphys/Uni-SuperMimic/tree/25065f6e9b877fac683ecb1498e579c79edd119b) · [CapturedUpdate](https://github.com/Motphys/Uni-SuperMimic/blob/25065f6e9b877fac683ecb1498e579c79edd119b/src/unisupermimic/training/graphs.py) · [G1 执行结果](https://github.com/Motphys/Uni-SuperMimic/blob/25065f6e9b877fac683ecb1498e579c79edd119b/README.md)

当前 E0 为 PARTIAL。B0 和 MLP compile 对照有实测，掩码归一化和 WM 梯度捕获有独立增量实测。完整的 B2 至 B6 级联、Actor/Critic 图、整步 Optimizer/Collector 图、异步日志和 BF16 资格缺少端到端证据。可选 EMA 已有测试，任务能力对照随正式 Actor 资格推进。Muon 配置与执行优化分开登记。
