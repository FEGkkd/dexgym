# Cube1 训练加速执行记录

执行依据 `/home/ubuntu/dexgym/docs/experiments/cube1_training_speedup_plan_2026-12-09.md`，实验代码基线 `dab14a2`。真实训练对照固定 Cube1 v3 `3456ebf3/002030_002401`、4096 Warp 环境、1g、H8 WM、H16 Actor、TF32、每轮 10×2048 WM 窗口和 r10 的控制与奖励设置。

- 对照恢复点 `r10_wrist_support/checkpoint_22000.pt`，SHA-256 `04ecaba4676be98fab9d9b83a8b23b62d914124bc907c38bd1a9d86d5eec8b17`。完整 Replay 压缩文件 SHA-256 `ee9c7a22c77de38af4b3b7fc99d97c9b64a658aa6ba38f08bf2da5900ac9ae58`。独立续训目录使用硬链接读取基线，生成的新文件写入独立目录。
- 本次启动时，RTX 5090 正运行 `s11_scratch`（PID 389444），其实际占用 10812 MiB。没有启动并发 GPU 训练，也没有改动该进程、运行目录或主工作树上的既有 profiler 改动。
- 基线和对照都经 GPU 守护。连续 3 次检查无计算任务、利用率 ≤10% 且空闲 ≥20000 MiB 才启动。若其他计算任务开始，守护只停止自己启动的进程组。守护每 3 秒采样，记录自身进程显存峰值。
- r10 旧日志 21800–22000 的 201 轮，整轮均值 0.836 s，采样 0.177 s，WM 0.490 s。该统计描述历史运行，正式提速分母来自 22000 同起点独占 GPU 重跑 300 轮。

## CUDA Graph 变动与 CPU 验证

| 文件 | 变动 |
| --- | --- |
| `supermimic/online_engine.py` | CUDA Cube1 单 WM 损失、已有 fused Adam 的可选图执行入口；保持 Replay 采样和更新计数；读取旧权重时按目标模式设置 WM 优化器的 capturable 属性 |
| `supermimic/v1g_train.py` | `--wm-cuda-graph` 目前默认关闭；把实际执行模式写入 manifest 和续训记录，执行模式变化不改变训练身份 |
| `supermimic/wm_update_graph.py` | 静态批输入、捕获编译损失与反传、梯度裁剪、有限检查与 fused Adam；每次回放更新一次 |
| `tests/bimanual_hoi_s0/test_cube1_wm_update_graph.py` | 真 Warp Replay 上严格 FP32 检验与双向续训，包括捕获前后 RNG、优化器步数、Actor/Critic 不变以及输出独立存储 |

隐藏 CUDA 后运行相关回归 `19 passed, 2 skipped`。跳过两项需要 CUDA 真机的测试。文件语法和 Git diff 检查通过。

## 执行与证据

- 基线代码和候选代码分别在独立工作树 `/home/ubuntu/dexgym/worktrees/cube1-speedup-baseline-dab14a2` 和 `/home/ubuntu/dexgym/worktrees/cube1-speedup-validation-dab14a2`。
- `guard_gpu.py`、`run_phase.sh`、`task1_chain.sh`、`check_metrics.py`、`cpu_regressions.log` 和 `baseline_gpu.jsonl` 位于本实验目录。
- 任务一队列遵照计划，基线结束后检查关闭 TF32 的数值一致性与存档续训，然后对照 300 轮速度/显存，通过后才做两组 2000 轮及 59 例 Native 评估。任何失败都会停在当前阶段并留下日志。任务二 BF16 等任务一验收后再启动。

基线 CPU 对拍已从隔离工作树实际加载 Cube1 资产与参考，确认了 604 个有效 RSI 起点。r10@22000 的 checkpoint 与 Replay 指针哈希、规范化后的运行身份、4096 环境、10×2048、H8/H16 和 TF32 与计划一致。开发运行时为 PyTorch 2.11.0+cu130。日志在 `r10_origin.log`。

## 正式基线结果

原训练自然到 5000 后退出。隔离队列从 r10 第 22000 轮开始，在无其他计算进程的 GPU 上实际执行 300 轮。剔除第 1–99 轮，22100–22300 共 201 个样本。

| 指标 | 均值 | P50 | P95 |
| --- | ---: | ---: | ---: |
| 整轮时间（s） | 0.84275 | 0.82727 | 0.99193 |
| WM 时间（s） | 0.51224 | 0.49551 | 0.66560 |
| 物理采样时间（s） | 0.16951 | 0.16450 | 0.18814 |
| WM Loss | 0.033417 | 0.033409 | 0.034512 |

峰值训练进程显存为 10816 MiB。22000 源文件完整保留，22300 对照检查点与日志已保存。结构化结果见 `baseline_gate.json`。

## 严格 FP32 数值与续训

真实 8 环境 Warp、每次 256 个 H8 窗口，关闭 TF32。捕获前后权重、优化器状态、计数与 RNG 逐项一致。首步 WM 损失相对误差 0，逐参数与整体梯度相对 L2 误差均为 0，连续 10 次更新后参数相对 L2 误差均为 0。捕获额外优化器更新次数 0。从磁盘恢复图模式以及恢复到原模式后，下一步的损失和参数相对误差均为 0。测试通过。正式 4096 环境新增显存以 300 轮对照单独判定。原始证据 `strict_parity.json` 和 `strict_parity.log`。

## 任务一结果 · 速度验收未通过

两组均从 r10 22000 实际续训到 22300，均在独占 GPU 条件下运行。规范化后两份训练身份完全相同。捕获开关记录在图版的运行元数据中。以下统计每组 22100–22300 的 201 轮。

| 指标 | 原路径 | 更新 CUDA Graph | 变化 |
| --- | ---: | ---: | ---: |
| 整轮平均时间 | 0.84275 s | 0.68891 s | 耗时下降 18.25%，吞吐增加 22.33% |
| 整轮 P50 / P95 | 0.82727 / 0.99193 s | 0.68648 / 0.70870 s | P95 下降 28.55% |
| WM 平均时间 | 0.51224 s | 0.36006 s | 耗时下降 29.71% |
| 物理采样平均时间 | 0.16951 s | 0.16697 s | 耗时下降 1.50% |
| WM Loss 均值 | 0.033417 | 0.033634 | 相差 0.65% |
| 训练进程显存峰值 | 10816 MiB | 10964 MiB | +148 MiB |

关闭 TF32 的梯度、连续十次更新和存档续训检验通过。正式 4096 环境显存增量也通过 ≤2 GB 验收。WM 超过 0.2 s/轮，整轮提速低于 25%。队列按计划在速度阈值停止。本次没有 2000 轮策略对照的证据，BF16 测试未开始，CUDA Graph 保持默认关闭。

### 现有证据能定位哪里

图版 WM 每轮实测少 0.15219 s，已消除一部分发射成本。正式 WM 字段计入 10 次 Replay 采样、CPU 索引与掩码、固定页内存与 H2D、图回放和统计同步。图只覆盖损失、反向、梯度裁剪和优化器更新，采样和传输依然每次执行。复查此前 r10 轨迹的 5 个 CPU profiler 轮次，WM 区间内采样线程的 `aten::index_select` 和 `aten::_pin_memory` 去重合计约 122.68 ms/轮。该统计受原 profiler 开销影响，用于确认 Replay 成本，并未测量图版剩余 0.36006 s 的精确分解。下一次可先把采样、固定页内存/H2D 和图回放分开计时，再决定是否减少未用字段搬运或复用固定页缓冲。

### 可追溯证据

- [300 轮速度与显存对照](evidence/cube1_speedup_20261209/speed_gate.json)
- [严格数值和双向续训](evidence/cube1_speedup_20261209/strict_parity.json)
- [已归档原版 CPU trace 复算](evidence/cube1_speedup_20261209/archived_cpu_trace_summary.json)
- 基线结束检查点 SHA-256 为 `1fec84379581b6a8c5dbd2e5fb930dfdd26fbe3b52b43fc380c7d73f79e1c052`。图版结束检查点为 `6c053bc5faf5cef96533bab31fbf1df491cc5b7814e365fab8af38cb89988455`。工作目录 `/home/ubuntu/dexgym/artifacts/bimanual_hoi_s0/cube1_speedup_20261209/` 保存两组 Replay、逐轮日志、运行脚本及完整 GPU 守护记录。此前用户训练过程与文件保持原样。
