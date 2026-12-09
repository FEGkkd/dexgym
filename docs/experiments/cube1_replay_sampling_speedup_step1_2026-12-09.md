# Cube1 Replay 采样加速 · 步骤 1 执行记录

计划为 Ubuntu 的 `/home/ubuntu/dexgym/docs/experiments/cube1_replay_sampling_speedup_plan_2026-12-09.md`，SHA-256 `184ff97950c1a57162eb8eca86641381320b65a0745f9bf7f92769dfa6a64a29`。步骤 1 试验仅在独立工作树运行，基础为上轮报告提交 `5fa578f`。

## 计时实现

`DEXGYM_WM_BREAKDOWN=1` 启用分项，默认不记录字段。四段互斥的墙钟时间写进每一轮的 `wm_breakdown`。

| 分项 | 覆盖操作 |
| --- | --- |
| CPU 索引 | 待读数据确保提交、抽锚点、时间窗和环形索引 |
| CPU 取数和掩码 | 跨回合过滤所需元数据、取各字段、填充无效位置 |
| 锁页和 H2D | 沿用原始逐字段传输，直到当前流的 CUDA 事件完成 |
| WM 更新 | 原模式的编译损失/反向/优化器，或图模式的输入复制、回放和统计读取 |

CUDA 事件时长另外报告。事件同步可能压缩原来可重叠的工作，所以四段与总时间的比较适用于同一套带计时测量。独立的 `wm_seconds` 包含指标归并等额外操作，未归类部分仍保留，四段占比未强制补到 100%。任务参数、抽样顺序和返回字段全集保留原契约。

## 测试与排队

- CPU 回归 **20 项通过，2 项 CUDA 测试跳过**。新增回归在同一初始采样器状态下对拍连续 10 次，所有字段、采样计数和每次调用后的 RNG 状态逐位一致。
- ABAB 评分器通过合成夹具检查，包括正常、同模式计时漂移、四段覆盖不足、取数及锁页比例不足和 CPU 不合格五种分类。这些夹具只验证判定代码。
- 每条 A/B 都从实际 r10@22000 及同一压缩 Replay 重新分支。使用 4096 环境、TF32、每轮 10×2048，保持 Actor/Critic 图路径相同。A 使用原 WM 更新，B 开启完整 WM 更新 CUDA Graph。每组跑 300 轮，按计划保留第 100–300 轮共 201 个样本。
- 使用上轮 GPU 守护脚本的扩展。启动前需 GPU 无其他计算任务、满足显存余量且 CPU 1 分钟负载连续低于 2。运行时记录原始 CPU/GPU 采样。发现外部计算、评估或渲染时只退出加速试验自己启动的进程组。纳入统计的窗口需有完整时间夹取、无外部作业且测量期 CPU 负载低于 2。保护行为没有关闭任何现有 Ubuntu 进程。

## 当前状态 · 等待独占窗口

首组 A1 于 20:56:50（Asia/Shanghai）进入等待。守护读到 CPU load1 **7.12**，GPU 另有 `ToDesk_Session` 使用 **896 MiB**，A1 训练进程未启动。初次只读核对 CPU load1 为 8.65。短缺是测量隔离条件，当前还有约 29 GiB GPU 空闲。

步骤 1 尚无正式速度或四段占比。步骤 2 的字段裁剪和锁页复用、步骤 3 预取、可选 GPU Replay 保持计划依赖。步骤 1 的结果会在实际跑完 ABAB 后写入 `step1_gate.json`。仅当稳定性、四段覆盖和图模式取数加锁页传输占比 ≥40% 都通过才开始步骤 2。

运行记录与脚本位于 `/home/ubuntu/dexgym/artifacts/bimanual_hoi_s0/cube1_replay_sampling_speedup_20261209/`。关键文件包括 `step1_status.log`、`step1_attempt_1/A1.gpu.jsonl`、`run_abab.sh`、`score_abab.py` 和 `cpu_regressions.log`。现有工作树中的未提交 profiler 改动保持原样，独立验收工作树为 `/home/ubuntu/dexgym/worktrees/cube1-replay-speedup-20261209/`。
