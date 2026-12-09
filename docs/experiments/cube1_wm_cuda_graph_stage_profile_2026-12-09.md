# Cube1 CUDA Graph World Model 更新分解 · 2026-12-09

运行在 Ubuntu RTX 5090、PyTorch 2.11.0+cu130。基准代码固定在 `a5580672cc30f96cdceacc396c010603fc8d8431`，沿用前一轮相同 r10@22000 检查点、物理资产及 Replay。4096 个 Warp 环境，World Model H8、batch 2048、每轮 10 次更新，FP32/TF32，WM 完整 CUDA Graph。两个分支分别跑 120 轮，统计 22,051–22,120 的 70 轮。每轮读取第一次 WM 更新的图内 CUDA 时间戳，使用原分项计时的等待同步，探针没有增加设备同步。两分支均无其他训练、评估或 GPU 计算进程记录。

## 图内 GPU 时间

| 阶段 | 每次更新均值（ms） | P95（ms） | 图内时间占比 |
| --- | ---: | ---: | ---: |
| H8 前向及 loss | 10.145 | 10.346 | 32.65% |
| autograd 反向 | 20.713 | 21.185 | 66.66% |
| 梯度裁剪和数值检查 | 0.054 | 0.055 | 0.17% |
| fused Adam | 0.161 | 0.164 | 0.52% |
| 整个更新图 | 31.072 | 31.506 | 100% |

图外当次 CUDA span 的差值平均 0.116 ms，含静态输入复制、指标复制与流上间隔。上表只归因 CUDA Graph 内部时间。

## 同起点计时对照

| 配置 | 整轮平均（s） | WM 含取数平均（s） | 10 次更新墙钟（s） |
| --- | ---: | ---: | ---: |
| 原图 | 0.737588 | 0.436072 | 0.312385 |
| 图内时间戳 | 0.735868 | 0.434938 | 0.312305 |

同一个固定输入 MLP 测试夹具中，两个图连续 4 次更新的 loss、梯度、参数、Adam moments 和 step 计数逐位一致。真实 4096 环境对照的 WM 耗时差约 0.26%，落在 5% 内。首次带探针分支因包装器参数转发错误在训练前退出，修正后重新从 22000 启动；仅统计成功的分支。

## Kernel 时间与优先顺序

另起一次短续训，在第 22,012 轮用 Kineto 采集一次已预热的更新。共 3,938 个 kernel，累计 GPU kernel 时间 31.671 ms。按已匹配的 kernel 名称统计

| Kernel 类型 | 累计时间（ms） | 占 kernel 时间 |
| --- | ---: | ---: |
| GEMM | 16.516 | 52.15% |
| GEMV / 批量矩阵向量 | 10.829 | 34.19% |
| 其余 | 4.326 | 13.66% |

优先加速 H8 的前向和反向矩阵计算。第一项用现有 `--wm-mlp-bf16` 做短对照，验证 MLP 混合精度的梯度和数值，再看实际整轮收益，几何、SO(3) 和 loss 继续使用 FP32。第二项把批量 GEMV 进一步定位到具体算子，再验证能否用等价的批量矩阵运算减少小算子开销。此处的 GEMM/GEMV 占比来自一次校准 trace，是按 kernel 名称分组的观测。尚未把每个矩阵 kernel 分配到 MLP、几何或旋转子模块，也未实测 BF16 或算子重写的收益。Adam 的图内份额不到 1%。

## 实施与复现

原始分析工件位于 Ubuntu 的 `/home/ubuntu/dexgym/artifacts/bimanual_hoi_s0/cube1_replay_sampling_speedup_20261209/wm_graph_stage_profile_233826/profile_output`。配对队列使用本报告目录里的 `queue.sh`，参数依次是独立测速目录、上次 ABAB 的 `guard.py`、固定基准 worktree 和 r10 源运行。Kernel 采集额外在同一个资源守护下用 `run_phase.sh` 从 22,000 续至 22,014，令 `DEXGYM_WM_STAGE_WRAPPER` 指向 `profile_kernels.py`，并设置 `DEXGYM_WM_NODE_TRACE` 为原始 trace 路径。详细命令和日志仍在 Ubuntu 实验目录。所有包装器只作用于测速进程，正式训练模块未修改。

| 文件 | 变更 | 用途 |
| --- | --- | --- |
| `profile_graph.py` | 新增 | CUDA 图阶段打点及逐位对照夹具 |
| `profile_kernels.py` | 新增 | 单个已预热更新的 Kineto 跟踪 |
| `run_phase.sh` | 独立副本 | 加入只供测速使用的可选包装入口 |
| `queue.sh` | 新增 | 两个续训分支顺序运行并复用资源守护 |
| `analyze.py` | 新增 | 校验遥测覆盖、计时及对照扰动 |
| `kernel_summary.py` | 新增 | 汇总命名 kernel、数量及累积时长 |

- [完整阶段指标](evidence/cube1_replay_sampling_speedup_20261209/wm_graph_stage_profile_233826/graph_stage_metrics.json)
- [Kernel 分组指标](evidence/cube1_replay_sampling_speedup_20261209/wm_graph_stage_profile_233826/kernel_family_summary.json)
