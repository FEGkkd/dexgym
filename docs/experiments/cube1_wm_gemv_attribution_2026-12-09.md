# Cube1 GEMV 来源定位

2026-12-10，按 `cube1_wm_gemv_bf16_plan_2026-12-09.md` 第 1a 节。RTX 5090，r10@22000，4096 环境，FP32/TF32，H8 × 2048，同一真实 Replay 批次。200 次图回放均值 31.453 ms，P95 31.886 ms。

实际捕获图的 1074 个命名 GEMV 耗时 10.861 ms，按单流的完整 GEMV 顺序与编译版逐项对拍 kernel 名称、grid、block、寄存器和共享内存。编译版 trace 用 CUDA launch ID 绑定实时的 extern bmm、张量形状和生成行。Inductor 的 forward/backward handle 与结构化调用栈解析到 Python 位置，覆盖 100.00%。

| Python 调用位置 | Kernel 数 | 前向 ms | 反向 ms | GEMV 占比 |
| --- | ---: | ---: | ---: | ---: |
| `geometry.py:54 in _apply` | 416 | 2.158 | 2.553 | 43.38% |
| `geometry.py:111 in _kinematics` | 128 | 1.204 | 0.811 | 18.55% |
| `geometry.py:114 in _kinematics` | 128 | 1.130 | 0.842 | 18.15% |
| `basic_dynamics/state_features.py:30 in _apply` | 213 | 0.473 | 1.100 | 14.48% |
| `basic_dynamics/state_features.py:116 in forward` | 45 | 0.097 | 0.079 | 1.62% |
| `basic_dynamics/state_features.py:118 in forward` | 37 | 0.070 | 0.080 | 1.38% |
| `basic_dynamics/delta_codec.py:27 in _apply` | 69 | 0.047 | 0.100 | 1.36% |
| `basic_dynamics/state_features.py:59 in _relative_geometry` | 15 | 0.032 | 0.028 | 0.55% |
| `basic_dynamics/delta_codec.py:92 in integrate` | 15 | 0.020 | 0.019 | 0.35% |
| `codec.py:82 in rotation_delta` | 8 | 0.019 | 0.000 | 0.17% |

没有匹配到由 MLP 线性层产生的 GEMV。第一批改写选择 FK 的旋转作用与 3×3 组合，以及 StateFeatures 的矩阵向量应用。表中调用位置的分项数据含 20480×3×3 与 20480×3×1 等完整形状。

Eager 与编译追踪均启用调用栈和输入形状。Eager 的部分 autograd 启动无法可靠回溯 Python 源位置，保留在 eager 诊断明细。验收覆盖率使用实际优化路径的 CUDA Graph GEMV 时间。

原始 trace、每个 kernel 的匹配证据、编译器的推导产物和分支日志保存在 Ubuntu 的 `/home/ubuntu/dexgym/artifacts/bimanual_hoi_s0/cube1_replay_sampling_speedup_20261209/wm_gemv_bf16_000103/step1a`。使用 CPU load1 < 2 作开跑条件并记录资源遥测，运行期间没有检测到其他训练、评估、遥操作或 SteamVR。正式任务和 Replay 无写入。

- [分组与输入形状](evidence/cube1_wm_gemv_bf16_2026-12-09/step1a/gemv_attribution.json)
- [200 次回放计时](evidence/cube1_wm_gemv_bf16_2026-12-09/step1a/microbenchmark.json)
