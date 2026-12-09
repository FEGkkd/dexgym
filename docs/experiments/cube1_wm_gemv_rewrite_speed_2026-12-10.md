# Cube1 GEMV 改写 · 性能验收

先通过用户修订后的 FP64 梯度噪声校准。既有 CUDA Graph 回归使用已开启的小矩阵改写，共 1 项通过，验证了编译、图更新和存档续训。此处核对速度与资源的门槛。

固定真实批次各 200 次图回放，单次平均 **31.45 → 16.89 ms**，耗时减少 **46.30%**。GEMV kernel 累积时间 **10.861 → 0.587 ms**，降低 **94.59%**。分别通过 ≤24 ms 和 ≥70% 门槛。

| 组 | 整轮均值（s） | 整轮 P50（s） | 整轮 P95（s） | WM 均值（s） | 峰值 GPU 显存（MiB） |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 | 0.73799 | 0.73781 | 0.74168 | 0.43572 | 10964 |
| B1 | 0.58942 | 0.58939 | 0.59182 | 0.29018 | 10858 |
| A2 | 0.73740 | 0.73727 | 0.74040 | 0.43557 | 10964 |
| B2 | 0.59141 | 0.59040 | 0.59362 | 0.29145 | 10858 |

4096 环境，r10@22000，各跑 300 轮，并按计划统计各 201 轮。整轮均值 **0.738 → 0.590 s**，减少 **19.96%**。WM 每轮减少 **0.145 s**，峰值显存减少 **106 MiB**。同组计时最大漂移 **0.44%**。守护在四组窗口未检测到其他训练或评估，原验收条件全部通过。

实现用 `--wm-small-matmul` 显式启用。默认关闭，候选还需要 2000 轮训练及真实物理评价。BF16 作为随后独立的精度与速度变量审查。

原始证据在 Ubuntu 的 `/home/ubuntu/dexgym/artifacts/bimanual_hoi_s0/cube1_replay_sampling_speedup_20261209/wm_gemv_bf16_000103/step1b/micro` 与 `/home/ubuntu/dexgym/artifacts/bimanual_hoi_s0/cube1_replay_sampling_speedup_20261209/wm_gemv_bf16_000103/rewrite-abab`。

- [完整 ABAB 指标](evidence/cube1_wm_gemv_bf16_2026-12-09/rewrite_speed/speed_gate.json)
- [固定批次指标](evidence/cube1_wm_gemv_bf16_2026-12-09/rewrite_speed/micro_gate.json)
