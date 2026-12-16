# 世界模型加速：在 relation / simple_r23 训练中默认开启

2026-12-17。

## 改了什么

- 打开了 cube1 当时用过的两项加速：
  - 世界模型损失用 `torch.compile` 编译；
  - 世界模型更新（loss、反向、梯度裁剪、fused Adam）整体放进一个 CUDA graph。
- 这两项在 `rel_build.make()` 末尾默认打开。
- TF32 和物理 CUDA graph 原来就开着，没有动。

**关闭方法**
- 启动时设 `DEXGYM_WM_ACCEL=0`，就会回到原来的 eager 世界模型更新。
- 每次启动，日志和运行目录下的 `perf.jsonl` 都会写一行 `PERF`，记录实际用的是哪种模式。
- 执行模式不属于运行身份，所以加速版和非加速版的存档可以互相续训。

**小矩阵改写保持关闭**（cube1 用的是 `DEXGYM_WM_SMALL_MATMUL`）
- 在本机环境（anyhand，torch 2.9）里，它和 `torch.compile` 组合后，世界模型的梯度与 eager 相差约 30%。
- 有限差分确认 eager 的梯度是对的。
- 单独 eager 运行小矩阵改写时差异只有 1e-7，单独编译时差异也只有 1e-7，只有两者组合才出错。
- 因此代码里强制 `configure_small_matmul(False)`。复现脚本是 `parity.py`，结果在 `parity.json`（C 列就是这个组合）。

**改动的文件**
- 补丁脚本是 `tools/s0_rgb_qz_20261216/accel_wm/apply_accel.py`，可以重复运行。
- 已应用到两个目录：
  - `simple_r23_accel/`：从 simple_r23_1217 拷出的新目录，下一轮直接用它；
  - `relation_r23_160/`：simple 系列的安装模板。打补丁后 `install.py` 仍然能正常套用。
- simple_r23_1217 及其 source 目录没有改动。

## 冒烟结果

设置：256 个环境，预热 20 轮，策略更新 20 轮，然后续跑到第 45 轮。加速版和非加速版各跑一次，指标见 `smoke_accel.jsonl` 和 `smoke_plain.jsonl`。

| | 加速 | 非加速 |
|---|---:|---:|
| 世界模型更新，每轮 5 次 | 0.062 s | 0.55 s |
| 预热期每轮 | 0.36 s | 0.84 s |
| 策略期每轮 | 1.12 s | 1.60 s |
| 第 40 轮世界模型 loss（训练 / 验证） | 1.48 / 1.82 | 1.39 / 1.99 |
| 第 45 轮（续跑后）世界模型 loss（训练 / 验证） | 1.53 / 1.88 | 1.26 / 1.96 |
| 首轮耗时（含编译） | 129 s | 7 s |
| 显存峰值 | 2.18 GB | 2.18 GB |

- 两次都没有报错，也没有 NaN。
- 第一次策略更新时，所有参数都有变化，包括世界模型。
- 存档后续跑正常。续跑时会重新编译，大约多花 2 分钟。
- loss 曲线量级一致，差别来自不同的随机数据。

4096 环境下没有单独测速。非加速版的世界模型更新主要是小算子的调用开销，耗时同样约 0.5 s，所以估计每轮能省 0.4–0.5 s：策略期从约 1.7 s 降到约 1.25 s，预热期从约 0.97 s 降到约 0.5 s。

## 下一轮启动

```bash
cd ~/dexgym/tools/s0_rgb_qz_20261216/simple_r23_accel && nohup bash train.sh R4096 > /dev/null 2>&1 &
```

日志开头应当有一行：

```
PERF {"wm_accel": true, "compiled_world_model": true, "wm_update_graph": true, "small_matmul": false, ...}
```
