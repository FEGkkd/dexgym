# S0-5 V1 · 4096 环境与 8000 轮仿真实验

**C0 资格未通过，正式 Actor 暂停。** 实验名为 `S05-V1-B54-Generalist-4096Env-8000Iter`。Ubuntu 的 RTX 5090（`cuda:0`）实际运行了 4096 个 MuJoCo Warp 并行环境，完成 1,101 次外层迭代、10,100,736 个实际物理转移和 3,303 次 World Model 更新。正式 Actor 和 Critic 参数更新各为 0，目标为 8,000 次外层迭代。

[实验设计与授权范围](../dcr/DCR-013_candidate_simulation_training.md) · [启动前机器证据](../campaign/evidence/v1-4096-preflight/formal-preflight-receipt.json) · [独立审查](S05_V1_4096ENV_PREFLIGHT_INDEPENDENT_REVIEW.md)

## 数据和模型

| 项目 | 已核验结果 |
|---|---:|
| 录制母源／原始计划拍 | 32／116,613 |
| 候选可用总拍数 | 93,619 |
| Train／Validation 可用拍 | 68,935／24,684 |
| Train／Validation 原五帧证据 | 63,057／23,300 |
| Train 拟合／World Model 留出 | 22 母源／2 母源 |
| World Model 留出拍数／五帧证据 | 7,249／6,227 |
| 名义静态间隙／实际积分态间隙 | ≥0 mm／>−1 mm |
| 控制频率／积分频率 | 50 Hz／500 Hz |

原始 Overlay SHA-256 为 `7e1e66f49cc959aa354ee28dff1fe51afb144ebcdcb5bb464bdf252290687e3b`。一次性构建并核验共享 Frame Catalog，分别登记 Train 和 Validation。轨迹目录用 mmap 加载并保留一个共享索引。数据中实际执行或来源不连续的位置断开 episode，名义速度只用合法的前一拍重算。运行时不使用离线的历史实际反馈替代当前积分状态。[Train Manifest](../campaign/evidence/v1-4096-preflight/frame-catalog/train/manifest.json) · [Validation Manifest](../campaign/evidence/v1-4096-preflight/frame-catalog/validation/manifest.json)

训练模型 XML 的 SHA-256 为 `939b3651e2426e596eed482e70a68c2382720df1fd55b124aa5f0893b640e92d`。模型及 Servo 身份为 `2a61a720dbf83c3094805830922dc9f95c93c678d8c84ad82d8d9d61492f6b4a`。RTX 5090、CUDA 0、本次实验复用已经验证的 MuJoCo Warp 运行环境。关节硬限、速度和执行器约束在每个子步检查。每个模型几何姿态以相同签名资产查询，Warp 全程开启接触动力学。

## 实际预检

| 并行环境 | 实际完成控制拍 | 实际物理子步 | 测量时间 |
|---:|---:|---:|---:|
| 64 | 256 | 2,560 | 1.414 s |
| 256 | 1,024 | 10,240 | 1.315 s |
| 1,024 | 4,096 | 40,960 | 2.195 s |
| 2,048 | 8,192 | 81,920 | 3.091 s |
| 4,096 | 16,384 | 163,840 | 5.066 s |

CPU 用真实候选片段跑完了 48 拍和 480 个子步。32 拍 CPU/Warp 配对中，最大关节位置差为 0.000376 rad，最大关节速度差为 0.008833 rad/s，最大指尖差为 0.054 mm。下发目标逐元素相同，B0 屏蔽动作与 B54 显式零动作在 CPU 上逐元素相同。预检首次 GPU 运行在 CUDA 初始化前读取显存统计而停止，随后修复顺序。首次优化器探测发现输入浮点精度与网络不匹配，随后显式规范浮点数组。独立配对工具首次错误地将位置和速度共用同一数值阈值，保留原失败记录。复核使用冻结设计已有的分单位容差，并另查观测、指尖几何和清晰的物理状态。[CPU 物理回放](../campaign/evidence/v1-4096-preflight/exact-cpu.json) · [首次配对](../campaign/evidence/v1-4096-preflight/exact-parity.json) · [复核配对](../campaign/evidence/v1-4096-preflight/exact-parity-final.json)

隔离的 4096 环境参数更新预检实际记录 49,152 个物理转移。World Model、Actor 和 Critic 分别完成 1、1 和 12 次非零梯度更新。Replay 实际分配约 6.33 GiB，PyTorch 峰值约 7.22 GiB，测量结束时 CUDA 剩余约 21.02 GiB。54 轴都有实际正、负方向响应，动作协方差有效秩为 54。Checkpoint 重新加载后的 Actor 在同一观测上逐元素一致。参数更新预检权重和正式实验由不同运行目录保存。[实际优化器证据](../campaign/evidence/v1-4096-preflight/probe-opt-4096-final/optimizer_probe.json)

## 训练执行与可复现入口

运行目录为 `/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/S05-V1-B54-Generalist-4096Env-8000Iter/train-v1`。启动 PID 为 `2692498`，实际日志为父目录的 `training.log`。启动后核验到 30 个控制批次、1,228,663 个实际物理子步和 119,783 个完整有效转移。该快照处于迭代 1 的采样预热。后续轮次、损失、Checkpoint 和实际评估以持续落盘的记录为准。[启动命令](../campaign/evidence/v1-4096-preflight/launch-training.sh) · [只读本机进度](http://127.0.0.1:18654/v1)

C0 先学习实际 Servo 与 54 轴物理响应。保留 Train 专用独立留出测试，审查达到要求前门禁阻止正式 Actor 更新。C1 静态、C2 动态、C3 混合共用一套 B54。周期性 Validation 以相同起点、模型、时序和安全约束比较 B0、B54 及两种动作掩码。评价记录实际执行、缺失几何和失败分母。继续以独立硬件资格限制真实机器人使用。

## C0 首次门检与恢复

模型在 500 轮计划预热后完成首次门检。512 个 Train 留出窗口均有完整 8 步物理证据。十指误差 P95 在 1／4／8 步分别为 1.547／4.055／6.039 mm，均满足 2／5／8 mm 的对应阈值。一步最大关节速度误差 P95 为 0.2923 rad/s，高于 0.2500 rad/s 阈值，其余数值项达到登记值。正式 Actor 和 Critic 更新均为 0。保留 `model_500.pt` 和首次候审的 `wm_0500_review.pt`。

使用相同的候选库、模型、Servo、4096 个 Warp 环境和 8000 轮总预算，在同一 RTX 5090 上从 `wm_0500_review.pt` 恢复。第二次尝试的实际 PID 为 `2704295`。本次调整只延长 World Model 预热区间，重新填充的真实物理样本单独计数。留出阈值未调整。来自同一物理状态和同一下发序列的固定留出对照用于判断变化。[首次留出数值](../campaign/evidence/v1-4096-c0/train-v1/wm-qualification-numeric.json) · [恢复命令](../campaign/evidence/v1-4096-c0/resume-c0-700.sh)

## 第 701 和 901 轮门检

| 回执轮次 | 一步关节速度 P95 | 十指世界位置 P95（1／4／8 步） |
|---:|---:|---:|
| 501 | 0.2923 rad/s | 1.547／4.055／6.039 mm |
| 701 | 0.2594 rad/s | 1.407／4.136／5.376 mm |
| 901 | 0.2553 rad/s | 1.337／3.893／4.997 mm |
| 对应门槛 | 0.2500 rad/s | 2／5／8 mm |

第 901 轮试验从第 701 轮权重继续，将拟合损失中关节速度项乘以 1.5。留出损失、实际物理和资格门保持原口径。上表使用三个检查点各自的 512 个 Train 留出采样窗。另有固定下发序列的配对，采用两母源且初始速度为零、第一拍的残差为零，1／4／8 步共同支持为 512／400／345。两个分母分别报告。[701 实际数值](../campaign/evidence/v1-4096-c0/train-v1/wm_0701_review.json) · [901 实际数值](../campaign/evidence/v1-4096-c0/train-v1/wm_0901_review.json) · [固定命令对照](../campaign/evidence/v1-4096-c0/c0-fixed-heldout-0901.json)

持续八拍的 ±0.05 归一化动作诊断中，901 检查点在 1／4／8 步的 54 轴方向测试均有足够支持并达到方向门。四机械组几何方向中位余弦均达到 0.8。单拍脉冲在第八拍只对 14 个臂轴留有可判定响应，保存为不同动作序列下的证据。[单脉冲](../campaign/evidence/v1-4096-c0/c0-heldout-action-sensitivity.json) · [持续激励](../campaign/evidence/v1-4096-c0/c0-heldout-action-sustained-0901.json)

512 个静态物理保持窗的预测指尖漂移 P95 为 4.745 mm，超过 2 mm 门槛。256 个相同初态的基础 Actor 闭环对照中，8 步实际完成前缀为 165，想象回报正偏差 P95 为 0.346，高于 0.10。World Model 继续处于 C0，正式 Actor 和 Critic 尚未更新。[静态保持](../campaign/evidence/v1-4096-c0/c0-heldout-static-0901.json) · [基础 Actor 闭环](../campaign/evidence/v1-4096-c0/c0-watchdog-0901.json)

## 固定目标拟合试验

已有低速起点采样继续沿录制动作推进。为单独覆盖连续保持，新增训练内部固定目标夹具，从已签名的 Train 拟合母源合法状态出发，保持同一目标 64 拍，动力学仍在 MuJoCo Warp 实际采样。夹具使用独立世代，保留输入母源，采样过程只改变训练调度。40% 为拟合起点的候选比例。多数保持夹具在 C0 使用零残差，部分保留原有探索。留出根、原始轨迹库和指标门限保持原版本。

4096 环境的独立预检完成了 49,152 个真实物理转移，其中 18,545 个是完整有效的固定目标转移。随后从 901 检查点恢复到同一个仿真实验，记录 PID `2713634` 和最多第 1100 轮的本次 C0 分配。[固定目标补训命令](../campaign/evidence/v1-4096-c0/resume-c0-1100-fixed.sh)

## 第 1000 轮定期物理回归

本次为 C0 控制回归，Actor 权重仍未经过 optimizer 更新。四组均使用相同的 4,988 个计划拍、参考和 MuJoCo 模型。没有生成最佳训练 Actor 检查点。

| 实际对照 | 计划拍 | 完整可评分拍 | 完整执行率 | 请求与下发产生差异的比例 |
|---|---:|---:|---:|---:|
| B0 | 4,988 | 4,988 | 100.00% | 0.00% |
| 初始 B54 | 4,988 | 4,140 | 83.00% | 19.49% |
| 初始 B14-mask | 4,988 | 4,987 | 99.98% | 0.02% |
| 初始 B40-mask | 4,988 | 4,139 | 82.98% | 19.53% |

控制问题集中在初始 Actor 的手部动作开放后。该回归保留不同方法各自的失败分母。仅在成功拍上的几何分位不能支持 B54 学习收益结论。[实际 Validation 回归](../campaign/evidence/v1-4096-c0/train-v1/evaluation_metrics.jsonl)

## 最终 C0 门检与技术阻塞

最终检查点累计 100,997,770 个物理子步，9,889,331 个完整有效控制拍，其中 647,764 个来自明确固定目标的训练夹具。精确轮次和计数从保存后的检查点独立复读。[停止回执](../campaign/evidence/v1-4096-c0/final-1101/c0-run-exit-1101.json)

| C0 指标 | 1101 检查点观测 | 技术门 |
|---|---:|---:|
| 一步最大关节速度误差 P95 | 0.2689 rad/s | ≤0.2500 rad/s |
| 静止保持的最大指尖预测漂移 P95 | 4.066 mm，512 个完整窗 | ≤2.000 mm |
| 八步想象回报正偏差 P95 | 0.3469，256 个计划起点 | ≤0.1000 |

最新十指预测误差 P95 在 1／4／8 步分别为 1.297／3.655／4.747 mm。固定目标采样降低了静止漂移，实际动态留出的一步速度误差高于上一版的 0.2553 rad/s。持续八拍的动作诊断中，54 个轴在每个预测步长均通过方向检查。该结果支持持续动作方向可辨识，完整动力学资格仍受表中三项约束。[最新数值](../campaign/evidence/v1-4096-c0/final-1101/train-v1/wm_1101_review.json) · [固定目标保持](../campaign/evidence/v1-4096-c0/final-1101/c0-heldout-static-1101.json) · [持续动作响应](../campaign/evidence/v1-4096-c0/final-1101/c0-heldout-action-sustained-1101.json)

闭环配对实际出现 87 个路径拒绝的起点，原想象分支记录 0 个 HOLD。独立诊断分支在想象中也检查相同的静态采样准入，记录 87 个 HOLD，八步回报正偏差 P95 降至 0.1302。这个受控对照把大部分乐观偏差归因到命令准入语义。对于实际完整执行的前缀，原八步回报偏差 P95 为 0.0179。诊断改变了模型侧的准入调用，真实 MuJoCo 安全规则未修改。[原模型闭环](../campaign/evidence/v1-4096-c0/final-1101/c0-watchdog-1101.json) · [采样准入诊断](../campaign/evidence/v1-4096-c0/final-1101/c0-watchdog-sampled-admission-1101.json)

最新权重为 `train-v1/wm_1101_review.pt`，SHA-256 为 `6bc979b4e520cad8310e69ace20967c1e8db0358139539a9f1be855a95a9a677`。保留了全部训练日志、较早检查点、相同下发序列的实际物理 trace 和本机曲线。C1–C3 未启动，尚无已训练的 B54 可做最终性能和视频验收。正式 Actor 启动还需要合格的真实留出与静态表现、对齐的想象命令准入，以及与实际首轮 Actor 更新权重一致的独立资格回执。
